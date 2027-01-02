"""Score the 3D consistency of restored targets with the clean held-out views.

VGGT reconstructs the held-out view and the restored target together. The scores are the area under
the pose accuracy curve at 5, 10 and 20 degrees, the share of points within 5 cm of their true
point (acc), the median normal error in degrees, the Chamfer distance in cm and the F-score at 5 cm.

With --stereo (RealX3D), plane sweeping matches the restored target to the held-out view with the
known cameras. The scores are the share of pixels whose depth is within a ratio of 1.25 of the laser
scan (delta1) and the mean relative error (absrel), on whole images or on --regions.
"""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from index import pose, read_table, select
from PIL import Image
from prepare_motion import Crops
from prepare_realx3d import center, crop, intrinsics
from scipy.spatial import cKDTree
from score_images import SIZE, nested_mean, places, read_image, result

SCORES = ("auc5", "auc10", "auc20", "acc", "normal", "chamfer", "fscore")
ANGLES = (5, 10, 20)  # degrees
RADIUS = 0.05  # meters
SEEN = 0.02  # relative depth difference between the two views


class View(NamedTuple):
    image: np.ndarray  # (512, 512, 3), uint8
    K: np.ndarray
    T: np.ndarray  # camera to world, in meters
    Z: np.ndarray  # (512, 512), depth in meters, 0 where unknown


class RealX3D:
    """Views with the laser depth maps of pointclouds/."""

    def __init__(self, root):
        self.root = root
        self.cameras = {r["file"]: r for r in read_table("realx3d_cameras.csv")}
        rows = {r["id"]: r for r in read_table("realx3d.csv") if r["setting"] == "blurred"}
        self.targets = {name: r["target"].replace("/train/", "/val/") for name, r in rows.items()}

    def view(self, file):
        camera = self.cameras[file.replace("/val/", "/train/")]
        scans = self.root / "pointclouds" / file.split("/")[1]
        scale = np.linalg.svd(np.load(scans / "colmap2world.npy")[:3, :3], compute_uv=False).mean()
        T = pose(camera).astype(np.float64)
        T[:3, 3] *= scale
        with Image.open(self.root / file) as im:
            image, size = crop(im), im.size
        with Image.open(scans / "depth" / f"{Path(file).stem}.png") as im:
            millimeters = np.asarray(im)
        x, y = (
            ((c + (np.arange(512) + 0.5) * 2) * full / n).astype(int)
            for c, full, n in zip(center(*size), millimeters.shape[::-1], size, strict=True)
        )
        Z = millimeters[np.ix_(y, x)].astype(np.float32) * 0.001
        return View(image, intrinsics(camera)[1].astype(np.float64), T, Z)


class Hypersim(Crops):
    """Views with the rendered depth of scene_cam_XX_geometry_hdf5/."""

    def __init__(self, root):
        super().__init__(root)
        self.targets = {r["group"]: r["target"] for r in read_table("motion.csv")}

    def view(self, name):
        import h5py

        r = self.rows[name]
        K = np.array([[float(r[f"k{i}{j}"]) for j in range(3)] for i in range(3)])
        T = np.array([[float(r[f"t{i}{j}"]) for j in range(4)] for i in range(3)] + [[0, 0, 0, 1]])
        x, y, side = (int(r[k]) for k in ("x", "y", "side"))
        cells = (np.arange(512) + 0.5) * side / 512 - 0.5
        columns, rows = (np.rint(c + cells).astype(int) for c in (x, y))
        path = str(self.root / r["file"]).replace("_final_hdf5", "_geometry_hdf5")
        layers = []
        for layer in ("depth_meters", "render_entity_id"):
            with h5py.File(path.replace("color", layer)) as f:
                layers.append(f["dataset"][:][np.ix_(rows, columns)])
        distance, entity = layers
        u, v = np.meshgrid(*((i + 0.5) * 512 / side - 0.5 for i in (columns - x, rows - y)))
        rays = np.stack([u, v, np.ones_like(u)], -1) @ np.linalg.inv(K).T
        valid = (entity != -1) & np.isfinite(distance) & (distance > 0)
        Z = np.where(valid, distance * rays[..., 2] / np.linalg.norm(rays, axis=-1), 0)
        return View(self.image(name), K, T, Z.astype(np.float16).astype(np.float32))


def lift(view, xy):
    """Return the world points (N, 3) at the pixels xy, and their depth."""
    z = view.Z[xy[:, 1], xy[:, 0]].astype(np.float64)
    rays = np.c_[xy, np.ones(len(xy))] @ np.linalg.inv(view.K).T
    points = rays / rays[:, 2:] * z[:, None]
    return points @ view.T[:3, :3].T + view.T[:3, 3], z


def to_camera(points, view):
    return (points - view.T[:3, 3]) @ view.T[:3, :3]


def visible(points, z, view):
    """True where the other view shows the same surface."""
    p = to_camera(points, view)
    q = p @ view.K.T
    uv = q[:, :2] / np.maximum(q[:, 2:], 1e-9)
    i, j = np.rint(uv.clip(0, 511)).astype(int).T
    seen = view.Z[j, i]
    inside = (z > 0) & (p[:, 2] > 0) & (q[:, 2] > 0) & (uv.min(1) >= 0) & (uv.max(1) <= 511)
    return inside & (seen > 0) & (abs(p[:, 2] - seen) <= SEEN * p[:, 2])


def normals(points):
    p = points.reshape(128, 128, 3)
    n = np.cross(p[1:-1, 2:] - p[1:-1, :-2], p[2:, 1:-1] - p[:-2, 1:-1])
    return n / np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-10)


def smooth(z, valid):
    """True where a point and its four neighbors are valid and on one surface."""
    z, valid = z.reshape(128, 128), valid.reshape(128, 128)
    middle, out = z[1:-1, 1:-1], valid[1:-1, 1:-1].copy()
    for y, x in ((1, 0), (1, 2), (0, 1), (2, 1)):
        window = slice(y, y + 126), slice(x, x + 126)
        out &= valid[window] & (abs(z[window] - middle) < 0.05 * middle)
    return out


def angle(cosine):
    return np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))


def score_reconstruction(E, K, Z, held, target):
    """Compare the two cameras E, K and depth maps Z of VGGT with the true ones.

    Returns the pose error in degrees and the scores after the pose. The held-out view is the first
    camera, and its median depth ratio sets the scale.
    """
    E = [np.vstack([e, [0, 0, 0, 1]]) for e in E]
    pose, truth = E[1] @ np.linalg.inv(E[0]), np.linalg.inv(target.T) @ held.T
    t, t_true = pose[:3, 3], truth[:3, 3]
    error = max(
        angle((np.trace(pose[:3, :3] @ truth[:3, :3].T) - 1) / 2),
        angle(t @ t_true / (np.linalg.norm(t) * np.linalg.norm(t_true))),
    )

    xy = np.stack(np.meshgrid(*[np.arange(2, 512, 4)] * 2), -1).reshape(-1, 2)
    uv = (xy + 0.5) * 518 / 512 - 0.5
    grid = uv.reshape(128, 128, 2).astype(np.float32)
    first, second = (
        cv2.remap(z, grid, None, cv2.INTER_LINEAR).astype(np.float64).ravel() for z in Z
    )
    known = held.Z[xy[:, 1], xy[:, 0]].astype(np.float64)
    scale = np.median(known[known > 0] / first[known > 0])
    rays = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(K[1]).T
    points = (rays * second[:, None] - t) @ pose[:3, :3] * scale

    world, z = lift(target, xy)
    surface, valid = to_camera(world, held), visible(world, z, held)
    bend = angle((normals(points) * normals(surface)).sum(-1))[smooth(z, valid)]
    p, q = points[valid], surface[valid]
    to_q, to_p = cKDTree(q).query(p)[0], cKDTree(p).query(q)[0]
    precision, recall = (to_q <= RADIUS).mean(), (to_p <= RADIUS).mean()
    return error, [
        100 * (np.linalg.norm(p - q, axis=1) <= RADIUS).mean(),
        np.median(bend),
        50 * (to_q.mean() + to_p.mean()),
        200 * precision * recall / max(precision + recall, 1e-12),
    ]


def pose_auc(errors):
    """Area under the share of pairs below an error, in percent of each limit in ANGLES."""
    x, y = np.r_[0, np.sort(errors)], np.linspace(0, 1, len(errors) + 1)
    out = []
    for limit in ANGLES:
        n = np.searchsorted(x, limit)
        a, b = np.r_[x[:n], limit], np.r_[y[:n], y[n - 1]]
        out.append(50 / limit * (np.diff(a) * (b[1:] + b[:-1])).sum())
    return out


def load_vggt(path):
    from vggt.models.vggt import VGGT

    net = VGGT.from_pretrained(path, enable_point=False, enable_track=False).eval().cuda()
    net.aggregator.to(torch.bfloat16)
    for name, value in (("mean", (0.485, 0.456, 0.406)), ("std", (0.229, 0.224, 0.225))):
        setattr(net.aggregator, f"_resnet_{name}", torch.tensor(value).view(1, 1, 3, 1, 1).cuda())
    return net


@torch.inference_mode()
def reconstruct(net, *images):
    """Return E (2, 3, 4), K (2, 3, 3) and the depth maps Z (2, 518, 518) of two images."""
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    x = [Image.fromarray(im).resize((518, 518), Image.Resampling.BICUBIC) for im in images]
    x = torch.from_numpy(np.stack([np.asarray(im) for im in x])).permute(0, 3, 1, 2)
    x = x.contiguous().cuda().float()[None] / 255
    with torch.autocast("cuda", dtype=torch.bfloat16):
        tokens, start = net.aggregator(x)
    tokens = [t if t is None else t.float() for t in tokens]
    E, K = pose_encoding_to_extri_intri(net.camera_head(tokens)[-1], x.shape[-2:])
    Z, _ = net.depth_head(tokens, images=x, patch_start_idx=start)
    E, K = (a[0].double().cpu().numpy() for a in (E, K))
    return E, K, Z[0, ..., 0].float().cpu().numpy()


def average(x):
    """Mean over 9 x 9 pixels, without the outside of the image."""
    for size, pad in (((1, 9), (0, 4)), ((9, 1), (4, 0))):
        x = F.avg_pool2d(x, size, 1, pad, count_include_pad=False)
    return x


def plane_sweep(held, target, image):
    """Depth (256, 256) of every second pixel of the image, NaN where no plane is in view.

    192 planes from 1 to 10 m are compared with normalized cross-correlation.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def tensor(a):
        return torch.as_tensor(a, dtype=torch.float32, device=device)

    def gray(im):
        return tensor(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255)

    move = np.linalg.inv(held.T) @ target.T
    v, u = np.mgrid[0:512:2, 0:512:2]
    rays = np.stack([u, v, np.ones_like(u)], -1)
    rays = tensor(rays @ (held.K @ move[:3, :3] @ np.linalg.inv(target.K)).T)
    shift = tensor(held.K @ move[:3, 3])
    x, photo = gray(image)[None, None, ::2, ::2], gray(held.image)[None, None]
    mean = average(x)
    std = (average(x.square()) - mean.square()).clamp(min=1e-6).sqrt()
    inverse = torch.linspace(0.1, 1, 192, device=device)
    scores = []
    for part in inverse.split(24):
        q = rays + part[:, None, None, None] * shift
        uv = q[..., :2] / q[..., 2:]
        inside = (q[..., 2] > 0) & (uv.amin(-1) >= 0) & (uv.amax(-1) <= 511)
        y = F.grid_sample(
            photo.expand(len(part), -1, -1, -1),
            uv * (2 / 511) - 1,
            padding_mode="border",
            align_corners=True,
        )
        m = average(y)
        s = (average(y.square()) - m.square()).clamp(min=1e-6).sqrt()
        ncc = (average(x * y) - mean * m) / (s * std)
        scores.append(ncc[:, 0].masked_fill(~inside, -100))
    best, plane = torch.cat(scores).max(0)
    return (1 / inverse[plane]).masked_fill(best < -50, torch.nan).cpu().numpy()


def score_stereo(depth, held, target, row):
    """Score every second pixel of the depth map that both views show."""
    xy = np.stack(np.meshgrid(*[np.arange(0, 512, 2)] * 2), -1).reshape(-1, 2)
    world, z = lift(target, xy)
    valid = (visible(world, z, held) & np.isfinite(depth.ravel())).reshape(256, 256)
    valid[::2] = valid[:, ::2] = False
    if "x" in row:
        x, y = int(row["x"]), int(row["y"])
        u, v = xy.T.reshape(2, 256, 256)
        valid &= (u >= x) & (u < x + SIZE) & (v >= y) & (v < y + SIZE)
    a, b = depth[valid], z.reshape(256, 256)[valid]
    return [100 * (np.maximum(a / b, b / a) < 1.25).mean(), (abs(a - b) / b).mean()]


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("dataset", choices=("RealX3D", "Hypersim"))
    p.add_argument("results", type=Path, help="folder of restored PNG files")
    p.add_argument("root", type=Path, help="folder of the data set")
    p.add_argument("--setting", help="for example clear, or visible with --regions")
    p.add_argument("--group", help="one group")
    p.add_argument("--vggt", default="facebook/VGGT-1B", help="VGGT folder or model id")
    p.add_argument("--stereo", action="store_true", help="plane sweeping instead of VGGT")
    p.add_argument("--regions", help="regions.csv of data_index, with --stereo")
    args = p.parse_args()
    if args.stereo and args.dataset != "RealX3D" or args.regions and not args.stereo:
        p.error("--stereo is for RealX3D, and --regions for --stereo")

    held = {r["group"]: r["held_out"] for r in read_table("reconstruction.csv")}
    rows = read_table(args.regions or "reconstruction.csv")
    rows = select([r for r in rows if r["dataset"] == args.dataset], "group", args.group)
    data = {"RealX3D": RealX3D, "Hypersim": Hypersim}[args.dataset](args.root)
    net = None if args.stereo else load_vggt(args.vggt)
    place, table, errors = places(), [], defaultdict(list)
    names = ("delta1", "absrel") if args.stereo else ("pose", *SCORES[3:])
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("group", *names))
    for n, row in enumerate(rows):
        group = row["group"]
        views = data.view(held[group]), data.view(data.targets[group])
        image = read_image(result(args.results, row, args.setting))
        if args.stereo:
            line = scores = score_stereo(plane_sweep(*views, image), *views, row)
        else:
            error, scores = score_reconstruction(*reconstruct(net, views[0].image, image), *views)
            errors[place[group][0]].append(error)
            line = [error, *scores]
        out.writerow((group, *(f"{v:.4f}" for v in line)))
        table.append(((*place[group], group, n), scores))
    mean = list(nested_mean(table))
    if not args.stereo:
        names, mean = SCORES, [*np.mean([pose_auc(e) for e in errors.values()], 0), *mean]
    print("mean", *(f"{name} {v:.4f}" for name, v in zip(names, mean, strict=True)), sep="  ")


if __name__ == "__main__":
    main()
