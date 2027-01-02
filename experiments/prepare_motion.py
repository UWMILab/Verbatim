"""Prepare the ETH3D, Hypersim and ScanNet++ groups with motion blur.

In the setting blurred all four views are blurred, in clear only the target is. With --switch, one
reference at a time is clear and the depth stays that of the setting blurred.
"""

import argparse
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from index import (
    VIEWS,
    read_colmap,
    read_kernels,
    read_table,
    save_clean,
    save_input,
    select,
    switched,
)
from PIL import Image

from verbatim import depth

DATASETS = ("ETH3D", "Hypersim", "ScanNet++_iPhone")
FULL, SMALL = (1920, 1440), (512, 384)  # ScanNet++ iPhone frames


def blur(image, kernel, border=cv2.BORDER_REFLECT):
    out = cv2.filter2D(image.astype(np.float32), -1, kernel, borderType=border)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def tone_map(path, scale):
    """The tone mapping of Hypersim's scene_generate_images_tonemap.py."""
    import h5py

    with h5py.File(path) as f:
        rgb = f["dataset"][:].astype(np.float32)
    with np.errstate(invalid="ignore", over="ignore"):
        image = np.clip(np.power(np.maximum(scale * rgb, 0), 1 / 2.2), 0, 1)
    return Image.fromarray((image * 255).astype(np.uint8))


class Crops:
    """512 x 512 crops of ETH3D and Hypersim with their cameras, from views.csv."""

    def __init__(self, root):
        self.root = root
        self.rows = {r["view"]: r for r in read_table("views.csv")}

    def image(self, view):
        r = self.rows[view]
        path = self.root / r["file"]
        if r["tonemap_scale"]:
            image = tone_map(path, float(r["tonemap_scale"]))
        else:
            image = Image.open(path).convert("RGB")
        x, y, side = (int(r[k]) for k in ("x", "y", "side"))
        image = image.crop((x, y, x + side, y + side))
        return np.asarray(image.resize((512, 512), Image.Resampling.BICUBIC))

    def load(self, row):
        views = [row[k] for k in VIEWS]
        K = [[self.rows[v][f"k{i}{j}"] for i in range(3) for j in range(3)] for v in views]
        T = [[self.rows[v][f"t{i}{j}"] for i in range(3) for j in range(4)] for v in views]
        K = np.array(K, np.float32).reshape(4, 3, 3)
        T = np.array(T, np.float32).reshape(4, 3, 4)
        T = np.concatenate([T, np.tile(np.float32([[[0, 0, 0, 1]]]), (4, 1, 1))], 1)
        return np.stack([self.image(v) for v in views]), K, T


class Phone:
    """Undistorted ScanNet++ iPhone frames with their COLMAP cameras."""

    def __init__(self, root):
        self.root = root

    @lru_cache(1)
    def scene(self, name):
        """Return the undistortion maps, the intrinsics and the poses of a scene."""
        folder = self.root / name / "merge_dslr_iphone/colmap/sparse_render_rgb"
        intrinsics, images = read_colmap(folder)
        images = {n: v for n, v in images.items() if n.startswith("iphone/")}
        (camera,) = {c for c, _ in images.values()}
        fx, fy, cx, cy, *distortion = intrinsics[camera]
        K, D = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]), np.array(distortion)
        new, _ = cv2.getOptimalNewCameraMatrix(K, D, FULL, 0, FULL)
        maps = cv2.initUndistortRectifyMap(K, D, None, new, FULL, cv2.CV_16SC2)
        s = SMALL[0] / FULL[0]
        pad = (512 - SMALL[1]) // 2  # the frames are padded to 512 rows
        resize = np.array([[s, 0, 0.5 * s - 0.5], [0, s, pad + 0.5 * s - 0.5], [0, 0, 1]])
        return maps, (resize @ new).astype(np.float32), {n: T for n, (_, T) in images.items()}

    def image(self, root, file):
        data = np.fromfile(root / file, np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        maps, _, _ = self.scene(file.split("/")[0])
        image = cv2.remap(image, *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return cv2.resize(image, SMALL, interpolation=cv2.INTER_AREA)[:, :, ::-1]

    def load(self, row, root=None):
        files = [row[k] for k in VIEWS]
        _, K, poses = self.scene(row["scene"])
        T = np.stack([poses[f.split("/images/")[1]] for f in files])
        return np.stack([self.image(root or self.root, f) for f in files]), np.stack([K] * 4), T


def to_input(views):
    """Pad phone frames to 512 rows and put the channels first."""
    pad = (512 - views.shape[1]) // 2
    views = np.pad(views, ((0, 0), (pad, pad), (0, 0), (0, 0)), mode="edge")
    return np.ascontiguousarray(views.transpose(0, 3, 1, 2))


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("dataset", choices=DATASETS)
    p.add_argument("root", type=Path, help="folder that holds the scene folders")
    p.add_argument("output", type=Path, help="inputs/ and clean/ are written here")
    p.add_argument("--blurred", type=Path, help="scannetpp folder of GARD-eval-bench")
    p.add_argument("--da3", default=depth.DA3, help="DA3 folder or model id")
    p.add_argument("--group", help="one group")
    p.add_argument("--switch", action="store_true", help="clear one reference at a time")
    args = p.parse_args()
    phone = args.dataset == "ScanNet++_iPhone"
    if phone and args.blurred is None:
        p.error("ScanNet++_iPhone needs --blurred")

    rows = [r for r in read_table("motion.csv") if r["dataset"] == args.dataset]
    source = Phone(args.root) if phone else Crops(args.root)
    kernels = {} if phone else read_kernels()
    model = depth.load_da3(args.da3)
    for row in select(rows, "group", args.group):
        clean, K, T = source.load(row)
        if phone:
            views = source.load(row, args.blurred)[0]
        else:
            views = [blur(im, kernels[row[k]]) for im, k in zip(clean, VIEWS, strict=True)]
        blurred, clear = to_input(np.stack(views)), to_input(clean)
        clear[0] = blurred[0]
        save_clean(args.output / "clean" / f"{row['group']}.png", clean[0])
        settings = [("blurred", blurred), ("clear", clear)]
        if args.switch:
            settings = list(switched(blurred, clear))
            Z = depth.calibrate(blurred, K, T, depth.estimate(model, blurred, K, T))
        for setting, raw in settings:
            if not args.switch:
                Z = depth.calibrate(raw, K, T, depth.estimate(model, raw, K, T))
            path = args.output / "inputs" / f"{row['group']}__{setting}.npz"
            save_input(path, raw, K, T, Z, row["seed"])


if __name__ == "__main__":
    main()
