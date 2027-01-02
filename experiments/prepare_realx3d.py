"""Prepare the 192 RealX3D groups.

Each view is the central 1024 x 1024 crop, resized to 512 x 512. Depth is estimated on the full
photographs, resized to 512 x 340 and padded to a square, then cut to the crop. The settings differ
in the references: blurred, one_clear and clear. With --switch, one reference at a time is clear and
the depth stays that of the setting blurred.
"""

import argparse
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from colmap import pose
from index import VIEWS, read_table, save_clean, save_input, select, switched
from PIL import Image

from verbatim import depth


def center(w, h):
    return (w - 1024) // 2, (h - 1024) // 2


def crop(image):
    x, y = center(*image.size)
    image = image.crop((x, y, x + 1024, y + 1024))
    return np.asarray(image.resize((512, 512), Image.Resampling.LANCZOS))


def intrinsics(cam):
    fx, fy, cx, cy = (float(cam[k]) for k in ("fx", "fy", "cx", "cy"))
    w, h = int(cam["width"]), int(cam["height"])
    x, y = center(w, h)
    full = [[fx * 512 / w, 0, cx * 512 / w - 0.5], [0, fy * 340 / h, cy * 340 / h + 85.5]]
    patch = [[fx * 0.5, 0, (cx - x) * 0.5 - 0.5], [0, fy * 0.5, (cy - y) * 0.5 - 0.5]]
    return [np.array([*K, [0, 0, 1]], dtype=np.float32) for K in (full, patch)]


@lru_cache(32)
def photograph(path):
    with Image.open(path) as im:
        small = np.asarray(im.resize((512, 340), Image.Resampling.LANCZOS))
        patch = crop(im)
    full = np.pad(small, ((86, 86), (0, 0), (0, 0)), mode="edge")
    return full.transpose(2, 0, 1), patch.transpose(2, 0, 1)


def load(root, cams, row):
    """Return (raw, K, T) of the full photographs and of the crops."""
    views = [cams[row[k]] for k in VIEWS]
    images = [photograph(root / v["file"]) for v in views]
    K = [intrinsics(v) for v in views]
    T = np.stack([pose(v) for v in views])
    return [(np.stack([im[n] for im in images]), np.stack([k[n] for k in K]), T) for n in (0, 1)]


def crop_depth(K_full, K_patch, depth):
    """Resample full-frame depth into the crops, linearly in inverse depth."""
    out = []
    for A, B, z in zip(K_full, K_patch, depth, strict=True):
        H = B.astype(np.float64) @ np.linalg.inv(A.astype(np.float64))
        inverse = cv2.warpPerspective(
            1.0 / z, H, (512, 512), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        out.append(1.0 / inverse)
    return np.stack(out).astype(np.float32)


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("root", type=Path, help="folder with dynamic/ and defocus_strong/ of data_4")
    p.add_argument("output", type=Path, help="inputs/ and clean/ are written here")
    p.add_argument("--da3", default=depth.DA3, help="DA3 folder or model id")
    p.add_argument("--target", help="one target, for example Chocolate_0001")
    p.add_argument("--switch", action="store_true", help="clear one reference at a time")
    args = p.parse_args()

    rows = {r["group"]: r for r in select(read_table("realx3d.csv"), "id", args.target)}
    cams = {r["file"]: r for r in read_table("realx3d_cameras.csv")}
    model = depth.load_da3(args.da3)
    for group, row in rows.items():
        if row["setting"] == "blurred":
            with Image.open(args.root / row["target"].replace("/train/", "/val/")) as im:
                save_clean(args.output / "clean" / f"{row['id']}.png", crop(im))
        elif args.switch:
            continue
        full, (raw, K, T) = load(args.root, cams, row)
        Z = depth.calibrate(*full, depth.estimate(model, *full))
        Z = crop_depth(full[1], K, Z)
        outputs = {group: raw}
        if args.switch:
            clear = load(args.root, cams, rows[f"{row['id']}__clear"])[1][0]
            outputs = {f"{row['id']}__{s}": views for s, views in switched(raw, clear)}
        for name, views in outputs.items():
            save_input(args.output / "inputs" / f"{name}.npz", views, K, T, Z, row["seed"])


if __name__ == "__main__":
    main()
