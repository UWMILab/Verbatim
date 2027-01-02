"""Prepare the 175 STRinGS-360 windows and the 400 character edits.

All windows have 512 x 512 pixels at native resolution, and only the target is blurred. With
--edits, one character of one reference changes, and the other references do not show it:

kept       the reference as it is
replaced   the character becomes another one of the same word
hidden     the character takes the color of its background
"""

import argparse
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from index import VIEWS, read_kernels, read_table, save_clean, save_input, select
from PIL import Image
from prepare_motion import blur

from verbatim import depth

SEED = 4242


@lru_cache(16)
def photograph(root, capture, photo):
    (path,) = (root / capture.capitalize() / "images").glob(f"{photo}.*")
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def load(root, cams, row):
    """Return the clean windows, K and T."""
    views, K, T = [], [], []
    for i, view in enumerate(VIEWS):
        x, y = int(row[f"x{i}"]), int(row[f"y{i}"])
        cam = cams[row["capture"], row[view]]
        fx, fy, cx, cy = (float(cam[k]) for k in ("fx", "fy", "cx", "cy"))
        pose = [float(cam[f"t{a}{b}"]) for a in range(3) for b in range(4)]
        views.append(photograph(root, row["capture"], row[view])[y : y + 512, x : x + 512])
        K.append([[fx, 0, cx - x], [0, fy, cy - y], [0, 0, 1]])
        T.append([*np.reshape(pose, (3, 4)), [0, 0, 0, 1]])
    return np.stack(views), np.array(K, np.float32), np.array(T, np.float32)


def transform(points, H):
    """Apply a homography to points (N, 2)."""
    return cv2.perspectiveTransform(np.float32(points)[:, None], H)[:, 0]


def draw_edits(raw, row, covers):
    """Return the views of the three conditions for a row of text_edits.csv.

    The homography H takes the word upright. There, char is the box of the changed character and
    source that of the character that replaces it.
    """
    raw = raw.copy()
    for c in covers:
        polygon = np.array(c["polygon"].split(), np.float32).reshape(-1, 2)
        mask = cv2.fillConvexPoly(np.zeros((512, 512), np.uint8), np.int32(np.rint(polygon)), 1)
        size = 2 * int(c["pad"]) + 1
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
        color = np.array([[int(c[k])] for k in "rgb"], np.uint8)
        raw[int(c["reference"][3])][:, mask > 0] = color

    H = np.array([[float(row[f"h{i}{j}"]) for j in range(3)] for i in range(3)])
    back = np.linalg.inv(H)
    x0, x1, y0, y1 = (int(row[f"char_{k}"]) for k in ("x0", "x1", "y0", "y1"))
    u0, u1, v0, v1 = (int(row[f"source_{k}"]) for k in ("x0", "x1", "y0", "y1"))
    corners = transform(np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]), back)
    (left, top), (right, bottom) = np.floor(corners.min(0)), np.ceil(corners.max(0))
    y, x = np.mgrid[int(top) : int(bottom) + 1, int(left) : int(right) + 1].reshape(2, -1)
    a, b = transform(np.c_[x, y], H).T
    inside = (a >= x0) & (a < x1) & (b >= y0) & (b < y1)
    x, y, a, b = x[inside], y[inside], a[inside], b[inside]

    reference = raw[int(row["reference"][3])].transpose(1, 2, 0)
    u = u0 + (a - x0) * (u1 - u0) / (x1 - x0)
    v = v0 + (b - y0) * (v1 - v0) / (y1 - y0)
    u, v = np.ascontiguousarray(transform(np.c_[u, v], back).T)[:, :, None]
    source = cv2.remap(np.ascontiguousarray(reference), u, v, cv2.INTER_CUBIC)[:, 0]
    border = (a - x0 < 1.9) | (x1 - a < 1.9) | (b - y0 < 2.6) | (y1 - b < 2.6)
    paper = np.median(reference[y, x][border], axis=0)
    shift = np.clip(paper - np.median(source[border], axis=0), -14, 14)
    new = np.clip(np.rint(source.astype(np.float32) + shift), 0, 255).astype(np.uint8)

    views = {"kept": raw, "replaced": raw.copy(), "hidden": raw.copy()}
    j = int(row["reference"][3])
    views["replaced"][j][:, y, x] = new.T
    views["hidden"][j][:, y, x] = np.rint(paper).astype(np.uint8)[:, None]
    return views


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("root", type=Path, help="STRinGS-360 folder with Books/, Chemicals/, ...")
    p.add_argument("output", type=Path, help="inputs/ and clean/ are written here")
    p.add_argument("--da3", default=depth.DA3, help="DA3 folder or model id")
    p.add_argument("--group", help="one window, for example books_00001_0")
    p.add_argument("--edits", action="store_true", help="write the character edits")
    args = p.parse_args()

    cams = {(r["capture"], r["photo"]): r for r in read_table("text_cameras.csv")}
    edits, covers = read_table("text_edits.csv"), read_table("text_covers.csv")
    kernels = read_kernels()
    model = depth.load_da3(args.da3)
    for row in select(read_table("text.csv"), "group", args.group):
        words = [e for e in edits if e["group"] == row["group"]]
        if args.edits and not words:
            continue
        views, K, T = load(args.root, cams, row)
        save_clean(args.output / "clean" / f"{row['group']}.png", views[0])
        views[0] = blur(views[0], kernels[row["group"]])
        raw = np.ascontiguousarray(views.transpose(0, 3, 1, 2))
        Z = depth.calibrate(raw, K, T, depth.estimate(model, raw, K, T))
        outputs = {row["group"]: raw}
        if args.edits:
            outputs = {
                f"{e['id']}__{condition}": x
                for e in words
                for condition, x in draw_edits(
                    raw, e, [c for c in covers if c["id"] == e["id"]]
                ).items()
            }
        for name, x in outputs.items():
            save_input(args.output / "inputs" / f"{name}.npz", x, K, T, Z, SEED)


if __name__ == "__main__":
    main()
