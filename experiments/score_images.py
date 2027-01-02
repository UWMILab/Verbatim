"""Score restored images against the clean photos.

LPIPS and DISTS measure the perceptual distance. Recall is the share of the contours of the clean
photo that the restored image shows within one pixel, and precision the share of the restored
contours that the clean photo shows. The last line averages over the regions of a group, the groups
of a crop, the crops of a camera, the cameras of a scene and the scenes.

With --setting, the restored images are <group>__<setting>.png. With --regions, 96 x 96 regions
are scored, and the setting can be a column of that table: visible, hidden, distractor or other
then selects the image whose clear reference is the one in this column.
"""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from index import read_table
from PIL import Image

SIZE = 96  # pixels of a region
METRICS = ("lpips", "dists", "recall", "precision")


def perceptual_metrics():
    """LPIPS and DISTS for images in [0, 1]."""
    import DISTS_pytorch
    import lpips

    device = "cuda" if torch.cuda.is_available() else "cpu"
    alex = lpips.LPIPS(net="alex", verbose=False).eval().to(device)
    dists = DISTS_pytorch.DISTS(load_weights=False)
    path = Path(DISTS_pytorch.__file__).parent / "weights.pt"
    for name, value in torch.load(path, map_location="cpu", weights_only=True).items():
        getattr(dists, name).data.copy_(value)
    dists.eval().to(device)

    @torch.no_grad()
    def measure(image, truth):
        x, y = (
            torch.from_numpy(a.copy()).permute(2, 0, 1)[None].float().to(device) / 255
            for a in (image, truth)
        )
        return {"lpips": float(alex(x, y, normalize=True)), "dists": float(dists(x, y))}

    return measure


def contours(image):
    gray = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), (5, 5), 1)
    return cv2.Canny(gray, 50, 100, L2gradient=True) > 0


def contour_scores(image, truth, radius=1):
    a, b = contours(image), contours(truth)
    to_a, to_b = (
        cv2.distanceTransform((~e).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        for e in (a, b)
    )
    return {
        "recall": 100 * float((to_a[b] <= radius).mean()) if b.any() else float("nan"),
        "precision": 100 * float((to_b[a] <= radius).mean()) if a.any() else float("nan"),
    }


def read_image(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def places():
    """Return {group: (scene, camera, crop)} of the benchmark."""
    groups = {r["group"]: (r["scene"], r["camera"], r["target"]) for r in read_table("motion.csv")}
    return groups | {r["id"]: (r["scene"], r["id"], r["id"]) for r in read_table("realx3d.csv")}


def nested_mean(rows):
    """Average (key, scores) over the last entry of the keys until none is left."""
    while rows[0][0]:
        parts = defaultdict(list)
        for key, scores in rows:
            parts[key[:-1]].append(scores)
        rows = [(key, np.nanmean(part, 0)) for key, part in parts.items()]
    return rows[0][1]


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("results", type=Path, help="folder of restored PNG files")
    p.add_argument("clean", type=Path, help="folder of clean <group>.png")
    p.add_argument("--setting", help="for example blurred, clear or visible")
    p.add_argument("--regions", help="regions.csv or distractors.csv of data_index")
    args = p.parse_args()

    groups = {path.stem for path in args.clean.glob("*.png")}
    if args.regions:
        rows = [r for r in read_table(args.regions) if r["group"] in groups]
    else:
        rows = [{"group": g, "x": 0, "y": 0} for g in sorted(groups)]

    measure, place = perceptual_metrics(), places()
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("group", "x", "y", *METRICS))
    table = []
    for n, r in enumerate(rows):
        setting, x, y = args.setting, int(r["x"]), int(r["y"])
        if setting in r:
            setting = r[setting].replace("ref", "clear")
        name = f"{r['group']}__{setting}.png" if setting else f"{r['group']}.png"
        image, truth = read_image(args.results / name), read_image(args.clean / f"{r['group']}.png")
        pad = (len(image) - len(truth)) // 2  # phone frames have 384 rows
        image = image[pad : pad + len(truth)]
        if args.regions:
            image, truth = (a[y : y + SIZE, x : x + SIZE] for a in (image, truth))
        scores = measure(image, truth) | contour_scores(image, truth)
        scores = [scores[m] for m in METRICS]
        out.writerow((r["group"], x, y, *(f"{v:.4f}" for v in scores)))
        table.append(((*place.get(r["group"], ("", "", "")), r["group"], n), scores))
    out.writerow(("mean", "", "", *(f"{v:.4f}" for v in nested_mean(table))))


if __name__ == "__main__":
    main()
