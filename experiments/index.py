"""Read the tables of data_index/ and write the inputs of infer.py."""

import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "data_index"
VIEWS = ("target", "ref1", "ref2", "ref3")
sys.path.insert(0, str(ROOT))


def read_table(name):
    with (INDEX / name).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def read_kernels():
    with np.load(INDEX / "kernels.npz") as f:
        return dict(f)


def select(rows, key, name):
    """Keep the row of one group, or all rows."""
    rows = [r for r in rows if name in (None, r[key])]
    if not rows:
        raise SystemExit(f"{name} is not in the table")
    return rows


def save_input(path, raw, K, T, Z, seed):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, raw=raw, K=K, T=T, Z=Z, seed=int(seed))
    print(path, flush=True)


def save_clean(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(path)


def switched(blurred, clear):
    """Yield (setting, views) with one clear reference at a time."""
    for slot in (1, 2, 3):
        views = blurred.copy()
        views[slot] = clear[slot]
        yield f"clear{slot}", views
