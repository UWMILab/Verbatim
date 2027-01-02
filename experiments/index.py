"""Read the tables of data_index/ and COLMAP cameras, and write the inputs of infer.py."""

import csv
import struct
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


def pose(cam):
    """Camera-to-world matrix of a COLMAP world-to-camera quaternion and translation."""
    w, x, y, z, *t = (float(cam[k]) for k in ("qw", "qx", "qy", "qz", "tx", "ty", "tz"))
    R = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    out = np.eye(4)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ np.array(t)
    return out.astype(np.float32)


def read_colmap(folder):
    """Return {camera: parameters} and {image: (camera, camera-to-world matrix)}."""
    cameras, images = {}, {}
    with (folder / "cameras.bin").open("rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            camera, model, _, _ = struct.unpack("<iiQQ", f.read(24))
            n = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8}[model]
            cameras[camera] = struct.unpack(f"<{n}d", f.read(8 * n))
    with (folder / "images.bin").open("rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            _, *values, camera = struct.unpack("<i7di", f.read(64))
            name = b"".join(iter(lambda: f.read(1), b"\0")).decode()
            f.seek(24 * struct.unpack("<Q", f.read(8))[0], 1)
            keys = ("qw", "qx", "qy", "qz", "tx", "ty", "tz")
            images[name] = camera, pose(dict(zip(keys, values, strict=True)))
    return cameras, images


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
