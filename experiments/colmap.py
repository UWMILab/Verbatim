"""COLMAP cameras."""

import struct

import numpy as np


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
