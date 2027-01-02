"""Four-view inputs and the training stream."""

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from .observations import project
from .projection import splat

SHAPES = {"raw": (4, 3, 512, 512), "K": (4, 3, 3), "T": (4, 4, 4), "Z": (4, 512, 512)}


def read_input(path):
    """Return raw in [-1, 1], K, T and Z as float32. View 0 is the target."""
    with np.load(path, allow_pickle=False) as f:
        raw, K, T, Z = (f[k] for k in SHAPES)
    if raw.dtype == np.uint8:
        raw = raw.astype(np.float32) / 127.5 - 1.0
    views = [np.ascontiguousarray(x, dtype=np.float32) for x in (raw, K, T, Z)]
    for x, (name, shape) in zip(views, SHAPES.items(), strict=True):
        if x.shape != shape:
            raise ValueError(f"{path}: {name} has shape {x.shape}, expected {shape}")
    return views


def read_seed(path, default=4242):
    with np.load(path, allow_pickle=False) as f:
        return int(f["seed"]) if "seed" in f else default


def fields(rng, count):
    """Smooth random fields (count, 512, 512)."""
    noise = rng.standard_normal((count, 4, 4)).astype(np.float32)
    return np.stack([cv2.resize(n, (512, 512), interpolation=cv2.INTER_CUBIC) for n in noise])


def feather(mask):
    return cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 8)


def defocus(image, rng):
    """Blur (3, 512, 512) with a disc of 4 to 14 pixels radius."""
    y, x = np.mgrid[-16:17, -16:17]
    disc = np.clip(rng.uniform(4, 14) + 0.5 - np.hypot(y, x), 0, 1).astype(np.float32)
    blurred = cv2.filter2D(image.transpose(1, 2, 0), -1, disc / disc.sum())
    return blurred.transpose(2, 0, 1)


def seen_from(mask, K, T, Z, j):
    """A mask of the target's picture plane as view j shows it."""
    camera = [torch.from_numpy(x) for x in (Z[0], K[0], T[0], K[j], T[j])]
    xy, valid, _ = splat(*camera)
    u, v = xy.numpy()
    moved = cv2.remap(mask, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return cv2.GaussianBlur(np.where(valid.numpy(), moved, mask), (0, 0), 2)


class TrainingSet:
    """Groups inputs/<name>.npz with a blurred target and clear references, and the clean target
    clean/<name>.png."""

    def __init__(self, root):
        self.root = Path(root)
        self.names = sorted(p.stem for p in (self.root / "inputs").glob("*.npz"))
        if not self.names:
            raise ValueError(f"No groups in {self.root / 'inputs'}")

    def views(self, name):
        return read_input(self.root / "inputs" / f"{name}.npz")

    def target(self, name):
        with Image.open(self.root / "clean" / f"{name}.png") as im:
            y = np.asarray(im.convert("RGB")).copy()
        return torch.from_numpy(y).permute(2, 0, 1).float() / 127.5 - 1.0

    def stream(self, seed):
        """Yield the four views, their masks and the clean target.

        Four conditions of the references alternate: all blurred, one clear, all clear, and
        complementary. In the last one, the target is blurred in a region, each reference is clear
        in one of three parts of it, and a patch of another group hides part of one reference.

        Which view to read can only be learned if the views differ in quality, so each reference
        draws its own blur. The clean target never contains the patch, and the references are
        shuffled, so their place in the sequence says nothing about their quality.
        """
        rng = np.random.default_rng(seed)
        while True:
            order = rng.permutation(self.names).tolist()
            for i, name in enumerate(order):
                raw, K, T, Z = self.views(name)
                truth = self.target(name)
                kind = i % 4
                refs = rng.permutation([1, 2, 3]).tolist()
                if kind == 3:
                    other = self.views(order[(i + 1) % len(order)])[0]
                    yy, xx = np.ogrid[:512, :512]
                    cy, cx = rng.integers(64, 448, 2)
                    ry, rx = rng.integers(64, 224, 2)
                    mask = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1
                    raw[refs[0], :, mask] = other[refs[0], :, mask]
                    field = fields(rng, 1)[0]
                    blur = feather(field >= np.quantile(field, 1 - rng.uniform(0.3, 1.0)))
                    raw[0] = blur * raw[0] + (1 - blur) * truth.numpy()
                    part = fields(rng, 3).argmax(0) + 1
                    for j in refs:
                        clear = seen_from(feather(part == j), K, T, Z, j)
                        raw[j] = clear * raw[j] + (1 - clear) * defocus(raw[j], rng)
                elif kind < 2:
                    for j in refs[kind:]:
                        raw[j] = defocus(raw[j], rng)
                x, m, _ = project(raw, K, T, Z)
                perm = [0] + rng.permutation([1, 2, 3]).tolist()
                yield x[perm], m[perm], truth[None].cuda()
