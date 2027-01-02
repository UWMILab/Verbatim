"""Command line and file handling of the experiments."""

import argparse
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from verbatim.data import read_input, read_seed
from verbatim.model import WEIGHTS, Network


def parser(description):
    p = argparse.ArgumentParser(
        description=description, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("input", type=Path, help="NPZ file or folder of NPZ files")
    p.add_argument("output", type=Path, help="output folder")
    p.add_argument("--base", type=Path, required=True, help="Wan2.1-VACE-1.3B-diffusers folder")
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    return p


def load(args):
    """Return the network and a list of (name, views, seed)."""
    paths = sorted(args.input.glob("*.npz")) if args.input.is_dir() else [args.input]
    inputs = [(path.stem, read_input(path), read_seed(path)) for path in paths]
    return Network(args.base, args.weights), inputs


def save(path, image):
    """Save (3, H, W) in [-1, 1] as a PNG file."""
    rgb = ((image.float().clamp(-1, 1) + 1) * 127.5).round().byte()
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb.permute(1, 2, 0).cpu().numpy()).save(path)
    print(path, flush=True)
