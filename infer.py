"""Restore the first view of four-view inputs.

Project the references into the target camera, encode the aligned views, then sample the target
alone.
"""

import argparse
from pathlib import Path

import torch
from PIL import Image

from verbatim.data import read_input, read_seed
from verbatim.flow import predict
from verbatim.model import WEIGHTS, Network
from verbatim.observations import encode, project


@torch.no_grad()
def restore(net, views, seed):
    frames, masks, _ = project(*views)
    c, ctl = encode(net.codec, frames, masks)
    rgb = net.codec.decode(predict(net, c, ctl, seed))[0].float()
    rgb = ((rgb.clamp(-1, 1) + 1) * 127.5).round().byte()
    return Image.fromarray(rgb.permute(1, 2, 0).cpu().numpy())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, help="NPZ file or folder of NPZ files")
    p.add_argument("output", type=Path, help="folder for the restored PNG files")
    p.add_argument("--base", type=Path, required=True, help="Wan2.1-VACE-1.3B-diffusers folder")
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    p.add_argument("--seed", type=int, help="default: the seed in the input file, or 4242")
    args = p.parse_args()

    paths = sorted(args.input.glob("*.npz")) if args.input.is_dir() else [args.input]
    net = Network(args.base, args.weights)
    args.output.mkdir(parents=True, exist_ok=True)
    for path in paths:
        out = args.output / f"{path.stem}.png"
        seed = read_seed(path) if args.seed is None else args.seed
        restore(net, read_input(path), seed).save(out)
        print(out, flush=True)


if __name__ == "__main__":
    main()
