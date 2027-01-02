"""Train the LoRA weights on four-view groups."""

import argparse
import json
import math
from pathlib import Path

import torch
from safetensors.torch import save_file

from verbatim.data import TrainingSet
from verbatim.losses import ImageLoss, training_loss
from verbatim.model import WEIGHTS, Network

ACCUMULATE = 16  # samples per update
WARMUP = 100  # updates


def learning_rate(update, updates):
    """Linear warm-up to 1e-4, constant up to half of the updates, cosine down to 1e-5."""
    half = max(WARMUP, updates // 2)
    if update <= half:
        return 1e-4 * min(1.0, update / WARMUP)
    return 1e-5 + 4.5e-5 * (1.0 + math.cos(math.pi * (update - half) / (updates - half)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True, help="folder with inputs/ and clean/")
    p.add_argument("--base", type=Path, required=True, help="Wan2.1-VACE-1.3B-diffusers folder")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--init", type=Path, default=WEIGHTS, help="LoRA weights to start from")
    p.add_argument("--scratch", action="store_true", help="start from Wan 2.1 without --init")
    p.add_argument("--updates", type=int, default=4336)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--seed", type=int, default=4242)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    net = Network(args.base, None if args.scratch else args.init, train=True)
    image_loss = ImageLoss().cuda()
    params = list(net.params.values())
    optimizer = torch.optim.AdamW(params, weight_decay=0.01, betas=(0.9, 0.99))
    rng = torch.Generator().manual_seed(args.seed)
    stream = TrainingSet(args.data).stream(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "log.jsonl").open("w", encoding="utf8") as log:
        for update in range(1, args.updates + 1):
            for _ in range(ACCUMULATE):
                loss, parts = training_loss(net, image_loss, *next(stream), rng)
                (loss / ACCUMULATE).backward()
                log.write(json.dumps({"update": update, **parts}) + "\n")
                log.flush()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(update, args.updates)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if update % args.save_every == 0 or update == args.updates:
                path = args.out / f"update{update:04d}.safetensors"
                save_file({n: v.detach().cpu().contiguous() for n, v in net.params.items()}, path)
                print(path, flush=True)


if __name__ == "__main__":
    main()
