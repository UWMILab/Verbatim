"""Block the attention of the target to one reference and restore the target without it.

Each target token is cut off from a region of the reference around its own position:

same      the token at the same position
near      the 3 x 3 tokens around it
outside   all tokens but these 3 x 3
view      the entire reference
"""

import torch
from common import load, parser, save

from verbatim.flow import predict
from verbatim.observations import encode, project

REGIONS = ("same", "near", "outside", "view")


def attention_mask(place, region):
    """Mask (4096, 4096), False where a target token may not read the view at this place."""
    y, x = torch.meshgrid(torch.arange(32), torch.arange(32), indexing="ij")
    y, x = y.flatten(), x.flatten()
    near = ((y[:, None] - y).abs() <= 1) & ((x[:, None] - x).abs() <= 1)
    blocked = {
        "same": torch.eye(1024, dtype=torch.bool),
        "near": near,
        "outside": ~near,
        "view": torch.ones_like(near),
    }[region]
    mask = torch.ones(4096, 4096, dtype=torch.bool)
    mask[:1024, 1024 * place : 1024 * (place + 1)] = ~blocked
    return mask.cuda()


@torch.no_grad()
def restore(net, views, seed, reference, region, blocks):
    frames, masks, order = project(*views)
    c, ctl = encode(net.codec, frames, masks)
    net.masks = dict.fromkeys(blocks, attention_mask(order.index(reference), region))
    return net.codec.decode(predict(net, c, ctl, seed))[0]


def main():
    p = parser(__doc__)
    p.add_argument("--reference", type=int, choices=(1, 2, 3), default=1)
    p.add_argument("--region", choices=REGIONS, default="near")
    p.add_argument("--blocks", type=int, nargs=2, default=(0, 29), help="first and last block")
    args = p.parse_args()
    blocks = range(args.blocks[0], args.blocks[1] + 1)
    net, inputs = load(args)
    for name, views, seed in inputs:
        image = restore(net, views, seed, args.reference, args.region, blocks)
        save(args.output / f"{name}.png", image)


if __name__ == "__main__":
    main()
