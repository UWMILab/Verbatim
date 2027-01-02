"""Replace one design choice of Verbatim at inference, with the same weights.

not_aligned   the references enter as they are, without projection
averaged      the projected references are averaged into one image
updated       the references are sampled together with the target, as in a video model
"""

from itertools import pairwise

import torch
import torch.nn.functional as F
from common import load, parser, save

from verbatim.flow import STEPS, path_time, predict, velocities
from verbatim.observations import LOW_PASS, MIN_COVERAGE, encode, project
from verbatim.projection import close_pinholes, gaussian, local_scale, splat, warp

VARIANTS = ("verbatim", "not_aligned", "averaged", "updated")


def not_aligned(raw):
    frames = torch.as_tensor(raw, device="cuda")
    masks = frames.new_zeros(4, 128, 128)
    masks[0] = 1
    return frames, masks


def averaged(raw, K, T, Z):
    rgb, K, T, Z = (torch.as_tensor(x, device="cuda") for x in (raw, K, T, Z))
    target = rgb[0]
    total, count = torch.zeros_like(target), torch.zeros_like(target[0])
    for i in range(1, 4):
        xy, valid, _ = splat(Z[i], K[i], T[i], K[0], T[0])
        if int(valid.sum()) >= MIN_COVERAGE:
            color = warp(rgb[i], xy, valid, scale=local_scale(xy, valid)).clamp(-1, 1)
            color, valid = close_pinholes(color, valid)
            total += color * valid
            count += valid
    valid = count > 0
    whole = torch.where(valid[None], total / count.clamp(min=1), target)
    adjusted = whole - gaussian(whole, LOW_PASS) + gaussian(target, LOW_PASS)
    frame = torch.where(valid[None], adjusted, target)
    mask = (F.avg_pool2d(valid[None, None].float(), 4)[0, 0] < 0.5).float()
    full = target.new_ones(128, 128)
    return torch.stack([target, frame, target, target]), torch.stack([full, mask, full, full])


def predict_all(net, c, ctl, seed):
    """Advance all four views with their own velocities."""
    eps = torch.randn(c.shape, generator=torch.Generator().manual_seed(seed)).to(c.device)
    z = (c.float() + eps) * 0.5
    times = path_time(torch.linspace(1.0, 0.0, STEPS + 1, dtype=torch.float64)).tolist()
    for t, next_t in pairwise(times):
        v, _ = velocities(net, z, ctl, torch.full((1,), t, device=c.device))
        z = z + (next_t - t) * v
    return z[:, :, 0].contiguous()


@torch.no_grad()
def restore(net, views, seed, variant):
    if variant == "not_aligned":
        frames, masks = not_aligned(views[0])
    elif variant == "averaged":
        frames, masks = averaged(*views)
    else:
        frames, masks, _ = project(*views)
    c, ctl = encode(net.codec, frames, masks)
    sampler = predict_all if variant == "updated" else predict
    return net.codec.decode(sampler(net, c, ctl, seed))[0]


def main():
    p = parser(__doc__)
    p.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    args = p.parse_args()
    net, inputs = load(args)
    for name, views, seed in inputs:
        for variant in args.variants:
            save(args.output / variant / f"{name}.png", restore(net, views, seed, variant))


if __name__ == "__main__":
    main()
