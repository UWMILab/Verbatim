"""Align the references with the target and build the VACE control.

Independent alignment: each reference is projected into the target camera on its own. The aligned
views are neither merged nor ranked here. A photo that is blurred or occluded in one place can still
supply the detail of another place, and the attention of the network decides which view to read.
"""

import numpy as np
import torch
from torch.nn import functional as F

from .projection import close_pinholes, gaussian, local_scale, splat, warp

MIN_COVERAGE = 256  # target pixels
LOW_PASS = 8.0  # sigma in pixels


@torch.no_grad()
def project(raw, K, T, Z, device="cuda"):
    """Project each reference into the target camera.

    Returns four frames W, their 128 x 128 masks M and their places in the input: the target first,
    then the references by decreasing coverage. A mask is 1 where the model has to fill in.
    Uncovered pixels and missing references show the target. With the projected colors P, the
    coverage F, the target I_0 and a Gaussian low-pass filter G, each reference becomes

        U = P where F = 1, else I_0,     W = U - G(U) + G(I_0) where F = 1, else I_0.

    Blur removes the detail of the target but keeps its low band. With that band in all views, the
    candidates at one place differ in their detail alone, not in exposure or shading.
    """
    rgb, K, T, Z = (
        torch.as_tensor(np.ascontiguousarray(x), device=device, dtype=torch.float32)
        for x in (raw, K, T, Z)
    )
    sources = []
    for i in range(1, 4):
        xy, valid, _ = splat(Z[i], K[i], T[i], K[0], T[0])
        count = int(valid.sum())
        if count >= MIN_COVERAGE:
            color = warp(rgb[i], xy, valid, scale=local_scale(xy, valid)).clamp(-1, 1)
            sources.append((count, i, color * valid[None].float(), valid))
    sources.sort(key=lambda s: -s[0])
    order = [0] + [s[1] for s in sources]
    order += [i for i in range(4) if i not in order]

    target = rgb[0]
    low = gaussian(target, LOW_PASS)
    frames = [target]
    masks = [target.new_ones(128, 128)]
    for _, _, color, valid in sources:
        color, valid = close_pinholes(color, valid)
        whole = torch.where(valid[None], color, target)
        adjusted = whole - gaussian(whole, LOW_PASS) + low
        frames.append(torch.where(valid[None], adjusted, target))
        masks.append((F.avg_pool2d(valid[None, None].float(), 4)[0, 0] < 0.5).float())
    while len(frames) < 4:
        frames.append(target)
        masks.append(masks[0])
    return torch.stack(frames), torch.stack(masks), order


@torch.no_grad()
def encode(codec, frames, masks):
    """Return the view latents E(W) (1, 16, 4, 64, 64) and the control C (1, 96, 4, 64, 64).

    For each view, C = [E((1 - M) W), E(M W), Pack(M)] holds the part to keep, the part to generate
    and the mask. It is free of noise and computed once, so every step sees the same observations.
    """
    latent = codec.encode(frames).view(1, 4, 16, 64, 64).transpose(1, 2)
    mask = F.interpolate(
        masks[:, None].float(), size=512, mode="bilinear", align_corners=False
    ).clamp(0, 1)
    inactive = codec.encode(frames * (1 - mask))
    reactive = codec.encode(frames * mask)
    channels = mask.reshape(4, 64, 8, 64, 8).permute(0, 2, 4, 1, 3).reshape(4, 64, 64, 64)
    control = torch.cat([inactive, reactive, channels.to(inactive.dtype)], 1)
    return latent, control.unsqueeze(0).transpose(1, 2).to(torch.bfloat16)
