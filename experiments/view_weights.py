"""Show which view the target reads at each place.

For every input this writes <name>.npy with the weights (4, 32, 32) of the target and the three
references, averaged over the sampling steps, and <name>.png with the aligned views above and their
weights below, from dark (0) to bright (1).
"""

import cv2
import numpy as np
import torch
from common import load, parser, save

from verbatim.flow import predict
from verbatim.observations import encode, project


@torch.no_grad()
def read_weights(net, views, seed):
    """Return the aligned views and their weights in the order of the input."""
    frames, masks, order = project(*views)
    c, ctl = encode(net.codec, frames, masks)
    steps = []
    predict(net, c, ctl, seed, steps)
    places = np.argsort(order).tolist()
    return frames[places].cpu(), torch.stack(steps).mean(0)[places].cpu()


def main():
    args = parser(__doc__).parse_args()
    net, inputs = load(args)
    for name, views, seed in inputs:
        frames, weights = read_weights(net, views, seed)
        gray = (weights * 255).round().byte().numpy().repeat(16, 1).repeat(16, 2)
        maps = np.stack([cv2.applyColorMap(w, cv2.COLORMAP_INFERNO)[:, :, ::-1] for w in gray])
        maps = torch.from_numpy(maps).permute(0, 3, 1, 2) / 127.5 - 1
        sheet = torch.cat([torch.cat([*row], 2) for row in (frames, maps)], 1)
        save(args.output / f"{name}.png", sheet)
        np.save(args.output / f"{name}.npy", weights.numpy())
        print("mean weight of target and references:", weights.mean((1, 2)).numpy().round(3))


if __name__ == "__main__":
    main()
