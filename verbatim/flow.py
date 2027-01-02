"""Flow matching from the blurred target to the clean target, and the Euler sampler.

Target-only sampling: a video model moves all frames at every step, here only the target moves. The
references are observations, so their states are rebuilt from their own latents at every step, and
detail generated in the target never comes back as if a reference had shown it.
"""

import math
from itertools import pairwise

import torch

STEPS = 25
VIEW_LAYERS = tuple(range(20, 30))  # layers whose attention selects the view


def path_time(u, shift=3.0):
    """Map u in [0, 1] to the time t in [0, 1/2], with more weight on noisy times."""
    s = shift * u / (1 + (shift - 1) * u)
    return s / (1 + s)


def target_path(clean, blurred, eps, t):
    """State z_t = E(Y) + t v and velocity v = eps + E(I_0) - 2 E(Y) of the target.

    This is the straight line from the clean latent E(Y) at t = 0 to the mean of the blurred latent
    E(I_0) and noise at t = 1/2. Layout and color stay, fine detail is open.
    """
    v = eps + blurred - 2.0 * clean
    return clean + t * v, v


def states(c, z, eps, t):
    """Target state z_t next to the reference states r_j(t) = (1 - t) E(W_j) + t eps_j.

    All four views have the same noise level, so self-attention can compare them token by token.
    """
    time = t.reshape(-1, 1, 1, 1, 1)
    refs = (1.0 - time) * c[:, :, 1:].float() + time * eps[:, :, 1:]
    return torch.cat((z[:, :, None], refs), 2)


def velocities(net, x, ctl, t, layers=()):
    """Velocity of every view, and the queries and keys of the listed layers."""
    net.record = {}
    net.layers = set(layers)
    v = net.transformer(
        hidden_states=x.to(torch.bfloat16),
        timestep=(t * 1000).float(),
        encoder_hidden_states=net.text.expand(x.shape[0], -1, -1),
        control_hidden_states=ctl,
        control_hidden_states_scale=None,
        return_dict=False,
    )[0]
    return v.float(), net.record


def view_weights(record):
    """Weights a_i(p) (4, 32, 32) with which each target token reads view i at its position p.

        a_i(p) = mean over layers and heads of softmax_i(q_0(p) . k_i(p) / sqrt(d))

    The views are aligned, so the query of the target meets the four keys of the same place.
    """
    weights = []
    for q, k in record.values():
        h, d = q.shape[2:]
        score = (q[:, :1024].float().unsqueeze(1) * k.reshape(1, 4, 1024, h, d).float()).sum(-1)
        weights.append((score / math.sqrt(d)).softmax(1).mean(-1).view(4, 32, 32))
    return torch.stack(weights).mean(0)


@torch.no_grad()
def predict(net, c, ctl, seed, weights=None):
    """Sample the target latent, and append the view weights of each step to the list weights.

    Each Euler step uses the velocity of the target alone, z_t' = z_t + (t' - t) v_0. The references
    are rebuilt from their own latents at each time, with noise that is drawn once.
    """
    eps = torch.randn(c.shape, generator=torch.Generator().manual_seed(seed)).to(c.device)
    z = ((c.float() + eps) * 0.5)[:, :, 0]
    times = path_time(torch.linspace(1.0, 0.0, STEPS + 1, dtype=torch.float64)).tolist()
    for t, next_t in pairwise(times):
        time = torch.full((1,), t, device=c.device)
        layers = () if weights is None else VIEW_LAYERS
        v, record = velocities(net, states(c, z, eps, time), ctl, time, layers)
        if weights is not None:
            weights.append(view_weights(record))
        z = z + (next_t - t) * v[:, :, 0]
    return z
