import torch


def apply_rope(x):
    # Extract BTC
    B, T, C = x.shape

    # Split into pairs
    x = x.view(B, T, C // 2, 2)

    # Create sin/cos
    pos = torch.arange(T, device=x.device).float()
    dim = torch.arange(C // 2, device=x.device).float()

    freqs = 1.0 / (10000 ** (dim / (C // 2)))
    angles = pos[:, None] * freqs[None, :]

    sin = angles.sin()[None, :, :]
    cos = angles.cos()[None, :, :]

    # Split x1, x2
    x1 = x[..., 0]
    x2 = x[..., 1]

    # Apply rotation
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos

    # Recombine
    x = torch.stack([out1, out2], dim=-1)

    return x.view(B, T, C)
