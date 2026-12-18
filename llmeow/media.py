"""Saving images and videos, and checking whether the model copies its training data."""

import imageio
import numpy as np
import torch
from PIL import Image


def save_row(images, path):
    """List of (H, W, 3) uint8 arrays -> one PNG, side by side."""
    Image.fromarray(np.concatenate(images, axis=1)).save(path)


def save_grid(images, path, cols):
    rows = [np.concatenate(images[i:i + cols], axis=1) for i in range(0, len(images), cols)]
    if len(rows) > 1 and rows[-1].shape != rows[0].shape:  # pad an incomplete last row
        pad = np.zeros_like(rows[0])
        pad[:, :rows[-1].shape[1]] = rows[-1]
        rows[-1] = pad
    Image.fromarray(np.concatenate(rows, axis=0)).save(path)


def reveal_video(images, path, grid=16, fps=30, hold_sec=2):
    """Reveal each image patch by patch (one 16x16 patch per token) in generation order."""
    strip = np.concatenate(images, axis=1)
    size = images[0].shape[0]
    patch = size // grid
    frames = []
    for t in range(grid * grid + 1):
        f = np.zeros_like(strip)
        r, c = divmod(t, grid)
        for k in range(len(images)):
            x0 = k * size
            f[:r * patch, x0:x0 + size] = strip[:r * patch, x0:x0 + size]
            f[r * patch:(r + 1) * patch, x0:x0 + c * patch] = strip[r * patch:(r + 1) * patch, x0:x0 + c * patch]
        frames.append(f)
    frames += [strip] * (fps * hold_sec)
    imageio.mimwrite(path, frames, fps=fps, quality=9)


@torch.no_grad()
def copy_check(generated_codes, train_codes, chunk=20000):
    """For each generated image: share of tokens identical to its closest training sequence.
    Under ~20% = generating something new, over 50% = copying."""
    shares = []
    for g in generated_codes:
        best = 0.0
        for i in range(0, len(train_codes), chunk):
            t = train_codes[i:i + chunk].to(g.device)
            best = max(best, (t == g).float().mean(1).max().item())
        shares.append(best)
    return shares
