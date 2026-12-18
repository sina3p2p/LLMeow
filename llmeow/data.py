"""Load the token dataset built by prepare_data.py and split it into train / val."""

import os
from dataclasses import dataclass

import torch


@dataclass
class TokenData:
    train_codes: torch.Tensor   # (N, 256) int64, on CPU
    train_labels: torch.Tensor  # (N,)
    val_codes: torch.Tensor     # on device
    val_labels: torch.Tensor
    train_groups: torch.Tensor  # source-image id of every sequence (captions are per source image)
    val_groups: torch.Tensor
    label_names: list
    prompts: list
    uncond_prompt: str
    codebook: int
    grid: int


def load_data(path, val_images=300, device="cuda", seed=0):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Run prepare_data.py first.")
    d = torch.load(path)
    codes, labels, groups = d["codes"].long(), d["labels"].long(), d["groups"]

    # Validation = every view of a few held-out source images, so a mirrored or
    # cropped copy of a val image never shows up in training.
    uniq = groups.unique()
    g = torch.Generator().manual_seed(seed)
    val_groups = uniq[torch.randperm(len(uniq), generator=g)[:val_images]]
    is_val = torch.isin(groups, val_groups)

    return TokenData(
        train_codes=codes[~is_val], train_labels=labels[~is_val],
        val_codes=codes[is_val].to(device), val_labels=labels[is_val].to(device),
        train_groups=groups[~is_val], val_groups=groups[is_val],
        label_names=d["label_names"], prompts=d["prompts"],
        uncond_prompt=d.get("uncond_prompt", "a photo"),
        codebook=d["codebook"], grid=d["grid"],
    )
