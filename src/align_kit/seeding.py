"""Deterministic seeding for CPU runs."""

from __future__ import annotations

import random

import torch


def seed_everything(seed: int) -> None:
    """Seed the Python and PyTorch RNGs.

    Model construction in :func:`align_kit.models.build_policy` also draws from
    a local ``torch.Generator`` keyed by the same seed, so policy weights do
    not depend on how many global RNG calls happened before init. Call this
    anyway at the start of a run so any other ``torch`` randomness stays aligned.
    """
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative int")
    random.seed(seed)
    torch.manual_seed(seed)
