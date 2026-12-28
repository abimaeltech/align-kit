"""Frozen reference policy wrapper."""

from __future__ import annotations

import copy

import torch
from torch import nn


class FrozenReference(nn.Module):
    """Eval-mode, gradient-free copy of a policy.

    DPO and KTO score completions by ``log π_θ(y|x) - log π_ref(y|x)``.
    ORPO and SimPO do not read this module inside the loss; the trainer still
    uses it to report ``KL(π_θ || π_ref)`` against the initialization.
    """

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    @classmethod
    def from_policy(cls, policy: nn.Module) -> FrozenReference:
        """Deep-copy ``policy`` and freeze the copy. The original stays trainable."""
        cloned = copy.deepcopy(policy)
        return cls(cloned)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        with torch.no_grad():
            return self.model(input_ids, attention_mask=attention_mask)
