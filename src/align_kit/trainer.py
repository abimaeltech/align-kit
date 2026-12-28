"""Alignment trainer with per-step reward, accuracy, and KL telemetry."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils import clip_grad_norm_

from align_kit.logprobs import sequence_logprob_parts, token_kl_sum_count
from align_kit.losses import (
    METHODS,
    PreferenceLossOutput,
    dpo_loss,
    kto_loss,
    kto_loss_unpaired,
    orpo_loss,
    simpo_loss,
)
from align_kit.reference import FrozenReference

CORE_METRIC_KEYS: tuple[str, ...] = (
    "step",
    "method",
    "loss",
    "chosen_reward",
    "rejected_reward",
    "reward_margin",
    "preference_accuracy",
    "kl",
    "grad_norm",
)


@dataclass
class TrainConfig:
    """Optimization and loss hyperparameters for :class:`AlignmentTrainer`.

    ``beta``, ``gamma``, and ``orpo_lambda`` are all stored so one config object
    can describe any method. Each loss reads only the fields that appear in its
    objective: DPO reads ``beta``, ``label_smoothing``, and ``loss_type``; ORPO
    reads ``orpo_lambda``; SimPO reads ``beta`` and ``gamma``; KTO reads
    ``beta`` and the two class weights.
    """

    method: str = "dpo"
    lr: float = 5e-3
    weight_decay: float = 0.0
    beta: float = 0.5
    gamma: float = 0.1
    orpo_lambda: float = 0.5
    label_smoothing: float = 0.0
    loss_type: str = "sigmoid"
    desirable_weight: float = 1.0
    undesirable_weight: float = 1.0
    max_grad_norm: float = 1.0
    seed: int = 0

    def __post_init__(self) -> None:
        self.method = str(self.method).lower().strip()
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {', '.join(METHODS)}")
        if self.lr <= 0:
            raise ValueError("lr must be > 0")
        if self.weight_decay < 0:
            raise ValueError("weight_decay must be >= 0")
        if self.beta <= 0:
            raise ValueError("beta must be > 0")
        if self.orpo_lambda < 0:
            raise ValueError("orpo_lambda must be >= 0")
        if not 0.0 <= self.label_smoothing <= 1.0:
            raise ValueError("label_smoothing must be in [0, 1]")
        self.loss_type = str(self.loss_type).lower().strip()
        if self.loss_type not in {"sigmoid", "ipo"}:
            raise ValueError("loss_type must be 'sigmoid' or 'ipo'")
        if self.method == "dpo" and self.loss_type == "ipo" and self.label_smoothing != 0.0:
            raise ValueError("IPO does not use label smoothing; set label_smoothing=0")
        if self.desirable_weight < 0 or self.undesirable_weight < 0:
            raise ValueError("KTO class weights must be >= 0")
        if self.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be > 0")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a non-negative int")


def _move_batch(batch: Mapping[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    moved: dict[str, torch.Tensor] = {}
    for key, value in batch.items():
        if not torch.is_tensor(value):
            raise TypeError(f"batch['{key}'] must be a tensor")
        moved[key] = value.to(device)
    return moved


def _mean_or_none(values: torch.Tensor) -> float | None:
    if values.numel() == 0:
        return None
    return float(values.detach().mean().item())


class AlignmentTrainer:
    """One optimizer step of DPO, ORPO, SimPO, or KTO.

    The reference policy is a frozen deepcopy of ``policy`` unless one is
    supplied. Reference-free losses (ORPO, SimPO) do not read it, but every
    step still logs the exact token-level ``KL(π_θ || π_ref)`` on the completion
    positions so runs are comparable.

    Paired batches use the keys produced by :func:`align_kit.data.collate_pairs`.
    Unpaired KTO batches use the keys from :func:`align_kit.data.collate_feedback`.
    Passing unpaired rows to DPO, ORPO, or SimPO raises ``ValueError``.
    """

    def __init__(
        self,
        policy: nn.Module,
        config: TrainConfig | None = None,
        reference: nn.Module | None = None,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> None:
        self.policy = policy
        self.config = config if config is not None else TrainConfig()
        if reference is None:
            self.reference: nn.Module = FrozenReference.from_policy(policy)
        elif reference is policy:
            raise ValueError("reference must be a distinct module; omit it to freeze a deepcopy")
        elif isinstance(reference, FrozenReference):
            self.reference = reference
        else:
            self.reference = FrozenReference(reference)
        device = self.device
        self.reference.to(device)
        trainable = [parameter for parameter in policy.parameters() if parameter.requires_grad]
        if not trainable:
            raise ValueError("policy has no trainable parameters")
        self.optimizer = optimizer or torch.optim.AdamW(
            trainable,
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
            foreach=False,
            fused=False,
        )
        self.global_step = 0
        self.history: list[dict[str, float | int | str | None]] = []

    @property
    def device(self) -> torch.device:
        return next(self.policy.parameters()).device

    def train(
        self,
        batches: Iterable[Mapping[str, torch.Tensor]],
    ) -> list[dict[str, float | int | str | None]]:
        """Run ``step`` on every batch. Returns the metrics produced by this call."""
        start = len(self.history)
        for batch in batches:
            self.step(batch)
        return self.history[start:]

    def step(self, batch: Mapping[str, torch.Tensor]) -> dict[str, float | int | str | None]:
        """Forward, backward, clip, and update. Appends one metrics record."""
        self.policy.train()
        output, kl = self._forward(batch)
        self.optimizer.zero_grad(set_to_none=True)
        output.loss.backward()
        grad_norm = clip_grad_norm_(
            [parameter for parameter in self.policy.parameters() if parameter.requires_grad],
            self.config.max_grad_norm,
        )
        self.optimizer.step()
        metrics = self._scalars(output, kl)
        metrics["grad_norm"] = float(grad_norm.detach().item())
        metrics["step"] = self.global_step
        self.global_step += 1
        self.history.append(metrics)
        return metrics

    @torch.no_grad()
    def evaluate(self, batch: Mapping[str, torch.Tensor]) -> dict[str, float | int | str | None]:
        """Score ``batch`` without updating parameters or the history."""
        was_training = self.policy.training
        self.policy.eval()
        output, kl = self._forward(batch)
        if was_training:
            self.policy.train()
        metrics = self._scalars(output, kl)
        metrics["grad_norm"] = 0.0
        metrics["step"] = self.global_step
        return metrics

    def export_jsonl(self, path: str | Path) -> None:
        """Write :attr:`history` as JSONL with stable key order."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("w", encoding="utf-8") as handle:
            for row in self.history:
                handle.write(json.dumps(row, sort_keys=True) + "\n")

    def _forward(
        self,
        batch: Mapping[str, torch.Tensor],
    ) -> tuple[PreferenceLossOutput, torch.Tensor]:
        moved = _move_batch(batch, self.device)
        if "desirable" in moved:
            return self._forward_unpaired(moved)
        if "chosen_input_ids" not in moved or "rejected_input_ids" not in moved:
            raise ValueError(
                "batch must be a paired collate (chosen_*/rejected_*) or unpaired KTO feedback"
            )
        return self._forward_paired(moved)

    def _forward_paired(
        self,
        batch: dict[str, torch.Tensor],
    ) -> tuple[PreferenceLossOutput, torch.Tensor]:
        chosen = self._policy_stats(
            batch["chosen_input_ids"],
            batch["chosen_loss_mask"],
            batch["chosen_attention_mask"],
        )
        rejected = self._policy_stats(
            batch["rejected_input_ids"],
            batch["rejected_loss_mask"],
            batch["rejected_attention_mask"],
        )
        with torch.no_grad():
            chosen_ref = self._module_stats(
                self.reference,
                batch["chosen_input_ids"],
                batch["chosen_loss_mask"],
                batch["chosen_attention_mask"],
            )
            rejected_ref = self._module_stats(
                self.reference,
                batch["rejected_input_ids"],
                batch["rejected_loss_mask"],
                batch["rejected_attention_mask"],
            )
        kl = self._combined_kl(
            (
                chosen["logits"],
                chosen_ref["logits"],
                batch["chosen_loss_mask"],
            ),
            (
                rejected["logits"],
                rejected_ref["logits"],
                batch["rejected_loss_mask"],
            ),
        )
        output = self._paired_loss(chosen, rejected, chosen_ref, rejected_ref)
        return output, kl

    def _forward_unpaired(
        self,
        batch: dict[str, torch.Tensor],
    ) -> tuple[PreferenceLossOutput, torch.Tensor]:
        if self.config.method != "kto":
            raise ValueError(
                f"{self.config.method} requires paired chosen/rejected completions; "
                "unpaired batches are only valid for KTO"
            )
        policy = self._policy_stats(
            batch["input_ids"],
            batch["loss_mask"],
            batch["attention_mask"],
        )
        with torch.no_grad():
            reference = self._module_stats(
                self.reference,
                batch["input_ids"],
                batch["loss_mask"],
                batch["attention_mask"],
            )
        kl = self._combined_kl((policy["logits"], reference["logits"], batch["loss_mask"]))
        output = kto_loss_unpaired(
            policy["sum"],
            reference["sum"],
            batch["desirable"],
            beta=self.config.beta,
            desirable_weight=self.config.desirable_weight,
            undesirable_weight=self.config.undesirable_weight,
        )
        return output, kl

    def _paired_loss(
        self,
        chosen: Mapping[str, torch.Tensor],
        rejected: Mapping[str, torch.Tensor],
        chosen_ref: Mapping[str, torch.Tensor],
        rejected_ref: Mapping[str, torch.Tensor],
    ) -> PreferenceLossOutput:
        method = self.config.method
        if method == "dpo":
            return dpo_loss(
                chosen["sum"],
                rejected["sum"],
                chosen_ref["sum"],
                rejected_ref["sum"],
                beta=self.config.beta,
                label_smoothing=self.config.label_smoothing,
                loss_type=self.config.loss_type,
            )
        if method == "orpo":
            return orpo_loss(
                chosen["avg"],
                rejected["avg"],
                lambda_=self.config.orpo_lambda,
            )
        if method == "simpo":
            return simpo_loss(
                chosen["avg"],
                rejected["avg"],
                beta=self.config.beta,
                gamma=self.config.gamma,
            )
        if method == "kto":
            return kto_loss(
                chosen["sum"],
                rejected["sum"],
                chosen_ref["sum"],
                rejected_ref["sum"],
                beta=self.config.beta,
                desirable_weight=self.config.desirable_weight,
                undesirable_weight=self.config.undesirable_weight,
            )
        raise ValueError(f"unknown method {method}")

    def _policy_stats(
        self,
        input_ids: torch.Tensor,
        loss_mask: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        return self._module_stats(self.policy, input_ids, loss_mask, attention_mask)

    def _module_stats(
        self,
        module: nn.Module,
        input_ids: torch.Tensor,
        loss_mask: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        logits = module(input_ids, attention_mask=attention_mask)
        sum_logprob, avg_logprob, count = sequence_logprob_parts(logits, input_ids, loss_mask)
        return {"logits": logits, "sum": sum_logprob, "avg": avg_logprob, "count": count}

    def _combined_kl(
        self,
        *groups: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        total: torch.Tensor | None = None
        count: torch.Tensor | None = None
        for policy_logits, ref_logits, loss_mask in groups:
            part, number = token_kl_sum_count(policy_logits, ref_logits, loss_mask)
            total = part if total is None else total + part
            count = number if count is None else count + number
        if total is None or count is None:
            raise ValueError("KL requires at least one sequence group")
        return (total / count.clamp(min=1.0)).detach()

    def _scalars(
        self,
        output: PreferenceLossOutput,
        kl: torch.Tensor,
    ) -> dict[str, float | int | str | None]:
        metrics: dict[str, float | int | str | None] = {
            "method": self.config.method,
            "loss": float(output.loss.detach().item()),
            "chosen_reward": _mean_or_none(output.chosen_rewards),
            "rejected_reward": _mean_or_none(output.rejected_rewards),
            "reward_margin": float(output.reward_margin.detach().item()),
            "preference_accuracy": float(output.preference_accuracy.detach().item()),
            "kl": float(kl.detach().item()),
        }
        for key, value in output.extras.items():
            if isinstance(value, torch.Tensor) and value.ndim == 0:
                metrics[key] = float(value.detach().item())
        return metrics
