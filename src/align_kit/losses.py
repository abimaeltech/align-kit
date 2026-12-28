"""DPO, ORPO, SimPO, and KTO losses.

Each function is the batch-mean of the paper objective. Rewards are returned
per example so the trainer can log margin and preference accuracy. Preference
accuracy is the fraction of pairs with a strictly higher chosen reward; ties
count as incorrect.

Log-probability units differ by method, matching the derivations:

* DPO and KTO take **sums** of token log-probabilities (sequence log π(y|x)).
* ORPO and SimPO take **length-normalized averages**.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

METHODS: tuple[str, ...] = ("dpo", "orpo", "simpo", "kto")
REFERENCE_FREE_METHODS: frozenset[str] = frozenset({"orpo", "simpo"})
REFERENCE_BASED_METHODS: frozenset[str] = frozenset({"dpo", "kto"})


@dataclass
class PreferenceLossOutput:
    """Differentiable loss plus the rewards used for telemetry.

    ``chosen_rewards`` / ``rejected_rewards`` are per-example. For unpaired KTO
    they are the desirable and undesirable subsets and may differ in length.
    ``reward_margin`` and ``preference_accuracy`` are 0-dim tensors.
    """

    loss: torch.Tensor
    chosen_rewards: torch.Tensor
    rejected_rewards: torch.Tensor
    reward_margin: torch.Tensor
    preference_accuracy: torch.Tensor
    extras: dict[str, torch.Tensor] = field(default_factory=dict)


def _check_beta(beta: float) -> float:
    if isinstance(beta, bool) or not isinstance(beta, (int, float)):
        raise TypeError("beta must be a real number")
    value = float(beta)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("beta must be a finite number > 0")
    return value


def _check_unit_interval(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise ValueError(f"{name} must be in [0, 1]")
    return number


def _check_nonnegative(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(f"{name} must be a finite number >= 0")
    return number


def _check_finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _as_1d(names: tuple[str, ...], tensors: tuple[torch.Tensor, ...]) -> None:
    if not tensors:
        raise ValueError("expected at least one tensor")
    for name, tensor in zip(names, tensors, strict=True):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if tensor.ndim != 1:
            raise ValueError(f"{name} must have shape [batch], got {tuple(tensor.shape)}")
    first = tensors[0]
    if first.numel() == 0:
        raise ValueError("batch size must be > 0")
    for name, tensor in zip(names, tensors, strict=True):
        if tensor.shape != first.shape:
            raise ValueError(
                f"{name} shape {tuple(tensor.shape)} != {names[0]} shape {tuple(first.shape)}"
            )
        if tensor.device != first.device:
            raise ValueError(f"{name} is on {tensor.device}, expected {first.device}")


def _paired_margin(
    chosen_rewards: torch.Tensor,
    rejected_rewards: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    margin = (chosen_rewards - rejected_rewards).mean()
    accuracy = (chosen_rewards > rejected_rewards).to(dtype=chosen_rewards.dtype).mean()
    return margin, accuracy


def log_odds(avg_logp: torch.Tensor) -> torch.Tensor:
    """``log(p / (1 - p))`` for ``p = exp(avg_logp)``.

    ``avg_logp`` must be a token-average log-probability, so ``p`` lies in
    ``(0, 1)``. Values at or above 0 are clamped to ``-1e-6`` so
    ``log(1 - p)`` stays finite when a completion is nearly deterministic.
    """
    log_p = avg_logp.clamp(max=-1e-6)
    # log(1 - exp(log_p)) = log(-expm1(log_p)) for log_p < 0.
    log_one_minus_p = torch.log(-torch.expm1(log_p))
    return log_p - log_one_minus_p


def dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    *,
    beta: float = 0.1,
    label_smoothing: float = 0.0,
    loss_type: str = "sigmoid",
) -> PreferenceLossOutput:
    """Direct Preference Optimization (Rafailov et al., 2023).

    Let ``Δ = log π_θ(y_w)/π_ref(y_w) - log π_θ(y_l)/π_ref(y_l)`` where every
    ``log π`` is a **sum** of token log-probabilities.

    Sigmoid objective (optional label smoothing ``α``)::

        L = -(1 - α) log σ(β Δ) - α log σ(-β Δ)

    IPO objective (Azar et al., 2023), the squared form used by TRL::

        L = (Δ - 1 / (2β))²

    Implicit rewards are ``β log(π_θ / π_ref)`` for both variants. Label
    smoothing applies only to the sigmoid objective.
    """
    beta = _check_beta(beta)
    alpha = _check_unit_interval(label_smoothing, "label_smoothing")
    kind = loss_type.lower().strip()
    if kind not in {"sigmoid", "ipo"}:
        raise ValueError("loss_type must be 'sigmoid' or 'ipo'")
    if kind == "ipo" and alpha != 0.0:
        raise ValueError("label_smoothing applies only to loss_type='sigmoid'")
    names = (
        "policy_chosen_logps",
        "policy_rejected_logps",
        "ref_chosen_logps",
        "ref_rejected_logps",
    )
    tensors = (
        policy_chosen_logps,
        policy_rejected_logps,
        ref_chosen_logps,
        ref_rejected_logps,
    )
    _as_1d(names, tensors)

    chosen_logratios = policy_chosen_logps - ref_chosen_logps
    rejected_logratios = policy_rejected_logps - ref_rejected_logps
    delta = chosen_logratios - rejected_logratios
    chosen_rewards = beta * chosen_logratios
    rejected_rewards = beta * rejected_logratios

    if kind == "sigmoid":
        logits = beta * delta
        per = -(1.0 - alpha) * F.logsigmoid(logits) - alpha * F.logsigmoid(-logits)
    else:
        per = (delta - 1.0 / (2.0 * beta)) ** 2

    margin, accuracy = _paired_margin(chosen_rewards, rejected_rewards)
    extras: dict[str, torch.Tensor] = {"delta": delta.mean().detach()}
    if kind == "ipo":
        extras["ipo_gap"] = (delta - 1.0 / (2.0 * beta)).mean().detach()
    return PreferenceLossOutput(
        loss=per.mean(),
        chosen_rewards=chosen_rewards,
        rejected_rewards=rejected_rewards,
        reward_margin=margin,
        preference_accuracy=accuracy,
        extras=extras,
    )


def orpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    *,
    lambda_: float = 0.1,
) -> PreferenceLossOutput:
    """Odds Ratio Preference Optimization (Hong et al., 2024). Reference-free.

    Arguments are **length-normalized** average token log-probabilities, so
    ``p(y) = exp(avg log π)`` stays in ``(0, 1)`` and the odds are defined.

    ``odds(y) = p(y) / (1 - p(y))`` and ``log OR = log odds(y_w) - log odds(y_l)``.

    ``L = NLL(y_w) + λ (−log σ(log OR))``

    where ``NLL`` is the mean token negative log-likelihood of the chosen
    completion, ``−avg log π(y_w)``. ``λ = 0`` is pure SFT on the chosen
    completion. Rewards reported here are the log-odds themselves; because
    odds is strictly increasing on ``(0, 1)``, the preferred completion is the
    one with the higher average log-probability.
    """
    lam = _check_nonnegative(lambda_, "lambda_")
    _as_1d(
        ("policy_chosen_logps", "policy_rejected_logps"),
        (policy_chosen_logps, policy_rejected_logps),
    )
    nll = -policy_chosen_logps
    chosen_odds = log_odds(policy_chosen_logps)
    rejected_odds = log_odds(policy_rejected_logps)
    log_or = chosen_odds - rejected_odds
    penalty = -F.logsigmoid(log_or)
    per = nll + lam * penalty
    margin, accuracy = _paired_margin(chosen_odds, rejected_odds)
    return PreferenceLossOutput(
        loss=per.mean(),
        chosen_rewards=chosen_odds,
        rejected_rewards=rejected_odds,
        reward_margin=margin,
        preference_accuracy=accuracy,
        extras={
            "nll": nll.mean().detach(),
            "odds_penalty": penalty.mean().detach(),
        },
    )


def simpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    *,
    beta: float = 2.0,
    gamma: float = 0.5,
) -> PreferenceLossOutput:
    """Simple Preference Optimization (Meng et al., 2024). Reference-free.

    Arguments are **length-normalized** average token log-probabilities.
    The reward is ``r(y) = β · avg log π(y)`` and the objective is::

        L = −log σ(r(y_w) − r(y_l) − γ)

    ``γ`` is the target margin in reward space (the paper's γ, not γ/β).
    ``reward_margin`` is ``r(y_w) - r(y_l)`` **before** subtracting γ.
    Preference accuracy is ``r(y_w) > r(y_l)``.
    """
    beta = _check_beta(beta)
    gamma = _check_finite(gamma, "gamma")
    _as_1d(
        ("policy_chosen_logps", "policy_rejected_logps"),
        (policy_chosen_logps, policy_rejected_logps),
    )
    chosen_rewards = beta * policy_chosen_logps
    rejected_rewards = beta * policy_rejected_logps
    logits = chosen_rewards - rejected_rewards - gamma
    per = -F.logsigmoid(logits)
    margin, accuracy = _paired_margin(chosen_rewards, rejected_rewards)
    return PreferenceLossOutput(
        loss=per.mean(),
        chosen_rewards=chosen_rewards,
        rejected_rewards=rejected_rewards,
        reward_margin=margin,
        preference_accuracy=accuracy,
        extras={"target_gap": (margin.detach() - gamma)},
    )


def _kto_parts(
    logratios: torch.Tensor,
    desirable: torch.Tensor,
    *,
    beta: float,
    desirable_weight: float,
    undesirable_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-example KTO loss, the detached KL baseline, and β-scaled rewards.

    ``z0 = max(0, mean logratio)`` is detached, matching the prospect-theory
    reference point in Ethayarajh et al. (2024): the baseline is a stop-gradient
    estimate of ``KL(π_θ || π_ref)`` on the batch, clamped because KL is
    nonnegative. Desirable examples use ``1 - σ(β (r - z0))``; undesirable
    examples use ``1 - σ(β (z0 - r))``, with ``r = log π_θ - log π_ref``.
    """
    z0 = logratios.detach().mean().clamp(min=0.0)
    desirable_term = desirable_weight * (1.0 - torch.sigmoid(beta * (logratios - z0)))
    undesirable_term = undesirable_weight * (1.0 - torch.sigmoid(beta * (z0 - logratios)))
    per = torch.where(desirable, desirable_term, undesirable_term)
    rewards = beta * logratios
    return per, z0, rewards


def kto_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    *,
    beta: float = 0.1,
    desirable_weight: float = 1.0,
    undesirable_weight: float = 1.0,
) -> PreferenceLossOutput:
    """Paired Kahneman-Tversky Optimization.

    Index ``i`` is one preference context: the chosen completion is desirable
    feedback and the rejected completion is undesirable feedback. Log-probs are
    **sums**. The KL baseline is the detached mean of all 2B log-ratios in the
    batch, clamped at 0. Rewards are ``β`` times the log-ratio, and preference
    accuracy is index-aligned: ``reward(chosen_i) > reward(rejected_i)``.
    """
    beta = _check_beta(beta)
    desirable_weight = _check_nonnegative(desirable_weight, "desirable_weight")
    undesirable_weight = _check_nonnegative(undesirable_weight, "undesirable_weight")
    names = (
        "policy_chosen_logps",
        "policy_rejected_logps",
        "ref_chosen_logps",
        "ref_rejected_logps",
    )
    tensors = (
        policy_chosen_logps,
        policy_rejected_logps,
        ref_chosen_logps,
        ref_rejected_logps,
    )
    _as_1d(names, tensors)

    chosen_lr = policy_chosen_logps - ref_chosen_logps
    rejected_lr = policy_rejected_logps - ref_rejected_logps
    all_lr = torch.cat([chosen_lr, rejected_lr], dim=0)
    desirable = torch.cat(
        [
            torch.ones(chosen_lr.shape[0], dtype=torch.bool, device=chosen_lr.device),
            torch.zeros(rejected_lr.shape[0], dtype=torch.bool, device=rejected_lr.device),
        ],
        dim=0,
    )
    per, z0, rewards = _kto_parts(
        all_lr,
        desirable,
        beta=beta,
        desirable_weight=desirable_weight,
        undesirable_weight=undesirable_weight,
    )
    chosen_rewards = rewards[: chosen_lr.shape[0]]
    rejected_rewards = rewards[chosen_lr.shape[0] :]
    margin, accuracy = _paired_margin(chosen_rewards, rejected_rewards)
    return PreferenceLossOutput(
        loss=per.mean(),
        chosen_rewards=chosen_rewards,
        rejected_rewards=rejected_rewards,
        reward_margin=margin,
        preference_accuracy=accuracy,
        extras={"kl_baseline": z0.detach()},
    )


def kto_loss_unpaired(
    policy_logps: torch.Tensor,
    ref_logps: torch.Tensor,
    desirable: torch.Tensor,
    *,
    beta: float = 0.1,
    desirable_weight: float = 1.0,
    undesirable_weight: float = 1.0,
) -> PreferenceLossOutput:
    """Unpaired Kahneman-Tversky Optimization.

    Each row is one ``(x, y, label)`` with ``desirable=True`` for binary
    feedback the policy should imitate and ``False`` for feedback it should
    avoid. Log-probs are **sums**. When both classes are present, the reward
    margin is ``mean(reward | desirable) - mean(reward | undesirable)`` and
    preference accuracy is the fraction of desirable rewards that exceed the
    mean undesirable reward. With only one class the margin and accuracy are 0
    and ``extras['margin_defined']`` is 0; the loss is still the one-sided
    value-function term.
    """
    beta = _check_beta(beta)
    desirable_weight = _check_nonnegative(desirable_weight, "desirable_weight")
    undesirable_weight = _check_nonnegative(undesirable_weight, "undesirable_weight")
    _as_1d(("policy_logps", "ref_logps"), (policy_logps, ref_logps))
    if not isinstance(desirable, torch.Tensor):
        raise TypeError("desirable must be a torch.Tensor")
    if desirable.shape != policy_logps.shape:
        raise ValueError(
            f"desirable shape {tuple(desirable.shape)} != logps shape {tuple(policy_logps.shape)}"
        )
    labels = desirable.to(dtype=torch.bool)
    logratios = policy_logps - ref_logps
    per, z0, rewards = _kto_parts(
        logratios,
        labels,
        beta=beta,
        desirable_weight=desirable_weight,
        undesirable_weight=undesirable_weight,
    )
    chosen_rewards = rewards[labels]
    rejected_rewards = rewards[~labels]
    both = chosen_rewards.numel() > 0 and rejected_rewards.numel() > 0
    if both:
        margin = chosen_rewards.mean() - rejected_rewards.mean()
        accuracy = (chosen_rewards > rejected_rewards.mean()).to(dtype=rewards.dtype).mean()
    else:
        margin = rewards.new_zeros(())
        accuracy = rewards.new_zeros(())
    return PreferenceLossOutput(
        loss=per.mean(),
        chosen_rewards=chosen_rewards,
        rejected_rewards=rejected_rewards,
        reward_margin=margin,
        preference_accuracy=accuracy,
        extras={
            "kl_baseline": z0.detach(),
            "margin_defined": rewards.new_tensor(1.0 if both else 0.0),
        },
    )
