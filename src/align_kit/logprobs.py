"""Sequence log-probabilities and exact token-level KL."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _validate_lm_inputs(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    loss_mask: torch.Tensor,
) -> None:
    if logits.ndim != 3:
        raise ValueError(f"logits must have shape [batch, seq, vocab], got {tuple(logits.shape)}")
    if input_ids.ndim != 2 or loss_mask.ndim != 2:
        raise ValueError("input_ids and loss_mask must have shape [batch, seq]")
    if input_ids.shape != loss_mask.shape:
        raise ValueError(
            f"input_ids shape {tuple(input_ids.shape)} != loss_mask shape {tuple(loss_mask.shape)}"
        )
    if logits.shape[:2] != input_ids.shape:
        raise ValueError(
            f"logits batch/seq {tuple(logits.shape[:2])} != input_ids {tuple(input_ids.shape)}"
        )
    if input_ids.dtype != torch.long:
        raise ValueError("input_ids must be torch.long")
    if input_ids.shape[1] < 2:
        raise ValueError("sequence length must be at least 2 to score a conditional token")
    if input_ids.numel() and (int(input_ids.max()) >= logits.size(-1) or int(input_ids.min()) < 0):
        raise ValueError("input_ids contain token ids outside the logit vocabulary")


def _shifted(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    loss_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Align predictor logits with the tokens they predict.

    Logits at index ``t`` predict ``input_ids[t + 1]``. ``loss_mask[t] == 1``
    means "include the log-probability of the token at index ``t``". Position 0
    is never scored. Returned mask multiplies the token log-probs of
    ``input_ids[:, 1:]``.
    """
    _validate_lm_inputs(logits, input_ids, loss_mask)
    shift_logits = logits[:, :-1, :]
    shift_labels = input_ids[:, 1:]
    shift_mask = loss_mask[:, 1:].to(dtype=shift_logits.dtype)
    return shift_logits, shift_labels, shift_mask


def sequence_logprob_parts(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    loss_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(sum_logprob, avg_logprob, token_count)`` for each sequence.

    ``sum_logprob`` is ``Σ_t m_t log π(x_t | x_<t)`` over completion tokens.
    ``avg_logprob`` divides by the number of masked target tokens. An all-zero
    mask yields sum 0, average 0, and count 0 (there is no token to score,
    rather than a length-1 dummy).
    """
    shift_logits, shift_labels, shift_mask = _shifted(logits, input_ids, loss_mask)
    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_logprobs = log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)
    token_logprobs = torch.where(shift_mask > 0, token_logprobs, torch.zeros_like(token_logprobs))
    token_count = shift_mask.sum(dim=-1)
    sum_logprob = (token_logprobs * shift_mask).sum(dim=-1)
    safe_count = token_count.clamp(min=1.0)
    avg_logprob = torch.where(
        token_count > 0, sum_logprob / safe_count, torch.zeros_like(sum_logprob)
    )
    return sum_logprob, avg_logprob, token_count


def sequence_logprobs(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    loss_mask: torch.Tensor,
    *,
    length_normalize: bool = False,
) -> torch.Tensor:
    """Per-sequence log-probability of the tokens selected by ``loss_mask``.

    DPO and KTO use the sum (``length_normalize=False``), which is the sequence
    log-probability in the original derivations. ORPO and SimPO use the
    length-normalized average (``length_normalize=True``).

    Parameters
    ----------
    logits:
        ``[batch, seq, vocab]`` next-token logits. Index ``t`` predicts token ``t + 1``.
    input_ids:
        ``[batch, seq]`` token ids, prompt prefix followed by the completion.
    loss_mask:
        ``[batch, seq]`` with 1 on completion tokens and 0 on prompt and padding.
        The entry at position 0 is ignored because that token has no predictor.
    length_normalize:
        Divide the masked sum by the number of scored tokens.
    """
    sum_logprob, avg_logprob, _count = sequence_logprob_parts(logits, input_ids, loss_mask)
    if length_normalize:
        return avg_logprob
    return sum_logprob


def token_kl_sum_count(
    policy_logits: torch.Tensor,
    ref_logits: torch.Tensor,
    loss_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sum of token-level ``KL(π_θ || π_ref)`` and the number of scored positions.

    The KL at a position is the exact forward KL between the two full-vocabulary
    categorical distributions that predict that token, not a single-sample
    log-ratio. Positions whose target mask entry is 0 are excluded. The sum is
    a scalar; the count is a scalar.
    """
    if policy_logits.shape != ref_logits.shape:
        raise ValueError(
            f"policy logits {tuple(policy_logits.shape)} != ref logits {tuple(ref_logits.shape)}"
        )
    shift_policy, _labels, shift_mask = _shifted(
        policy_logits, _dummy_ids(policy_logits, loss_mask), loss_mask
    )
    shift_ref = ref_logits[:, :-1, :]
    log_p = F.log_softmax(shift_policy, dim=-1)
    log_q = F.log_softmax(shift_ref, dim=-1)
    probs = log_p.exp()
    kl_pos = (probs * (log_p - log_q)).sum(dim=-1)
    kl_pos = torch.where(shift_mask > 0, kl_pos, torch.zeros_like(kl_pos))
    total = (kl_pos * shift_mask).sum()
    count = shift_mask.sum()
    return total, count


def _dummy_ids(logits: torch.Tensor, loss_mask: torch.Tensor) -> torch.Tensor:
    """Token ids only used to satisfy shape checks inside :func:`_shifted`.

    KL does not gather a label, but the shift helper validates ``input_ids``.
    Zeros are in-range for any vocabulary of size >= 1.
    """
    if loss_mask.shape != logits.shape[:2]:
        raise ValueError("loss_mask shape must match logits batch and sequence dimensions")
    return torch.zeros(loss_mask.shape, dtype=torch.long, device=logits.device)


def token_kl(
    policy_logits: torch.Tensor,
    ref_logits: torch.Tensor,
    loss_mask: torch.Tensor,
) -> torch.Tensor:
    """Mean token-level ``KL(π_θ(·|x_<t) || π_ref(·|x_<t))`` over masked targets.

    Returns a 0-dim tensor. Identical distributions yield 0. The value is
    nonnegative up to floating-point roundoff. An all-zero mask yields 0.
    """
    total, count = token_kl_sum_count(policy_logits, ref_logits, loss_mask)
    return total / count.clamp(min=1.0)
