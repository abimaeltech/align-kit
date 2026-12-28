"""Exact masking, shift alignment, and token-level KL."""

from __future__ import annotations

import math

import pytest
import torch

from align_kit.logprobs import (
    sequence_logprob_parts,
    sequence_logprobs,
    token_kl,
    token_kl_sum_count,
)


def _log_softmax_at(logits: list[float], index: int) -> float:
    peak = max(logits)
    shifted = [math.exp(value - peak) for value in logits]
    normalizer = sum(shifted)
    return (logits[index] - peak) - math.log(normalizer)


def test_sum_and_average_match_a_hand_computed_shift() -> None:
    # Logits at index t predict the token at index t + 1.
    # loss_mask marks target tokens. Position 0 is never scored.
    logits = torch.tensor(
        [[[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]],
        dtype=torch.float32,
    )
    input_ids = torch.tensor([[1, 0, 0]])
    loss_mask = torch.tensor([[0.0, 1.0, 1.0]])
    first = _log_softmax_at([0.0, 0.0], 0)
    second = _log_softmax_at([2.0, 0.0], 0)
    expected = first + second

    summed, averaged, counts = sequence_logprob_parts(logits, input_ids, loss_mask)
    assert torch.allclose(summed, torch.tensor([expected]), atol=1e-6)
    assert torch.allclose(averaged, torch.tensor([expected / 2]), atol=1e-6)
    assert torch.equal(counts, torch.tensor([2.0]))
    assert torch.allclose(
        sequence_logprobs(logits, input_ids, loss_mask, length_normalize=True),
        averaged,
    )


def test_only_the_completion_token_is_scored() -> None:
    logits = torch.tensor(
        [[[5.0, -5.0], [0.5, -1.5], [-3.0, 4.0]]],
        dtype=torch.float32,
    )
    input_ids = torch.tensor([[1, 0, 1]])
    # Score only the last token (class 1), which is predicted by logits[1].
    loss_mask = torch.tensor([[0.0, 0.0, 1.0]])
    expected = _log_softmax_at([0.5, -1.5], 1)
    got = sequence_logprobs(logits, input_ids, loss_mask)
    assert torch.allclose(got, torch.tensor([expected]), atol=1e-6)

    # A wrong shift that scored logits[2] or logits[0] would not match.
    wrong_last = _log_softmax_at([-3.0, 4.0], 1)
    wrong_first = _log_softmax_at([5.0, -5.0], 0)
    assert not math.isclose(expected, wrong_last, abs_tol=1e-4)
    assert not math.isclose(expected, wrong_first, abs_tol=1e-4)


def test_position_zero_and_all_zero_masks_contribute_nothing() -> None:
    logits = torch.tensor([[[4.0, 0.0, -1.0], [0.0, 3.0, 0.0], [-2.0, 0.0, 2.0]]])
    input_ids = torch.tensor([[0, 1, 2]])
    only_first = torch.tensor([[1.0, 0.0, 0.0]])
    summed, averaged, counts = sequence_logprob_parts(logits, input_ids, only_first)
    assert torch.equal(summed, torch.zeros(1))
    assert torch.equal(averaged, torch.zeros(1))
    assert torch.equal(counts, torch.zeros(1))

    zeros = torch.zeros(1, 3)
    assert torch.equal(sequence_logprobs(logits, input_ids, zeros), torch.zeros(1))


def test_length_normalization_removes_a_shared_per_token_length_bias() -> None:
    # Uniform vocab-2 logits => every token log-prob is -log(2).
    short = torch.zeros(1, 3, 2)
    long = torch.zeros(1, 5, 2)
    short_ids = torch.zeros(1, 3, dtype=torch.long)
    long_ids = torch.zeros(1, 5, dtype=torch.long)
    short_mask = torch.tensor([[0.0, 1.0, 1.0]])
    long_mask = torch.tensor([[0.0, 1.0, 1.0, 1.0, 1.0]])
    short_sum = sequence_logprobs(short, short_ids, short_mask)
    long_sum = sequence_logprobs(long, long_ids, long_mask)
    short_avg = sequence_logprobs(short, short_ids, short_mask, length_normalize=True)
    long_avg = sequence_logprobs(long, long_ids, long_mask, length_normalize=True)
    assert torch.allclose(short_sum, torch.tensor([-2 * math.log(2)]))
    assert torch.allclose(long_sum, torch.tensor([-4 * math.log(2)]))
    assert torch.allclose(short_avg, long_avg)
    assert torch.allclose(short_avg, torch.tensor([-math.log(2)]))


def test_bool_mask_matches_float_mask_and_batches_are_independent() -> None:
    logits = torch.tensor(
        [
            [[0.0, 1.0], [2.0, -1.0], [0.2, 0.3]],
            [[4.0, -4.0], [-1.0, 2.0], [0.0, 0.0]],
        ]
    )
    input_ids = torch.tensor([[0, 1, 0], [1, 0, 1]])
    float_mask = torch.tensor([[0.0, 1.0, 1.0], [0.0, 0.0, 1.0]])
    bool_mask = float_mask.bool()
    assert torch.allclose(
        sequence_logprobs(logits, input_ids, float_mask),
        sequence_logprobs(logits, input_ids, bool_mask),
    )
    flipped = logits.clone()
    # Softmax is invariant to a constant shift, so change one logit only.
    flipped[1, 1, 0] += 3
    original = sequence_logprobs(logits, input_ids, float_mask)
    changed = sequence_logprobs(flipped, input_ids, float_mask)
    assert torch.allclose(original[0], changed[0])
    assert not torch.allclose(original[1], changed[1])


def test_token_kl_is_exact_and_respects_the_same_shift() -> None:
    # Target index 1 is predicted by position 0. Position 1 predicts a masked token.
    policy = torch.zeros(1, 3, 2)
    reference = torch.zeros(1, 3, 2)
    policy[0, 0] = torch.tensor([math.log(0.75), math.log(0.25)])
    reference[0, 0] = torch.tensor([math.log(0.5), math.log(0.5)])
    # This position must not affect the KL: its target (index 2) is masked off.
    policy[0, 1] = torch.tensor([10.0, -10.0])
    reference[0, 1] = torch.tensor([-10.0, 10.0])
    loss_mask = torch.tensor([[0.0, 1.0, 0.0]])
    expected = 0.75 * math.log(0.75 / 0.5) + 0.25 * math.log(0.25 / 0.5)
    got = token_kl(policy, reference, loss_mask)
    assert torch.allclose(got, torch.tensor(expected), atol=1e-6)

    total, count = token_kl_sum_count(policy, reference, loss_mask)
    assert torch.allclose(count, torch.tensor(1.0))
    assert torch.allclose(total, torch.tensor(expected), atol=1e-6)


def test_token_kl_is_zero_for_identical_distributions_and_nonnegative() -> None:
    generator = torch.Generator().manual_seed(4)
    logits = torch.randn(3, 5, 6, generator=generator)
    mask = torch.zeros(3, 5)
    mask[:, 2:] = 1
    same = token_kl(logits, logits.clone(), mask)
    assert float(same) == 0.0
    other = torch.randn(3, 5, 6, generator=generator)
    diverged = token_kl(logits, other, mask)
    assert float(diverged) > 0.0
    empty = token_kl(logits, other, torch.zeros_like(mask))
    assert float(empty) == 0.0


def test_logprob_input_validation() -> None:
    logits = torch.zeros(1, 2, 3)
    ids = torch.zeros(1, 2, dtype=torch.long)
    mask = torch.ones(1, 2)
    with pytest.raises(ValueError, match="at least 2"):
        sequence_logprobs(
            torch.zeros(1, 1, 3), torch.zeros(1, 1, dtype=torch.long), torch.ones(1, 1)
        )
    with pytest.raises(ValueError, match="outside"):
        sequence_logprobs(logits, torch.tensor([[0, 5]]), mask)
    with pytest.raises(ValueError, match="shape"):
        sequence_logprobs(logits, ids, torch.ones(1, 3))
    with pytest.raises(ValueError, match="LongTensor|torch.long"):
        sequence_logprobs(logits, ids.float(), mask)
    with pytest.raises(ValueError, match="ref logits"):
        token_kl(logits, torch.zeros(1, 2, 4), mask)
