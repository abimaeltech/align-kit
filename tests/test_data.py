"""Synthetic preferences, collation masks, and JSONL IO."""

from __future__ import annotations

import pytest
import torch

from align_kit.data import (
    FeedbackExample,
    PreferencePair,
    collate_feedback,
    collate_pairs,
    generate_polarity_pairs,
    iter_feedback_batches,
    iter_ordered_batches,
    iter_pair_batches,
    load_feedback_jsonl,
    load_preference_jsonl,
    pairs_to_feedback,
    write_feedback_jsonl,
    write_preference_jsonl,
)
from align_kit.logprobs import sequence_logprob_parts


def test_polarity_task_is_deterministic_and_labeled() -> None:
    first = generate_polarity_pairs(5, seed=4, prompt_len=3, completion_len=2, vocab_size=10)
    second = generate_polarity_pairs(5, seed=4, prompt_len=3, completion_len=2, vocab_size=10)
    other = generate_polarity_pairs(5, seed=5, prompt_len=3, completion_len=2, vocab_size=10)
    assert first == second
    assert first != other
    for pair in first:
        assert pair.prompt[0] == 1
        assert pair.chosen == (2, 2)
        assert pair.rejected == (3, 3)
        assert all(token >= 4 for token in pair.prompt[1:])


def test_collate_masks_prompt_padding_and_keeps_pair_alignment() -> None:
    pairs = [
        PreferencePair((1, 4), (2, 2, 2), (3,)),
        PreferencePair((1, 5, 6), (2,), (3, 3, 3, 3)),
    ]
    batch = collate_pairs(pairs)
    assert torch.equal(
        batch["chosen_input_ids"],
        torch.tensor([[1, 4, 2, 2, 2], [1, 5, 6, 2, 0]]),
    )
    assert torch.equal(
        batch["chosen_loss_mask"],
        torch.tensor([[0, 0, 1, 1, 1], [0, 0, 0, 1, 0]], dtype=torch.float32),
    )
    assert torch.equal(
        batch["chosen_attention_mask"],
        torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 1, 0]]),
    )
    assert torch.equal(batch["rejected_input_ids"][0, :3], torch.tensor([1, 4, 3]))
    assert batch["rejected_loss_mask"][1].sum().item() == 4
    # Every completion token is scored, including the first one after the prompt.
    _sum, _avg, counts = sequence_logprob_parts(
        torch.zeros(2, 5, 7),
        batch["chosen_input_ids"],
        batch["chosen_loss_mask"],
    )
    assert torch.equal(counts, torch.tensor([3.0, 1.0]))


def test_batch_iterator_is_seeded_and_covers_partial_batches() -> None:
    pairs = generate_polarity_pairs(5, seed=0, completion_len=2)
    first = list(iter_pair_batches(pairs, batch_size=4, num_steps=3, seed=9))
    second = list(iter_pair_batches(pairs, batch_size=4, num_steps=3, seed=9))
    third = list(iter_pair_batches(pairs, batch_size=4, num_steps=3, seed=10))
    assert len(first) == 3
    for left, right in zip(first, second, strict=True):
        assert torch.equal(left["chosen_input_ids"], right["chosen_input_ids"])
    assert not torch.equal(first[0]["chosen_input_ids"], third[0]["chosen_input_ids"])
    # 5 examples with batch 4 => a partial second batch inside an epoch.
    assert first[0]["chosen_input_ids"].shape[0] == 4
    assert first[1]["chosen_input_ids"].shape[0] == 1


def test_feedback_roundtrip_and_ordered_batches() -> None:
    pairs = generate_polarity_pairs(2, seed=1, completion_len=2)
    feedback = pairs_to_feedback(pairs)
    assert [row.desirable for row in feedback] == [True, False, True, False]
    assert len(list(iter_feedback_batches(feedback, batch_size=3, num_steps=2, seed=0))) == 2
    ordered = list(iter_ordered_batches(feedback, batch_size=3))
    assert ordered[0]["desirable"].tolist() == [True, False, True]
    assert ordered[1]["input_ids"].shape[0] == 1


def test_jsonl_roundtrip_and_errors(tmp_path) -> None:
    pairs = [
        PreferencePair((1, 4.0), (2, 2), (3, 3)),  # type: ignore[arg-type]
    ]
    assert pairs[0].prompt == (1, 4)
    path = tmp_path / "prefs.jsonl"
    write_preference_jsonl(path, pairs)
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert load_preference_jsonl(path) == pairs

    feedback_path = tmp_path / "feedback.jsonl"
    write_feedback_jsonl(feedback_path, [FeedbackExample((1,), (2, 2), True)])
    loaded = load_feedback_jsonl(feedback_path)
    assert loaded[0].desirable is True
    with pytest.raises(ValueError, match="unpaired"):
        load_preference_jsonl(feedback_path)

    broken = tmp_path / "broken.jsonl"
    broken.write_text('{"prompt": [1], "chosen": [2]}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="missing key"):
        load_preference_jsonl(broken)
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no examples"):
        load_preference_jsonl(empty)
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{nope}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        load_preference_jsonl(bad)
    with pytest.raises(FileNotFoundError):
        load_preference_jsonl(tmp_path / "missing.jsonl")


def test_pair_validation() -> None:
    with pytest.raises(ValueError, match="prompt"):
        PreferencePair((), (2,), (3,))
    with pytest.raises(ValueError, match="non-empty"):
        PreferencePair((1,), (), (3,))
    with pytest.raises(ValueError, match="negative"):
        PreferencePair((1,), (-1,), (3,))
    with pytest.raises(TypeError, match="desirable"):
        FeedbackExample((1,), (2,), 1)  # type: ignore[arg-type]
    batch = collate_feedback([FeedbackExample((1, 4), (2, 2), False)])
    assert batch["desirable"].dtype is torch.bool
    assert batch["desirable"].item() is False
