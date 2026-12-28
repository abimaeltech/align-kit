"""Causal Transformer: shapes, causality, seeding, frozen reference."""

from __future__ import annotations

import pytest
import torch

from align_kit.models import PolicyConfig, build_policy
from align_kit.reference import FrozenReference


def test_forward_shape_and_train_eval_match_when_dropout_is_zero() -> None:
    policy = build_policy(seed=3, vocab_size=16, d_model=32, n_layers=2, n_heads=4, max_seq_len=16)
    ids = torch.randint(0, 16, (2, 7))
    policy.train()
    training = policy(ids)
    policy.eval()
    evaluation = policy(ids)
    assert training.shape == (2, 7, 16)
    assert torch.equal(training, evaluation)


def test_future_tokens_do_not_change_earlier_logits() -> None:
    policy = build_policy(seed=1, vocab_size=20, d_model=32, n_layers=2, n_heads=4)
    policy.eval()
    base = torch.tensor([[1, 4, 5, 2, 2, 2, 3]])
    changed = base.clone()
    changed[0, -1] = 9
    first = policy(base)
    second = policy(changed)
    assert torch.equal(first[:, :-1], second[:, :-1])
    assert not torch.equal(first[:, -1], second[:, -1])


def test_right_padding_does_not_change_real_token_logits() -> None:
    policy = build_policy(seed=2, vocab_size=12, d_model=32, n_layers=1, n_heads=4)
    policy.eval()
    ids = torch.tensor([[1, 4, 2, 2, 2]])
    padded = torch.tensor([[1, 4, 2, 2, 2, 0, 0]])
    attention = torch.tensor([[1, 1, 1, 1, 1, 0, 0]])
    plain = policy(ids)
    masked = policy(padded, attention_mask=attention)
    assert torch.allclose(plain, masked[:, : ids.shape[1]], atol=1e-6)


def test_same_seed_rebuilds_the_same_weights() -> None:
    first = build_policy(seed=11, vocab_size=24, d_model=32, n_layers=2, n_heads=4)
    second = build_policy(seed=11, vocab_size=24, d_model=32, n_layers=2, n_heads=4)
    third = build_policy(seed=12, vocab_size=24, d_model=32, n_layers=2, n_heads=4)
    first_state = first.state_dict()
    second_state = second.state_dict()
    third_state = third.state_dict()
    assert all(torch.equal(first_state[key], second_state[key]) for key in first_state)
    assert any(not torch.equal(first_state[key], third_state[key]) for key in first_state)


def test_reference_copy_matches_and_is_frozen() -> None:
    policy = build_policy(seed=0, vocab_size=16, d_model=32, n_layers=1, n_heads=4, max_seq_len=16)
    reference = FrozenReference.from_policy(policy)
    ids = torch.tensor([[1, 4, 2, 3]])
    policy.train()
    assert torch.equal(policy(ids), reference(ids))
    assert all(not parameter.requires_grad for parameter in reference.parameters())
    policy.tok_emb.weight.data.add_(1.0)
    assert not torch.equal(policy(ids), reference(ids))


def test_config_and_forward_reject_bad_inputs() -> None:
    with pytest.raises(ValueError, match="n_heads"):
        PolicyConfig(d_model=30, n_heads=4)
    with pytest.raises(ValueError, match="dropout"):
        PolicyConfig(dropout=1.0)
    policy = build_policy(seed=0, vocab_size=8, d_model=16, n_layers=1, n_heads=4, max_seq_len=4)
    with pytest.raises(ValueError, match="max_seq_len"):
        policy(torch.zeros(1, 5, dtype=torch.long))
    with pytest.raises(ValueError, match="out of range"):
        policy(torch.tensor([[8]]))
    with pytest.raises(ValueError, match="attention_mask"):
        policy(torch.tensor([[1, 2]]), attention_mask=torch.ones(1, 3))
