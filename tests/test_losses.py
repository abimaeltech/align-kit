"""Closed-form values and gradient signs for DPO, ORPO, SimPO, and KTO."""

from __future__ import annotations

import math

import pytest
import torch

from align_kit.losses import (
    dpo_loss,
    kto_loss,
    kto_loss_unpaired,
    log_odds,
    orpo_loss,
    simpo_loss,
)


def _logsigmoid(value: float) -> float:
    if value >= 0:
        return -math.log1p(math.exp(-value))
    return value - math.log1p(math.exp(value))


def _sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def test_log_odds_matches_the_definition_and_stays_finite() -> None:
    for value in (-0.2, -0.5, -1.5, -8.0):
        probability = math.exp(value)
        expected = math.log(probability / (1.0 - probability))
        got = float(log_odds(torch.tensor([value])))
        assert math.isclose(got, expected, rel_tol=1e-5, abs_tol=1e-6)
    saturated = log_odds(torch.tensor([0.0, -100.0]))
    assert torch.isfinite(saturated).all()


def test_dpo_sigmoid_matches_the_closed_form_and_the_implicit_reward() -> None:
    beta = 0.5
    policy_c = torch.tensor([-1.0, -2.0])
    policy_r = torch.tensor([-2.0, -0.5])
    ref_c = torch.tensor([-1.5, -2.0])
    ref_r = torch.tensor([-1.5, -1.5])
    out = dpo_loss(policy_c, policy_r, ref_c, ref_r, beta=beta, label_smoothing=0.0)
    losses = []
    margins = []
    for index in range(2):
        delta = (policy_c[index] - ref_c[index]) - (policy_r[index] - ref_r[index])
        losses.append(-_logsigmoid(beta * float(delta)))
        margins.append(beta * float(delta))
    assert torch.allclose(out.loss, torch.tensor(sum(losses) / 2), atol=1e-6)
    assert torch.allclose(out.reward_margin, torch.tensor(sum(margins) / 2), atol=1e-6)
    assert torch.allclose(out.chosen_rewards, beta * (policy_c - ref_c))
    assert torch.allclose(out.rejected_rewards, beta * (policy_r - ref_r))


def test_dpo_is_log_two_when_policy_matches_reference_even_if_lengths_differ() -> None:
    # Equal log-ratios, not equal raw log-probs. Margin is exactly zero.
    policy_c = torch.tensor([-10.0, -1.0])
    policy_r = torch.tensor([-4.0, -3.0])
    ref_c = policy_c + 2.0
    ref_r = policy_r + 2.0
    out = dpo_loss(policy_c, policy_r, ref_c, ref_r, beta=0.7, label_smoothing=0.25)
    assert torch.allclose(out.loss, torch.tensor(math.log(2.0)), atol=1e-6)
    assert torch.allclose(out.reward_margin, torch.zeros(()), atol=1e-6)
    assert float(out.preference_accuracy) == 0.0


def test_dpo_label_smoothing_interpolates_the_flipped_pair() -> None:
    beta = 0.5
    alpha = 0.1
    delta = 1.2
    policy_c = torch.tensor([delta])
    policy_r = torch.tensor([0.0])
    ref = torch.zeros(1)
    out = dpo_loss(
        policy_c,
        policy_r,
        ref,
        ref,
        beta=beta,
        label_smoothing=alpha,
    )
    expected = -(1 - alpha) * _logsigmoid(beta * delta) - alpha * _logsigmoid(-beta * delta)
    unsmoothed = -_logsigmoid(beta * delta)
    assert math.isclose(float(out.loss), expected, abs_tol=1e-6)
    # Smoothing a correct ranking raises the loss toward the flipped label.
    assert float(out.loss) > unsmoothed


def test_dpo_gradient_increases_chosen_logprob_and_decreases_rejected() -> None:
    beta = 0.5
    policy_c = torch.tensor([0.2, -0.4], requires_grad=True)
    policy_r = torch.tensor([-0.1, 0.3], requires_grad=True)
    ref_c = torch.tensor([0.0, -0.2])
    ref_r = torch.tensor([-0.3, 0.1])
    out = dpo_loss(policy_c, policy_r, ref_c, ref_r, beta=beta)
    out.loss.backward()
    assert policy_c.grad is not None and policy_r.grad is not None
    expected_c = []
    expected_r = []
    for index in range(2):
        delta = float(
            ((policy_c[index] - ref_c[index]) - (policy_r[index] - ref_r[index])).detach()
        )
        factor = _sigmoid(-beta * delta)
        # d(mean loss) / d log π_θ(y_w) = -β σ(-βΔ) / B < 0
        expected_c.append((-beta * factor) / 2)
        expected_r.append((beta * factor) / 2)
    assert torch.allclose(policy_c.grad, torch.tensor(expected_c), atol=1e-6)
    assert torch.allclose(policy_r.grad, torch.tensor(expected_r), atol=1e-6)
    assert torch.all(policy_c.grad < 0)
    assert torch.all(policy_r.grad > 0)


def test_ipo_is_zero_at_the_target_margin_and_quadratic_elsewhere() -> None:
    beta = 0.25
    target = 1.0 / (2.0 * beta)
    chosen = torch.tensor([target, 0.0])
    rejected = torch.tensor([0.0, 0.0])
    ref = torch.zeros(2)
    out = dpo_loss(chosen, rejected, ref, ref, beta=beta, loss_type="ipo")
    # Example 0 sits on the target. Example 1 has Δ = 0, so loss is target².
    assert math.isclose(float(out.loss), (target**2) / 2, abs_tol=1e-6)
    on_target = dpo_loss(
        torch.tensor([target]),
        torch.zeros(1),
        torch.zeros(1),
        torch.zeros(1),
        beta=beta,
        loss_type="ipo",
    )
    assert float(on_target.loss) == 0.0


def test_orpo_matches_sft_plus_lambda_times_odds_penalty() -> None:
    chosen = torch.tensor([-0.4, -1.1])
    rejected = torch.tensor([-1.2, -0.3])
    lam = 0.3
    out = orpo_loss(chosen, rejected, lambda_=lam)
    penalties = []
    nlls = []
    for index in range(2):
        odds_gap = float(
            log_odds(chosen[index : index + 1]) - log_odds(rejected[index : index + 1])
        )
        penalties.append(-_logsigmoid(odds_gap))
        nlls.append(-float(chosen[index]))
    expected = sum(nll + lam * penalty for nll, penalty in zip(nlls, penalties, strict=True)) / 2
    assert math.isclose(float(out.loss), expected, abs_tol=1e-6)
    assert math.isclose(float(out.extras["nll"]), sum(nlls) / 2, abs_tol=1e-6)
    assert math.isclose(float(out.extras["odds_penalty"]), sum(penalties) / 2, abs_tol=1e-6)


def test_orpo_lambda_zero_is_chosen_sft_and_ignores_the_rejected_completion() -> None:
    chosen = torch.tensor([-0.7, -1.4], requires_grad=True)
    rejected = torch.tensor([-0.2, -2.0], requires_grad=True)
    out = orpo_loss(chosen, rejected, lambda_=0.0)
    assert torch.allclose(out.loss, -chosen.mean())
    out.loss.backward()
    assert rejected.grad is not None
    assert torch.equal(rejected.grad, torch.zeros_like(rejected))
    assert chosen.grad is not None and torch.all(chosen.grad < 0)

    chosen2 = chosen.detach().clone().requires_grad_(True)
    rejected2 = rejected.detach().clone().requires_grad_(True)
    supervised = orpo_loss(chosen2, rejected2, lambda_=1.0)
    supervised.loss.backward()
    assert rejected2.grad is not None and torch.all(rejected2.grad > 0)
    assert chosen2.grad is not None and torch.all(chosen2.grad < 0)


def test_simpo_margin_and_gamma() -> None:
    chosen = torch.tensor([-0.25, -0.5])
    rejected = torch.tensor([-0.25, -1.0])
    beta = 2.0
    gamma = 0.0
    out = simpo_loss(chosen, rejected, beta=beta, gamma=gamma)
    # First pair is tied, second has reward gap β * 0.5.
    expected = (-_logsigmoid(0.0) - _logsigmoid(beta * 0.5)) / 2
    assert math.isclose(float(out.loss), expected, abs_tol=1e-6)
    assert torch.allclose(out.chosen_rewards, beta * chosen)
    assert math.isclose(float(out.reward_margin), beta * 0.25, abs_tol=1e-6)
    tied = simpo_loss(torch.tensor([-0.3]), torch.tensor([-0.3]), beta=2.0, gamma=0.4)
    assert math.isclose(float(tied.loss), -_logsigmoid(-0.4), abs_tol=1e-6)
    assert float(tied.loss) > math.log(2.0)
    assert float(tied.preference_accuracy) == 0.0


def test_simpo_gradient_pushes_the_normalized_margin_above_gamma() -> None:
    chosen = torch.tensor([-1.0], requires_grad=True)
    rejected = torch.tensor([-1.0], requires_grad=True)
    simpo_loss(chosen, rejected, beta=2.0, gamma=0.1).loss.backward()
    assert chosen.grad is not None and float(chosen.grad) < 0
    assert rejected.grad is not None and float(rejected.grad) > 0


def test_kto_closed_form_and_stop_gradient_baseline() -> None:
    beta = 0.5
    chosen = torch.tensor([1.0, 0.5], requires_grad=True)
    rejected = torch.tensor([-0.25, 0.75], requires_grad=True)
    ref_c = torch.zeros(2)
    ref_r = torch.zeros(2)
    out = kto_loss(chosen, rejected, ref_c, ref_r, beta=beta)
    logratios = [1.0, 0.5, -0.25, 0.75]
    z0 = max(0.0, sum(logratios) / 4)
    assert math.isclose(z0, 0.5)
    assert math.isclose(float(out.extras["kl_baseline"]), z0, abs_tol=1e-6)
    terms = []
    for value in logratios[:2]:
        terms.append(1.0 - _sigmoid(beta * (value - z0)))
    for value in logratios[2:]:
        terms.append(1.0 - _sigmoid(beta * (z0 - value)))
    assert math.isclose(float(out.loss.detach()), sum(terms) / 4, abs_tol=1e-6)
    out.loss.backward()

    def sigmoid_prime(value: float) -> float:
        base = _sigmoid(value)
        return base * (1.0 - base)

    expected_c = []
    expected_r = []
    for value in (1.0, 0.5):
        slope = sigmoid_prime(beta * (value - z0))
        expected_c.append((1.0 / 4.0) * (-slope * beta))
    for value in (-0.25, 0.75):
        slope = sigmoid_prime(beta * (z0 - value))
        expected_r.append((1.0 / 4.0) * (slope * beta))
    assert chosen.grad is not None and rejected.grad is not None
    assert torch.allclose(chosen.grad, torch.tensor(expected_c), atol=1e-6)
    assert torch.allclose(rejected.grad, torch.tensor(expected_r), atol=1e-6)


def test_kto_identity_reference_is_one_half_and_class_weights_scale() -> None:
    zeros = torch.zeros(3)
    out = kto_loss(zeros, zeros, zeros, zeros, beta=0.8)
    assert math.isclose(float(out.loss), 0.5, abs_tol=1e-6)
    assert float(out.preference_accuracy) == 0.0
    weighted = kto_loss(
        zeros,
        zeros,
        zeros,
        zeros,
        beta=0.8,
        desirable_weight=2.0,
        undesirable_weight=4.0,
    )
    assert math.isclose(float(weighted.loss), (2.0 * 0.5 + 4.0 * 0.5) / 2, abs_tol=1e-6)


def test_kto_unpaired_one_sided_feedback_is_defined() -> None:
    policy = torch.tensor([1.5, -0.25], requires_grad=True)
    reference = torch.zeros(2)
    desirable = torch.tensor([True, True])
    out = kto_loss_unpaired(policy, reference, desirable, beta=1.0)
    assert float(out.extras["margin_defined"]) == 0.0
    assert float(out.reward_margin) == 0.0
    assert out.rejected_rewards.numel() == 0
    assert torch.isfinite(out.loss)
    out.loss.backward()
    assert policy.grad is not None and torch.all(policy.grad < 0)

    undesirable = torch.tensor([False, False])
    policy_u = torch.tensor([1.5, -0.25], requires_grad=True)
    bad = kto_loss_unpaired(policy_u, reference, undesirable, beta=1.0)
    bad.loss.backward()
    assert policy_u.grad is not None
    # Raising an undesirable log-ratio always increases the KTO loss.
    assert float(policy_u.grad[0]) > 0
    assert float(policy_u.grad[1]) > 0


def test_kto_unpaired_accuracy_uses_the_class_means() -> None:
    policy = torch.tensor([1.0, 0.0, -1.0])
    reference = torch.zeros(3)
    labels = torch.tensor([True, True, False])
    out = kto_loss_unpaired(policy, reference, labels, beta=2.0)
    # Rewards are β * log-ratio: [2, 0] desirable, [-2] undesirable.
    assert math.isclose(float(out.reward_margin), 1.0 - (-2.0), abs_tol=1e-6)
    # Both desirable rewards (2 and 0) exceed the undesirable mean (-2).
    assert float(out.preference_accuracy) == 1.0


def test_loss_validation() -> None:
    good = torch.zeros(2)
    with pytest.raises(ValueError, match="beta"):
        dpo_loss(good, good, good, good, beta=0.0)
    with pytest.raises(ValueError, match="label_smoothing"):
        dpo_loss(good, good, good, good, label_smoothing=1.5)
    with pytest.raises(ValueError, match="label_smoothing"):
        dpo_loss(good, good, good, good, loss_type="ipo", label_smoothing=0.1)
    with pytest.raises(ValueError, match="loss_type"):
        dpo_loss(good, good, good, good, loss_type="hinge")
    with pytest.raises(ValueError, match="batch size"):
        simpo_loss(torch.zeros(0), torch.zeros(0))
    with pytest.raises(ValueError, match="shape"):
        orpo_loss(torch.zeros(2), torch.zeros(3))
    with pytest.raises(ValueError, match="shape"):
        kto_loss(good.unsqueeze(0), good, good, good)
    with pytest.raises(ValueError, match="lambda"):
        orpo_loss(good, good, lambda_=-0.1)
    with pytest.raises(TypeError, match="desirable"):
        kto_loss_unpaired(good, good, [True, False])  # type: ignore[arg-type]
