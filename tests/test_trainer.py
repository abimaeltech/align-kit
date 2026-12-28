"""Trainer telemetry, reference handling, determinism, and CPU convergence."""

from __future__ import annotations

import json
import math
from dataclasses import replace

import pytest
import torch

from align_kit.benchmark import BenchmarkConfig, compare_methods, run_training, score_examples
from align_kit.data import (
    collate_feedback,
    collate_pairs,
    generate_polarity_pairs,
    iter_feedback_batches,
    iter_pair_batches,
    pairs_to_feedback,
)
from align_kit.models import build_policy
from align_kit.reference import FrozenReference
from align_kit.trainer import CORE_METRIC_KEYS, AlignmentTrainer, TrainConfig


def _policy(seed: int = 0) -> torch.nn.Module:
    return build_policy(
        seed=seed,
        vocab_size=32,
        d_model=32,
        n_layers=1,
        n_heads=4,
        max_seq_len=32,
    )


def _batch(n: int = 4) -> dict[str, torch.Tensor]:
    pairs = generate_polarity_pairs(n, seed=0, prompt_len=2, completion_len=3, vocab_size=32)
    return collate_pairs(pairs)


def test_reference_based_methods_start_at_the_identity_fixed_point() -> None:
    batch = _batch()
    dpo = AlignmentTrainer(_policy(0), TrainConfig(method="dpo", beta=0.5, seed=0))
    dpo_metrics = dpo.evaluate(batch)
    assert math.isclose(float(dpo_metrics["loss"]), math.log(2.0), abs_tol=1e-6)
    assert dpo_metrics["chosen_reward"] == 0.0
    assert dpo_metrics["rejected_reward"] == 0.0
    assert dpo_metrics["reward_margin"] == 0.0
    assert dpo_metrics["preference_accuracy"] == 0.0
    assert dpo_metrics["kl"] == 0.0

    ipo = AlignmentTrainer(
        _policy(0),
        TrainConfig(method="dpo", beta=0.5, loss_type="ipo", seed=0),
    )
    # Δ = 0 and the IPO target is 1 / (2β) = 1, so the squared loss is 1.
    assert math.isclose(float(ipo.evaluate(batch)["loss"]), 1.0, abs_tol=1e-6)

    smoothed = AlignmentTrainer(
        _policy(0),
        TrainConfig(method="dpo", beta=0.5, label_smoothing=0.2, seed=0),
    )
    assert math.isclose(float(smoothed.evaluate(batch)["loss"]), math.log(2.0), abs_tol=1e-6)

    kto = AlignmentTrainer(_policy(0), TrainConfig(method="kto", beta=0.5, seed=0))
    kto_metrics = kto.evaluate(batch)
    assert math.isclose(float(kto_metrics["loss"]), 0.5, abs_tol=1e-6)
    assert kto_metrics["reward_margin"] == 0.0
    assert kto_metrics["preference_accuracy"] == 0.0
    assert kto_metrics["kl"] == 0.0
    assert math.isclose(float(kto_metrics["kl_baseline"]), 0.0, abs_tol=1e-6)


def test_reference_free_losses_ignore_the_reference_but_kl_does_not() -> None:
    batch = _batch()
    for method in ("orpo", "simpo"):
        policy = _policy(1)
        reference = FrozenReference.from_policy(policy)
        trainer = AlignmentTrainer(policy, TrainConfig(method=method, seed=1), reference=reference)
        before = trainer.evaluate(batch)
        assert before["kl"] == 0.0
        with torch.no_grad():
            for parameter in reference.parameters():
                parameter.add_(0.25)
        after = trainer.evaluate(batch)
        assert after["loss"] == before["loss"]
        assert after["reward_margin"] == before["reward_margin"]
        assert after["preference_accuracy"] == before["preference_accuracy"]
        assert float(after["kl"]) > 1e-4


def test_reference_based_losses_change_when_the_reference_changes() -> None:
    batch = _batch()
    for method in ("dpo", "kto"):
        policy = _policy(2)
        trainer = AlignmentTrainer(policy, TrainConfig(method=method, seed=2))
        before = trainer.evaluate(batch)
        with torch.no_grad():
            for parameter in trainer.reference.parameters():
                parameter.add_(0.25)
        after = trainer.evaluate(batch)
        assert after["loss"] != before["loss"]
        assert float(after["kl"]) > 1e-4


def test_step_updates_the_policy_and_leaves_the_reference_frozen(tmp_path) -> None:
    policy = _policy(0)
    trainer = AlignmentTrainer(policy, TrainConfig(method="dpo", beta=0.5, lr=5e-3, seed=0))
    reference_before = {
        key: value.detach().clone() for key, value in trainer.reference.state_dict().items()
    }
    policy_before = {key: value.detach().clone() for key, value in policy.state_dict().items()}
    history = trainer.train(
        iter_pair_batches(generate_polarity_pairs(8, seed=0), batch_size=4, num_steps=3, seed=0)
    )
    assert len(history) == 3
    assert set(CORE_METRIC_KEYS) <= history[0].keys()
    assert float(history[0]["grad_norm"]) > 0.0
    assert float(history[1]["kl"]) > 0.0
    for key, value in trainer.reference.state_dict().items():
        assert torch.equal(value, reference_before[key])
    assert any(
        not torch.equal(value, policy_before[key]) for key, value in policy.state_dict().items()
    )
    metrics_path = tmp_path / "metrics.jsonl"
    trainer.export_jsonl(metrics_path)
    rows = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 3
    assert rows[0]["step"] == 0
    assert rows[-1]["method"] == "dpo"


def test_training_is_deterministic_for_a_fixed_seed() -> None:
    bench = BenchmarkConfig(
        seed=0,
        steps=3,
        batch_size=4,
        n_examples=8,
        d_model=32,
        n_layers=1,
        n_heads=4,
        max_seq_len=32,
    )
    first = run_training("simpo", bench)["history"]
    second = run_training("simpo", bench)["history"]
    assert first == second
    other = run_training("simpo", replace(bench, seed=1))["history"]
    assert other != first


def test_all_four_methods_converge_on_the_cpu_polarity_task() -> None:
    bench = BenchmarkConfig(
        seed=0,
        steps=8,
        batch_size=8,
        lr=5e-3,
        n_examples=64,
        d_model=64,
        n_layers=2,
        n_heads=4,
    )
    payload = compare_methods(bench)
    assert [result["method"] for result in payload["results"]] == ["dpo", "orpo", "simpo", "kto"]
    for result in payload["results"]:
        history = result["history"]
        assert len(history) == 8
        first, last = history[0], history[-1]
        assert float(last["loss"]) < float(first["loss"])
        assert float(last["reward_margin"]) > float(first["reward_margin"]) + 0.5
        assert float(last["preference_accuracy"]) == 1.0
        assert float(last["kl"]) > 0.0
        assert float(first["kl"]) == 0.0
        assert math.isfinite(float(last["grad_norm"]))
    dpo_start = payload["results"][0]["history"][0]
    kto_start = payload["results"][3]["history"][0]
    assert math.isclose(float(dpo_start["loss"]), math.log(2.0), abs_tol=1e-6)
    assert math.isclose(float(kto_start["loss"]), 0.5, abs_tol=1e-6)


def test_unpaired_kto_trains_and_paired_methods_reject_unpaired_batches() -> None:
    pairs = generate_polarity_pairs(4, seed=0, completion_len=2)
    feedback = pairs_to_feedback(pairs)
    policy = _policy(0)
    trainer = AlignmentTrainer(policy, TrainConfig(method="kto", beta=0.5, lr=5e-3, seed=0))
    history = trainer.train(iter_feedback_batches(feedback, batch_size=4, num_steps=2, seed=0))
    assert math.isfinite(float(history[-1]["loss"]))
    assert history[0]["kl"] == 0.0

    dpo = AlignmentTrainer(_policy(0), TrainConfig(method="dpo", seed=0))
    with pytest.raises(ValueError, match="unpaired"):
        dpo.evaluate(collate_feedback(feedback[:2]))


def test_variable_length_completions_produce_finite_metrics() -> None:
    pairs = generate_polarity_pairs(3, seed=2, prompt_len=2, completion_len=4)
    # Rewrite one pair so chosen and rejected lengths differ inside the batch.
    pairs[1] = type(pairs[1])(pairs[1].prompt, (2, 2), (3, 3, 3, 3, 3))
    trainer = AlignmentTrainer(_policy(2), TrainConfig(method="simpo", seed=2))
    metrics = trainer.step(collate_pairs(pairs))
    assert math.isfinite(float(metrics["loss"]))
    assert math.isfinite(float(metrics["reward_margin"]))


def test_score_examples_reports_margin_and_accuracy() -> None:
    pairs = generate_polarity_pairs(6, seed=0, completion_len=3)
    dpo = score_examples(
        pairs, method="dpo", seed=0, d_model=32, n_layers=1, n_heads=4, max_seq_len=32
    )
    assert math.isclose(float(dpo["loss"]), math.log(2.0), abs_tol=1e-5)
    assert dpo["reward_margin"] == 0.0
    assert dpo["preference_accuracy"] == 0.0
    assert dpo["kl"] == 0.0
    assert dpo["examples"] == 6

    simpo = score_examples(
        pairs, method="simpo", seed=0, d_model=32, n_layers=1, n_heads=4, max_seq_len=32
    )
    assert simpo["reward_margin"] is not None
    assert 0.0 <= float(simpo["preference_accuracy"]) <= 1.0

    feedback = pairs_to_feedback(pairs)
    kto = score_examples(
        feedback, method="kto", seed=0, d_model=32, n_layers=1, n_heads=4, max_seq_len=32
    )
    assert math.isclose(float(kto["loss"]), 0.5, abs_tol=1e-5)
    with pytest.raises(ValueError, match="kto"):
        score_examples(feedback, method="dpo", seed=0, d_model=32, n_layers=1, n_heads=4)


def test_trainer_rejects_a_shared_reference_module() -> None:
    policy = _policy(0)
    with pytest.raises(ValueError, match="distinct"):
        AlignmentTrainer(policy, TrainConfig(method="dpo"), reference=policy)
    with pytest.raises(ValueError, match="method"):
        TrainConfig(method="ppo")
    with pytest.raises(ValueError, match="IPO"):
        TrainConfig(method="dpo", loss_type="ipo", label_smoothing=0.1)
