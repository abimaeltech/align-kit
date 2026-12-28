"""Seeded CPU benchmarks shared by the CLI and the tests."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass

from align_kit.data import (
    FeedbackExample,
    PreferencePair,
    generate_polarity_pairs,
    iter_ordered_batches,
    iter_pair_batches,
)
from align_kit.losses import METHODS
from align_kit.models import build_policy
from align_kit.trainer import AlignmentTrainer, TrainConfig


@dataclass(frozen=True)
class BenchmarkConfig:
    """Shared data and model settings for a polarity-task run."""

    seed: int = 0
    steps: int = 12
    batch_size: int = 8
    lr: float = 5e-3
    weight_decay: float = 0.0
    n_examples: int = 64
    prompt_len: int = 2
    completion_len: int = 4
    vocab_size: int = 32
    d_model: int = 64
    n_layers: int = 2
    n_heads: int = 4
    max_seq_len: int = 128
    max_grad_norm: float = 1.0

    def __post_init__(self) -> None:
        need = self.prompt_len + self.completion_len
        if need > self.max_seq_len:
            raise ValueError(
                f"prompt_len + completion_len = {need} exceeds max_seq_len {self.max_seq_len}"
            )
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")


def method_train_config(
    method: str,
    bench: BenchmarkConfig,
    **overrides: object,
) -> TrainConfig:
    """Loss defaults used by ``align-kit train`` and ``align-kit compare``.

    DPO and KTO use ``β = 0.5``. SimPO uses ``β = 2`` and target margin
    ``γ = 0.1`` so the required gap in average log-probability is ``γ/β = 0.05``,
    which a tiny policy can actually reach. ORPO uses ``λ = 0.5``.
    """
    method = method.lower().strip()
    if method not in METHODS:
        raise ValueError(f"method must be one of {', '.join(METHODS)}")
    specific: dict[str, object] = {
        "dpo": {"beta": 0.5, "label_smoothing": 0.0, "loss_type": "sigmoid"},
        "orpo": {"beta": 0.5, "orpo_lambda": 0.5},
        "simpo": {"beta": 2.0, "gamma": 0.1},
        "kto": {"beta": 0.5, "desirable_weight": 1.0, "undesirable_weight": 1.0},
    }[method]
    specific.update(overrides)
    return TrainConfig(
        method=method,
        lr=bench.lr,
        weight_decay=bench.weight_decay,
        max_grad_norm=bench.max_grad_norm,
        seed=bench.seed,
        **specific,  # type: ignore[arg-type]
    )


def hyperparameters(config: TrainConfig) -> dict[str, float | int | str]:
    return {
        "beta": config.beta,
        "gamma": config.gamma,
        "lambda": config.orpo_lambda,
        "label_smoothing": config.label_smoothing,
        "loss_type": config.loss_type,
        "lr": config.lr,
        "weight_decay": config.weight_decay,
        "desirable_weight": config.desirable_weight,
        "undesirable_weight": config.undesirable_weight,
        "max_grad_norm": config.max_grad_norm,
    }


def run_training(
    method: str,
    bench: BenchmarkConfig | None = None,
    **overrides: object,
) -> dict[str, object]:
    """Train one method from a fresh seeded policy on the polarity task."""
    bench = bench if bench is not None else BenchmarkConfig()
    pairs = generate_polarity_pairs(
        bench.n_examples,
        seed=bench.seed,
        prompt_len=bench.prompt_len,
        completion_len=bench.completion_len,
        vocab_size=bench.vocab_size,
    )
    policy = build_policy(
        seed=bench.seed,
        vocab_size=bench.vocab_size,
        d_model=bench.d_model,
        n_layers=bench.n_layers,
        n_heads=bench.n_heads,
        max_seq_len=bench.max_seq_len,
    )
    config = method_train_config(method, bench, **overrides)
    trainer = AlignmentTrainer(policy, config)
    history = trainer.train(
        iter_pair_batches(
            pairs,
            batch_size=bench.batch_size,
            num_steps=bench.steps,
            seed=bench.seed,
        )
    )
    return {
        "method": config.method,
        "hyperparameters": hyperparameters(config),
        "history": history,
        "trainer": trainer,
    }


def compare_methods(
    bench: BenchmarkConfig | None = None,
    methods: Sequence[str] = METHODS,
    per_method: Mapping[str, Mapping[str, object]] | None = None,
) -> dict[str, object]:
    """Train every method on the same polarity task, model seed, and batch stream.

    Each method starts from its own freshly initialized policy with ``bench.seed``.
    Batch order comes from ``iter_pair_batches(..., seed=bench.seed)``, so the
    data stream matches even though the losses do not share parameters.
    """
    bench = bench if bench is not None else BenchmarkConfig()
    overrides_by_method = dict(per_method or {})
    results = []
    for method in methods:
        extra = dict(overrides_by_method.get(method, {}))
        trained = run_training(method, bench, **extra)
        trained.pop("trainer")
        results.append(trained)
    return {"task": "polarity", "benchmark": asdict(bench), "results": results}


def _weighted_mean(
    rows: Sequence[Mapping[str, object]],
    weights: Sequence[int],
    key: str,
) -> float | None:
    numerator = 0.0
    denominator = 0.0
    for row, weight in zip(rows, weights, strict=True):
        value = row[key]
        if value is None:
            return None
        numerator += float(value) * weight
        denominator += weight
    if denominator == 0:
        return None
    return numerator / denominator


def score_examples(
    examples: Sequence[PreferencePair | FeedbackExample],
    *,
    method: str,
    seed: int = 0,
    vocab_size: int = 32,
    d_model: int = 64,
    n_layers: int = 2,
    n_heads: int = 4,
    max_seq_len: int = 128,
    batch_size: int | None = None,
    **loss_overrides: object,
) -> dict[str, object]:
    """Evaluate reward margin and preference accuracy of a freshly seeded policy.

    The reference is a frozen copy of that policy, which is the right baseline
    for an untrained run: DPO and KTO implicit rewards are ~0 and the KL is ~0.
    ORPO and SimPO rewards come only from the policy, so their margins are
    nonzero as soon as chosen and rejected log-probabilities differ.

    ``batch_size`` defaults to the full dataset so KTO's KL baseline is one
    number for the file. Pass a smaller batch to score long files; KTO's
    baseline is then estimated inside each batch and the reported metrics are
    example-weighted means of those batches.
    """
    if len(examples) < 1:
        raise ValueError("examples must be non-empty")
    if isinstance(examples[0], FeedbackExample) and method != "kto":
        raise ValueError("unpaired feedback can only be scored with method='kto'")
    width = 0
    for example in examples:
        if isinstance(example, PreferencePair):
            width = max(width, len(example.prompt) + len(example.chosen))
            width = max(width, len(example.prompt) + len(example.rejected))
        else:
            width = max(width, len(example.prompt) + len(example.completion))
    if width > max_seq_len:
        raise ValueError(f"example length {width} exceeds max_seq_len {max_seq_len}")
    highest = 0
    for example in examples:
        sequences: tuple[tuple[int, ...], ...]
        if isinstance(example, PreferencePair):
            sequences = (example.prompt, example.chosen, example.rejected)
        else:
            sequences = (example.prompt, example.completion)
        for sequence in sequences:
            if sequence:
                highest = max(highest, max(sequence))
    if highest >= vocab_size:
        raise ValueError(
            f"token id {highest} does not fit vocab_size={vocab_size}; raise --vocab-size"
        )

    bench = BenchmarkConfig(
        seed=seed,
        steps=1,
        batch_size=batch_size or len(examples),
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        max_seq_len=max_seq_len,
        prompt_len=1,
        completion_len=1,
    )
    policy = build_policy(
        seed=seed,
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        max_seq_len=max_seq_len,
    )
    config = method_train_config(method, bench, **loss_overrides)
    trainer = AlignmentTrainer(policy, config)
    size = batch_size if batch_size is not None else len(examples)
    rows: list[dict[str, object]] = []
    weights: list[int] = []
    for batch in iter_ordered_batches(examples, batch_size=size):
        weight = int(
            batch["chosen_input_ids"].shape[0]
            if "chosen_input_ids" in batch
            else batch["input_ids"].shape[0]
        )
        rows.append(trainer.evaluate(batch))
        weights.append(weight)
    summary_keys = (
        "loss",
        "chosen_reward",
        "rejected_reward",
        "reward_margin",
        "preference_accuracy",
        "kl",
    )
    summary: dict[str, object] = {
        "method": config.method,
        "examples": len(examples),
        "seed": seed,
        "reference": "frozen copy of the seeded policy",
        "hyperparameters": hyperparameters(config),
    }
    for key in summary_keys:
        summary[key] = _weighted_mean(rows, weights, key)
    return summary
