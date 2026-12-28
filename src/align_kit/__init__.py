"""Preference-alignment algorithms with exact, CPU-testable losses."""

from align_kit.benchmark import BenchmarkConfig, compare_methods, run_training, score_examples
from align_kit.data import (
    FeedbackExample,
    PreferencePair,
    collate_feedback,
    collate_pairs,
    generate_polarity_pairs,
    iter_feedback_batches,
    iter_pair_batches,
    load_feedback_jsonl,
    load_preference_jsonl,
    pairs_to_feedback,
    write_feedback_jsonl,
    write_preference_jsonl,
)
from align_kit.logprobs import sequence_logprobs, token_kl
from align_kit.losses import (
    METHODS,
    REFERENCE_BASED_METHODS,
    REFERENCE_FREE_METHODS,
    PreferenceLossOutput,
    dpo_loss,
    kto_loss,
    kto_loss_unpaired,
    log_odds,
    orpo_loss,
    simpo_loss,
)
from align_kit.models import CausalTransformer, PolicyConfig, build_policy
from align_kit.reference import FrozenReference
from align_kit.seeding import seed_everything
from align_kit.trainer import AlignmentTrainer, TrainConfig
from align_kit.version import __version__

__all__ = [
    "METHODS",
    "REFERENCE_BASED_METHODS",
    "REFERENCE_FREE_METHODS",
    "AlignmentTrainer",
    "BenchmarkConfig",
    "CausalTransformer",
    "FeedbackExample",
    "FrozenReference",
    "PolicyConfig",
    "PreferenceLossOutput",
    "PreferencePair",
    "TrainConfig",
    "__version__",
    "build_policy",
    "collate_feedback",
    "collate_pairs",
    "compare_methods",
    "dpo_loss",
    "generate_polarity_pairs",
    "iter_feedback_batches",
    "iter_pair_batches",
    "kto_loss",
    "kto_loss_unpaired",
    "load_feedback_jsonl",
    "load_preference_jsonl",
    "log_odds",
    "orpo_loss",
    "pairs_to_feedback",
    "run_training",
    "score_examples",
    "seed_everything",
    "sequence_logprobs",
    "simpo_loss",
    "token_kl",
    "write_feedback_jsonl",
    "write_preference_jsonl",
]
