"""``align-kit`` command line."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from align_kit.benchmark import (
    BenchmarkConfig,
    compare_methods,
    run_training,
    score_examples,
)
from align_kit.data import load_feedback_jsonl, load_preference_jsonl
from align_kit.losses import METHODS
from align_kit.reporting import dump_json, format_comparison, format_metrics_line, json_ready
from align_kit.version import __version__


def _add_model_args(
    parser: argparse.ArgumentParser,
    *,
    with_steps: bool,
    batch_size_default: int | None = 8,
) -> None:
    parser.add_argument(
        "--seed", type=int, default=0, help="seed for the policy and the batch order"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=batch_size_default,
        help="examples per step (inspect defaults to the whole file)",
    )
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--n-examples", type=int, default=64)
    parser.add_argument("--prompt-len", type=int, default=2)
    parser.add_argument("--completion-len", type=int, default=4)
    parser.add_argument("--vocab-size", type=int, default=32)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--max-seq-len", type=int, default=128)
    if with_steps:
        parser.add_argument("--steps", type=int, default=12)


def _add_loss_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--beta",
        type=float,
        default=None,
        help="override β (DPO/KTO default 0.5, SimPO default 2)",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=None,
        help="SimPO target margin γ in reward space (default 0.1)",
    )
    parser.add_argument(
        "--lambda",
        dest="orpo_lambda",
        type=float,
        default=None,
        help="ORPO odds-ratio weight λ (default 0.5). 0 trains chosen-only SFT.",
    )
    parser.add_argument(
        "--label-smoothing",
        type=float,
        default=None,
        help="DPO sigmoid label smoothing α in [0, 1] (default 0)",
    )
    parser.add_argument(
        "--ipo",
        action="store_true",
        help="use the IPO squared loss instead of sigmoid DPO",
    )
    parser.add_argument("--desirable-weight", type=float, default=None, help="KTO λ_D (default 1)")
    parser.add_argument(
        "--undesirable-weight",
        type=float,
        default=None,
        help="KTO λ_U (default 1)",
    )


def _bench_from_args(args: argparse.Namespace, *, steps: int) -> BenchmarkConfig:
    return BenchmarkConfig(
        seed=args.seed,
        steps=steps,
        batch_size=args.batch_size,
        lr=args.lr,
        n_examples=args.n_examples,
        prompt_len=args.prompt_len,
        completion_len=args.completion_len,
        vocab_size=args.vocab_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        max_seq_len=args.max_seq_len,
    )


def _loss_overrides(args: argparse.Namespace, method: str) -> dict[str, object]:
    overrides: dict[str, object] = {}
    if args.beta is not None:
        overrides["beta"] = args.beta
    if method == "dpo":
        if args.label_smoothing is not None:
            overrides["label_smoothing"] = args.label_smoothing
        if args.ipo:
            overrides["loss_type"] = "ipo"
    elif args.ipo or args.label_smoothing is not None:
        raise ValueError("--ipo and --label-smoothing apply only to --method dpo")
    if method == "simpo" and args.gamma is not None:
        overrides["gamma"] = args.gamma
    if method == "orpo" and args.orpo_lambda is not None:
        overrides["orpo_lambda"] = args.orpo_lambda
    if method == "kto":
        if args.desirable_weight is not None:
            overrides["desirable_weight"] = args.desirable_weight
        if args.undesirable_weight is not None:
            overrides["undesirable_weight"] = args.undesirable_weight
    return overrides


def _cmd_train(args: argparse.Namespace) -> int:
    bench = _bench_from_args(args, steps=args.steps)
    overrides = _loss_overrides(args, args.method)
    trained = run_training(args.method, bench, **overrides)
    history = trained["history"]
    if not isinstance(history, list) or not history:
        raise RuntimeError("training produced no steps")
    if args.metrics_out:
        trainer = trained["trainer"]
        trainer.export_jsonl(args.metrics_out)
    if args.json:
        print(json.dumps(json_ready(history[-1]), sort_keys=True))
    else:
        for row in history:
            print(format_metrics_line(row))
        last = history[-1]
        print(
            f"done method={args.method} steps={len(history)} "
            f"final_loss={float(last['loss']):.6f} "
            f"final_margin={float(last['reward_margin']):.6f} "
            f"final_accuracy={float(last['preference_accuracy']):.4f}"
        )
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    bench = _bench_from_args(args, steps=args.steps)
    per_method = {method: _loss_overrides(args, method) for method in METHODS}
    # A beta override applies to every method; IPO / lambda / gamma only to theirs.
    if args.beta is not None:
        for method in METHODS:
            per_method[method]["beta"] = args.beta
    payload = compare_methods(bench, per_method=per_method)
    if args.out:
        dump_json(json_ready(payload), args.out)
    if args.json:
        print(json.dumps(json_ready(payload), indent=2, sort_keys=True))
    else:
        print(format_comparison(payload))
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    paired_error: Exception | None = None
    feedback_error: Exception | None = None
    examples: list[object]
    try:
        examples = list(load_preference_jsonl(args.data))
    except (OSError, ValueError) as exc:
        paired_error = exc
        examples = []
    if not examples:
        try:
            examples = list(load_feedback_jsonl(args.data))
        except (OSError, ValueError) as exc:
            feedback_error = exc
            examples = []
    if not examples:
        detail = paired_error or feedback_error
        raise ValueError(f"could not read preferences from {args.data}: {detail}")
    summary = score_examples(
        examples,  # type: ignore[arg-type]
        method=args.method,
        seed=args.seed,
        vocab_size=args.vocab_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        max_seq_len=args.max_seq_len,
        batch_size=args.batch_size,
        **_loss_overrides(args, args.method),
    )
    if args.json:
        print(json.dumps(json_ready(summary), indent=2, sort_keys=True))
        return 0
    hyper = summary["hyperparameters"]
    assert isinstance(hyper, dict)
    print(f"examples={summary['examples']} method={summary['method']} seed={summary['seed']}")
    print(f"reference={summary['reference']}")
    method = str(summary["method"])
    if method == "dpo":
        print(
            f"beta={hyper['beta']} loss_type={hyper['loss_type']} "
            f"label_smoothing={hyper['label_smoothing']}"
        )
    elif method == "orpo":
        print(f"lambda={hyper['lambda']}")
    elif method == "simpo":
        print(f"beta={hyper['beta']} gamma={hyper['gamma']}")
    else:
        print(
            f"beta={hyper['beta']} desirable_weight={hyper['desirable_weight']} "
            f"undesirable_weight={hyper['undesirable_weight']}"
        )
    for key in (
        "loss",
        "chosen_reward",
        "rejected_reward",
        "reward_margin",
        "preference_accuracy",
        "kl",
    ):
        value = summary[key]
        rendered = "n/a" if value is None else f"{float(value):.6f}"
        print(f"{key}={rendered}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="align-kit",
        description=(
            "Train and compare DPO, ORPO, SimPO, and KTO. "
            "The bundled task is a tiny causal Transformer on a synthetic polarity preference, "
            "small enough to run on CPU."
        ),
    )
    parser.add_argument("--version", action="version", version=f"align-kit {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train", help="train one method on the synthetic polarity task")
    train.add_argument("--method", required=True, choices=METHODS)
    _add_model_args(train, with_steps=True)
    _add_loss_args(train)
    train.add_argument(
        "--metrics-out", default=None, help="write per-step JSONL metrics to this path"
    )
    train.add_argument("--json", action="store_true", help="print the final step as JSON")
    train.set_defaults(func=_cmd_train)

    compare = subparsers.add_parser(
        "compare",
        help="train DPO, ORPO, SimPO, and KTO on the same seeded CPU task",
    )
    _add_model_args(compare, with_steps=True)
    _add_loss_args(compare)
    compare.add_argument("--out", default=None, help="write the full comparison payload as JSON")
    compare.add_argument("--json", action="store_true", help="print the comparison payload as JSON")
    compare.set_defaults(func=_cmd_compare)

    inspect = subparsers.add_parser(
        "inspect",
        help="score reward margin and preference accuracy on a JSONL preference file",
    )
    inspect.add_argument("--data", required=True, help="paired or unpaired JSONL file")
    inspect.add_argument("--method", default="dpo", choices=METHODS)
    _add_model_args(inspect, with_steps=False, batch_size_default=None)
    _add_loss_args(inspect)
    inspect.add_argument("--json", action="store_true", help="print the score as JSON")
    inspect.set_defaults(func=_cmd_inspect)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        return int(args.func(args))
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
