"""Text tables and JSON helpers for the CLI."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path


def format_table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    """Left-align a plain-text table. Numeric columns are preformatted by the caller."""
    rendered = [[str(cell) for cell in row] for row in rows]
    widths = [len(header) for header in headers]
    for row in rendered:
        if len(row) != len(headers):
            raise ValueError("row width does not match headers")
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))

    def _format(cells: Sequence[str]) -> str:
        return "  ".join(cell.ljust(widths[index]) for index, cell in enumerate(cells))

    lines = [_format(list(headers)), _format(["-" * width for width in widths])]
    lines.extend(_format(row) for row in rendered)
    return "\n".join(lines)


def dump_json(payload: object, path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def format_metrics_line(row: Mapping[str, object]) -> str:
    """One training-step line. Missing rewards render as ``n/a``."""

    def _num(key: str, digits: int) -> str:
        value = row.get(key)
        if value is None:
            return "n/a"
        return f"{float(value):.{digits}f}"

    return (
        f"step={row['step']} method={row['method']} "
        f"loss={_num('loss', 6)} "
        f"chosen_reward={_num('chosen_reward', 6)} "
        f"rejected_reward={_num('rejected_reward', 6)} "
        f"margin={_num('reward_margin', 6)} "
        f"acc={_num('preference_accuracy', 4)} "
        f"kl={_num('kl', 6)} "
        f"grad_norm={_num('grad_norm', 6)}"
    )


def _method_hyper_line(method: str, hyper: Mapping[str, object]) -> str:
    if method == "dpo":
        return (
            f"dpo: beta={hyper['beta']} loss_type={hyper['loss_type']} "
            f"label_smoothing={hyper['label_smoothing']}"
        )
    if method == "orpo":
        return f"orpo: lambda={hyper['lambda']}"
    if method == "simpo":
        return f"simpo: beta={hyper['beta']} gamma={hyper['gamma']}"
    if method == "kto":
        return (
            f"kto: beta={hyper['beta']} desirable_weight={hyper['desirable_weight']} "
            f"undesirable_weight={hyper['undesirable_weight']}"
        )
    return f"{method}: beta={hyper['beta']}"


def format_comparison(payload: Mapping[str, object]) -> str:
    """Header plus a start/end table for :func:`align_kit.benchmark.compare_methods`."""
    benchmark = payload["benchmark"]
    if not isinstance(benchmark, Mapping):
        raise TypeError("payload['benchmark'] must be a mapping")
    results = payload["results"]
    if not isinstance(results, Sequence):
        raise TypeError("payload['results'] must be a sequence")
    lines = [
        (
            f"task={payload.get('task', 'polarity')} seed={benchmark['seed']} "
            f"steps={benchmark['steps']} batch_size={benchmark['batch_size']} "
            f"lr={benchmark['lr']} examples={benchmark['n_examples']} "
            f"prompt_len={benchmark['prompt_len']} completion_len={benchmark['completion_len']}"
        ),
        (
            f"model d_model={benchmark['d_model']} n_layers={benchmark['n_layers']} "
            f"n_heads={benchmark['n_heads']} vocab_size={benchmark['vocab_size']}"
        ),
    ]
    for result in results:
        if not isinstance(result, Mapping):
            raise TypeError("each result must be a mapping")
        hyper = result["hyperparameters"]
        if not isinstance(hyper, Mapping):
            raise TypeError("hyperparameters must be a mapping")
        lines.append(_method_hyper_line(str(result["method"]), hyper))
    headers = [
        "method",
        "loss_start",
        "loss_end",
        "margin_start",
        "margin_end",
        "acc_start",
        "acc_end",
        "kl_end",
    ]
    table_rows: list[list[object]] = []
    for result in results:
        if not isinstance(result, Mapping):
            continue
        history = result["history"]
        if not isinstance(history, Sequence) or len(history) < 1:
            raise ValueError(f"{result.get('method')} has an empty history")
        first = history[0]
        last = history[-1]
        if not isinstance(first, Mapping) or not isinstance(last, Mapping):
            raise TypeError("history rows must be mappings")
        table_rows.append(
            [
                result["method"],
                f"{float(first['loss']):.6f}",
                f"{float(last['loss']):.6f}",
                f"{float(first['reward_margin']):.6f}",
                f"{float(last['reward_margin']):.6f}",
                f"{float(first['preference_accuracy']):.4f}",
                f"{float(last['preference_accuracy']):.4f}",
                f"{float(last['kl']):.6f}",
            ]
        )
    lines.append(format_table(headers, table_rows))
    return "\n".join(lines)


def json_ready(value: object) -> object:
    """Convert a metrics mapping into JSON-safe objects."""
    if isinstance(value, Mapping):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise TypeError(f"cannot serialize {type(value).__name__}")
