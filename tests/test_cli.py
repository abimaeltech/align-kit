"""CLI smoke tests for help, train, compare, and inspect."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from align_kit.data import generate_polarity_pairs, write_preference_jsonl

ROOT = Path(__file__).resolve().parents[1]


def _env() -> dict[str, str]:
    env = os.environ.copy()
    src = str(ROOT / "src")
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    local_bin = str(Path.home() / ".local" / "bin")
    env["PATH"] = local_bin + os.pathsep + env.get("PATH", "")
    return env


def _run(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        check=False,
        capture_output=True,
        text=True,
        env=_env(),
        cwd=ROOT,
    )


def _tiny_train_args() -> list[str]:
    return [
        "--steps",
        "2",
        "--batch-size",
        "4",
        "--n-examples",
        "8",
        "--d-model",
        "32",
        "--n-layers",
        "1",
        "--n-heads",
        "4",
        "--max-seq-len",
        "32",
    ]


def test_module_and_console_help() -> None:
    module = _run([sys.executable, "-m", "align_kit", "--help"])
    assert module.returncode == 0, module.stderr
    assert "train" in module.stdout
    assert "compare" in module.stdout
    assert "inspect" in module.stdout

    script = _run(["align-kit", "--help"])
    assert script.returncode == 0, script.stderr
    assert "dpo" in script.stdout or "DPO" in script.stdout

    train_help = _run(["align-kit", "train", "--help"])
    assert train_help.returncode == 0, train_help.stderr
    assert "--method" in train_help.stdout


def test_train_dpo_json_and_metrics_file(tmp_path: Path) -> None:
    metrics = tmp_path / "metrics.jsonl"
    result = _run(
        [
            "align-kit",
            "train",
            "--method",
            "dpo",
            "--json",
            "--metrics-out",
            str(metrics),
            *_tiny_train_args(),
        ]
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["method"] == "dpo"
    assert payload["step"] == 1
    assert payload["loss"] < 1.0
    assert payload["grad_norm"] > 0.0
    lines = metrics.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert abs(first["loss"] - 0.693147) < 1e-5
    assert first["kl"] == 0.0


def test_compare_json_contains_all_methods() -> None:
    result = _run(["align-kit", "compare", "--json", *_tiny_train_args()])
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    methods = [row["method"] for row in payload["results"]]
    assert methods == ["dpo", "orpo", "simpo", "kto"]
    for row in payload["results"]:
        assert len(row["history"]) == 2
        assert row["history"][-1]["preference_accuracy"] >= 0.0


def test_inspect_scores_a_jsonl_file(tmp_path: Path) -> None:
    path = tmp_path / "prefs.jsonl"
    write_preference_jsonl(path, generate_polarity_pairs(5, seed=0, completion_len=3))
    result = _run(
        [
            "align-kit",
            "inspect",
            "--data",
            str(path),
            "--method",
            "dpo",
            "--json",
            "--d-model",
            "32",
            "--n-layers",
            "1",
            "--n-heads",
            "4",
            "--max-seq-len",
            "32",
        ]
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["examples"] == 5
    assert abs(payload["loss"] - 0.693147) < 1e-5
    assert payload["reward_margin"] == 0.0
    assert payload["preference_accuracy"] == 0.0
    assert payload["kl"] == 0.0


def test_cli_rejects_bad_method_and_ipo_smoothing() -> None:
    bad = _run(["align-kit", "train", "--method", "ppo", *_tiny_train_args()])
    assert bad.returncode != 0

    conflict = _run(
        [
            "align-kit",
            "train",
            "--method",
            "dpo",
            "--ipo",
            "--label-smoothing",
            "0.1",
            *_tiny_train_args(),
        ]
    )
    assert conflict.returncode == 2
    assert "label smoothing" in conflict.stderr.lower() or "IPO" in conflict.stderr
