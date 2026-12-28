"""Paired and unpaired preference data, plus the synthetic polarity task."""

from __future__ import annotations

import json
import random
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

PAD_TOKEN = 0
BOS_TOKEN = 1
GOOD_TOKEN = 2
BAD_TOKEN = 3


def _as_tokens(seq: object, name: str) -> tuple[int, ...]:
    if isinstance(seq, torch.Tensor):
        seq = seq.detach().cpu().tolist()
    if isinstance(seq, (str, bytes)) or not isinstance(seq, (list, tuple)):
        raise TypeError(f"{name} must be a sequence of token ids")
    tokens: list[int] = []
    for item in seq:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"{name} contains a non-numeric token: {item!r}")
        if isinstance(item, float) and not item.is_integer():
            raise ValueError(f"{name} contains a non-integer token: {item!r}")
        token = int(item)
        if token < 0:
            raise ValueError(f"{name} contains a negative token id: {token}")
        tokens.append(token)
    return tuple(tokens)


@dataclass(frozen=True)
class PreferencePair:
    """One prompt with a chosen completion and a rejected completion.

    The prompt has to be non-empty: a causal model cannot score the token at
    position 0, so the prompt supplies the conditioning context for the first
    completion token.
    """

    prompt: tuple[int, ...]
    chosen: tuple[int, ...]
    rejected: tuple[int, ...]

    def __post_init__(self) -> None:
        prompt = _as_tokens(self.prompt, "prompt")
        chosen = _as_tokens(self.chosen, "chosen")
        rejected = _as_tokens(self.rejected, "rejected")
        if len(prompt) < 1:
            raise ValueError("prompt must contain at least one token")
        if len(chosen) < 1 or len(rejected) < 1:
            raise ValueError("chosen and rejected completions must be non-empty")
        object.__setattr__(self, "prompt", prompt)
        object.__setattr__(self, "chosen", chosen)
        object.__setattr__(self, "rejected", rejected)


@dataclass(frozen=True)
class FeedbackExample:
    """Unpaired binary feedback for KTO: one completion and a desirable bit."""

    prompt: tuple[int, ...]
    completion: tuple[int, ...]
    desirable: bool

    def __post_init__(self) -> None:
        prompt = _as_tokens(self.prompt, "prompt")
        completion = _as_tokens(self.completion, "completion")
        if len(prompt) < 1 or len(completion) < 1:
            raise ValueError("prompt and completion must be non-empty")
        if not isinstance(self.desirable, bool):
            raise TypeError("desirable must be a bool")
        object.__setattr__(self, "prompt", prompt)
        object.__setattr__(self, "completion", completion)


def pairs_to_feedback(pairs: Sequence[PreferencePair]) -> list[FeedbackExample]:
    """Expand each pair into a desirable chosen row and an undesirable rejected row."""
    rows: list[FeedbackExample] = []
    for pair in pairs:
        rows.append(FeedbackExample(pair.prompt, pair.chosen, True))
        rows.append(FeedbackExample(pair.prompt, pair.rejected, False))
    return rows


def generate_polarity_pairs(
    n_examples: int,
    *,
    seed: int = 0,
    prompt_len: int = 2,
    completion_len: int = 4,
    vocab_size: int = 32,
) -> list[PreferencePair]:
    """Deterministic preference task with a constant polarity label.

    Chosen completions are the token ``GOOD_TOKEN`` (2) repeated. Rejected
    completions are ``BAD_TOKEN`` (3) repeated. Prompts start with ``BOS_TOKEN``
    (1) and, when longer than one token, continue with ids drawn from
    ``[4, vocab_size)``. A tiny causal policy can fit this on CPU: every
    completion position should place mass on token 2 and away from token 3.

    The draw uses ``random.Random(seed)`` so it does not depend on the global
    NumPy or PyTorch RNG.
    """
    if type(n_examples) is not int or n_examples < 1:
        raise ValueError("n_examples must be a positive int")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative int")
    if prompt_len < 1 or completion_len < 1:
        raise ValueError("prompt_len and completion_len must be >= 1")
    if vocab_size < 4:
        raise ValueError("vocab_size must be >= 4")
    if prompt_len > 1 and vocab_size < 5:
        raise ValueError("vocab_size must be >= 5 when prompt_len > 1")
    rng = random.Random(seed)
    pairs: list[PreferencePair] = []
    for _ in range(n_examples):
        prompt = [BOS_TOKEN]
        prompt.extend(rng.randrange(4, vocab_size) for _ in range(prompt_len - 1))
        chosen = [GOOD_TOKEN] * completion_len
        rejected = [BAD_TOKEN] * completion_len
        pairs.append(PreferencePair(tuple(prompt), tuple(chosen), tuple(rejected)))
    return pairs


def _encode(prompt: Sequence[int], completion: Sequence[int]) -> tuple[list[int], list[int]]:
    ids = list(prompt) + list(completion)
    loss_mask = [0] * len(prompt) + [1] * len(completion)
    return ids, loss_mask


def _pad(
    rows: Sequence[tuple[list[int], list[int]]],
    pad_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    width = max(len(ids) for ids, _mask in rows)
    batch = len(rows)
    input_ids = torch.full((batch, width), pad_id, dtype=torch.long)
    loss_mask = torch.zeros((batch, width), dtype=torch.float32)
    attention_mask = torch.zeros((batch, width), dtype=torch.long)
    for index, (ids, mask) in enumerate(rows):
        length = len(ids)
        input_ids[index, :length] = torch.tensor(ids, dtype=torch.long)
        loss_mask[index, :length] = torch.tensor(mask, dtype=torch.float32)
        attention_mask[index, :length] = 1
    return input_ids, loss_mask, attention_mask


def collate_pairs(
    pairs: Sequence[PreferencePair],
    pad_id: int = PAD_TOKEN,
) -> dict[str, torch.Tensor]:
    """Right-pad a list of pairs into policy tensors.

    ``loss_mask`` is 1 on completion tokens only. ``attention_mask`` is 1 on
    real tokens and 0 on padding. Chosen and rejected rows keep their index
    alignment.
    """
    if len(pairs) < 1:
        raise ValueError("cannot collate an empty batch")
    chosen_rows = [_encode(pair.prompt, pair.chosen) for pair in pairs]
    rejected_rows = [_encode(pair.prompt, pair.rejected) for pair in pairs]
    chosen_ids, chosen_mask, chosen_attn = _pad(chosen_rows, pad_id)
    rejected_ids, rejected_mask, rejected_attn = _pad(rejected_rows, pad_id)
    return {
        "chosen_input_ids": chosen_ids,
        "chosen_loss_mask": chosen_mask,
        "chosen_attention_mask": chosen_attn,
        "rejected_input_ids": rejected_ids,
        "rejected_loss_mask": rejected_mask,
        "rejected_attention_mask": rejected_attn,
    }


def collate_feedback(
    examples: Sequence[FeedbackExample],
    pad_id: int = PAD_TOKEN,
) -> dict[str, torch.Tensor]:
    """Right-pad unpaired KTO feedback. ``desirable`` is a bool vector."""
    if len(examples) < 1:
        raise ValueError("cannot collate an empty batch")
    rows = [_encode(example.prompt, example.completion) for example in examples]
    input_ids, loss_mask, attention_mask = _pad(rows, pad_id)
    desirable = torch.tensor([example.desirable for example in examples], dtype=torch.bool)
    return {
        "input_ids": input_ids,
        "loss_mask": loss_mask,
        "attention_mask": attention_mask,
        "desirable": desirable,
    }


def iter_pair_batches(
    pairs: Sequence[PreferencePair],
    *,
    batch_size: int,
    num_steps: int,
    seed: int,
    pad_id: int = PAD_TOKEN,
) -> Iterator[dict[str, torch.Tensor]]:
    """Yield ``num_steps`` collated batches, reshuffling with ``random.Random(seed)``.

    A trailing partial batch is kept, so this still makes progress when
    ``len(pairs) < batch_size``. The generator is deterministic for a fixed
    dataset, seed, batch size, and step count.
    """
    if batch_size < 1 or num_steps < 1:
        raise ValueError("batch_size and num_steps must be >= 1")
    if len(pairs) < 1:
        raise ValueError("pairs must be non-empty")
    items = list(pairs)
    rng = random.Random(seed)
    produced = 0
    while produced < num_steps:
        order = list(range(len(items)))
        rng.shuffle(order)
        cursor = 0
        while cursor < len(order) and produced < num_steps:
            batch = [items[index] for index in order[cursor : cursor + batch_size]]
            yield collate_pairs(batch, pad_id=pad_id)
            produced += 1
            cursor += batch_size


def iter_feedback_batches(
    examples: Sequence[FeedbackExample],
    *,
    batch_size: int,
    num_steps: int,
    seed: int,
    pad_id: int = PAD_TOKEN,
) -> Iterator[dict[str, torch.Tensor]]:
    """Same schedule as :func:`iter_pair_batches` for unpaired KTO rows."""
    if batch_size < 1 or num_steps < 1:
        raise ValueError("batch_size and num_steps must be >= 1")
    if len(examples) < 1:
        raise ValueError("examples must be non-empty")
    items = list(examples)
    rng = random.Random(seed)
    produced = 0
    while produced < num_steps:
        order = list(range(len(items)))
        rng.shuffle(order)
        cursor = 0
        while cursor < len(order) and produced < num_steps:
            batch = [items[index] for index in order[cursor : cursor + batch_size]]
            yield collate_feedback(batch, pad_id=pad_id)
            produced += 1
            cursor += batch_size


def iter_ordered_batches(
    examples: Sequence[PreferencePair | FeedbackExample],
    *,
    batch_size: int,
    pad_id: int = PAD_TOKEN,
) -> Iterator[dict[str, torch.Tensor]]:
    """Collate ``examples`` in file order. Used by ``inspect`` so scores do not shuffle."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if len(examples) < 1:
        raise ValueError("examples must be non-empty")
    first = examples[0]
    if isinstance(first, PreferencePair):
        collate = collate_pairs
    elif isinstance(first, FeedbackExample):
        collate = collate_feedback
    else:
        raise TypeError("examples must be PreferencePair or FeedbackExample rows")
    for start in range(0, len(examples), batch_size):
        chunk = examples[start : start + batch_size]
        if any(type(row) is not type(first) for row in chunk):
            raise TypeError("cannot mix paired and unpaired rows in one dataset")
        yield collate(chunk, pad_id=pad_id)


def write_preference_jsonl(path: str | Path, pairs: Sequence[PreferencePair]) -> None:
    """Write paired preferences as JSONL with ``prompt``, ``chosen``, and ``rejected``."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        for pair in pairs:
            row = {
                "prompt": list(pair.prompt),
                "chosen": list(pair.chosen),
                "rejected": list(pair.rejected),
            }
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")


def write_feedback_jsonl(path: str | Path, examples: Sequence[FeedbackExample]) -> None:
    """Write unpaired KTO feedback as JSONL."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        for example in examples:
            row = {
                "prompt": list(example.prompt),
                "completion": list(example.completion),
                "desirable": example.desirable,
            }
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")


def _load_rows(path: str | Path) -> list[tuple[int, dict[str, object]]]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"no such file: {source}")
    rows: list[tuple[int, dict[str, object]]] = []
    with source.open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, start=1):
            text = raw.strip()
            if not text:
                continue
            try:
                payload = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{source}:{line_number}: invalid JSON ({exc.msg})") from exc
            if not isinstance(payload, dict):
                raise ValueError(f"{source}:{line_number}: expected a JSON object")
            rows.append((line_number, payload))
    if not rows:
        raise ValueError(f"{source}: file has no examples")
    return rows


def load_preference_jsonl(path: str | Path) -> list[PreferencePair]:
    """Load paired JSONL. Each object needs ``prompt``, ``chosen``, and ``rejected``."""
    source = Path(path)
    loaded: list[PreferencePair] = []
    for line_number, payload in _load_rows(source):
        if "completion" in payload or "desirable" in payload:
            raise ValueError(
                f"{source}:{line_number}: unpaired feedback belongs in load_feedback_jsonl"
            )
        try:
            loaded.append(
                PreferencePair(
                    _as_tokens(payload["prompt"], "prompt"),
                    _as_tokens(payload["chosen"], "chosen"),
                    _as_tokens(payload["rejected"], "rejected"),
                )
            )
        except KeyError as exc:
            raise ValueError(f"{source}:{line_number}: missing key {exc}") from exc
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{source}:{line_number}: {exc}") from exc
    return loaded


def load_feedback_jsonl(path: str | Path) -> list[FeedbackExample]:
    """Load unpaired JSONL. Each object needs ``prompt``, ``completion``, and ``desirable``."""
    source = Path(path)
    loaded: list[FeedbackExample] = []
    for line_number, payload in _load_rows(source):
        try:
            desirable = payload["desirable"]
            if isinstance(desirable, bool):
                flag = desirable
            elif desirable in (0, 1):
                flag = bool(desirable)
            else:
                raise ValueError("desirable must be a bool or 0/1")
            loaded.append(
                FeedbackExample(
                    _as_tokens(payload["prompt"], "prompt"),
                    _as_tokens(payload["completion"], "completion"),
                    flag,
                )
            )
        except KeyError as exc:
            raise ValueError(f"{source}:{line_number}: missing key {exc}") from exc
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{source}:{line_number}: {exc}") from exc
    return loaded
