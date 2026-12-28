# align-kit

`align-kit` is a small PyTorch library for the four preference objectives that sit after supervised fine-tuning: **DPO**, **ORPO**, **SimPO**, and **KTO**. Each loss is a direct transcription of the paper, the policy is a causal Transformer you can train on a CPU, and every step records the quantities that show whether the preference was learned: chosen and rejected rewards, reward margin, preference accuracy, and the exact token-level KL between the policy and a frozen reference.

The library scores token-id sequences. Bring any tokenizer; the math tests stay exact because there is no hidden detokenization step.

## Architecture

```mermaid
flowchart LR
  subgraph inputs [Inputs]
    JSONL[JSONL preferences]
    Synth[Synthetic polarity task]
  end
  subgraph policies [Policies]
    Policy[CausalTransformer]
    Ref[FrozenReference]
  end
  JSONL --> Collate[Pair and feedback collate]
  Synth --> Collate
  Collate --> Trainer[AlignmentTrainer]
  Policy --> Trainer
  Ref --> Trainer
  Trainer --> Logps[sequence_logprobs and token KL]
  Logps --> DPO[DPO / IPO]
  Logps --> ORPO[ORPO]
  Logps --> SimPO[SimPO]
  Logps --> KTO[KTO]
  Trainer --> Metrics[JSONL step telemetry]
  CLI[align-kit CLI] --> Trainer
```

| Module | Role |
| --- | --- |
| `logprobs.py` | Masked sequence log-probabilities and token-level `KL(π_θ ‖ π_ref)` |
| `losses.py` | DPO, IPO, ORPO, SimPO, and paired or unpaired KTO |
| `models.py` | Compact causal Transformer with a local init generator |
| `reference.py` | Frozen eval-mode copy of the policy |
| `data.py` | Polarity benchmark, collation, JSONL |
| `trainer.py` | Optimizer step, gradient clipping, telemetry, JSONL export |
| `cli.py` | `train`, `compare`, `inspect` |

## Mathematical overview

A causal policy emits logits whose index `t` predicts token `t + 1`. A loss mask is `1` on completion tokens and `0` on the prompt and on padding. Position `0` is never scored, so every prompt is non-empty and supplies the context for the first completion token.

\[
\log \pi(y \mid x) = \sum_t m_t \log \pi(x_t \mid x_{<t})
\]

Length normalization divides that sum by \(\sum_t m_t\). DPO and KTO use the sum. ORPO and SimPO use the average, because their rewards are defined on a per-token probability.

**DPO** (Rafailov et al., 2023). With \(\Delta = \log\frac{\pi_\theta(y_w)}{\pi_{\mathrm{ref}}(y_w)} - \log\frac{\pi_\theta(y_l)}{\pi_{\mathrm{ref}}(y_l)}\) and optional label smoothing \(\alpha\),

\[
\mathcal{L}_{\mathrm{DPO}} = -(1-\alpha)\log\sigma(\beta\Delta) - \alpha\log\sigma(-\beta\Delta).
\]

The IPO variant (Azar et al., 2023) replaces that logistic with the squared residual \(\bigl(\Delta - 1/(2\beta)\bigr)^2\). Implicit rewards are \(\beta\log(\pi_\theta/\pi_{\mathrm{ref}})\). When the policy equals the reference, \(\Delta = 0\) and the sigmoid loss is exactly \(\log 2\).

**ORPO** (Hong et al., 2024) is reference-free. Let \(p(y) = \exp(\mathrm{avg}\log\pi(y))\) and \(\mathrm{odds}(y) = p(y)/(1-p(y))\). With \(\lambda = 0\) the loss is chosen-only SFT:

\[
\mathcal{L}_{\mathrm{ORPO}} = -\mathrm{avg}\log\pi(y_w) + \lambda\bigl(-\log\sigma(\log\mathrm{OR}(y_w, y_l))\bigr).
\]

**SimPO** (Meng et al., 2024) is also reference-free. The reward is \(r(y) = \beta\cdot\mathrm{avg}\log\pi(y)\), and \(\gamma\) is a target margin in that reward space:

\[
\mathcal{L}_{\mathrm{SimPO}} = -\log\sigma\bigl(r(y_w) - r(y_l) - \gamma\bigr).
\]

**KTO** (Ethayarajh et al., 2024) uses unpaired binary feedback. The implicit reward is \(r = \log\pi_\theta(y\mid x) - \log\pi_{\mathrm{ref}}(y\mid x)\). The prospect-theory baseline \(z_0 = \max(0, \overline{r})\) is detached from the graph. Desirable completions use \(1 - \sigma(\beta(r - z_0))\); undesirable completions use \(1 - \sigma(\beta(z_0 - r))\). Class weights \(\lambda_D\) and \(\lambda_U\) scale those terms. At a matching reference, every log-ratio is 0, \(z_0 = 0\), and the loss is \(1/2\).

The logged KL is the mean, over completion positions, of the full-vocabulary divergence

\[
\mathrm{KL}\bigl(\pi_\theta(\cdot\mid x_{<t}) \,\|\, \pi_{\mathrm{ref}}(\cdot\mid x_{<t})\bigr) = \sum_v \pi_\theta(v\mid x_{<t})\log\frac{\pi_\theta(v\mid x_{<t})}{\pi_{\mathrm{ref}}(v\mid x_{<t})}.
\]

ORPO and SimPO do not read the reference inside the loss. The trainer still reports this KL against the frozen initialization so the four runs stay comparable. Preference accuracy counts a pair only when the chosen reward is strictly larger than the rejected reward.

## Install

Python 3.11 or newer.

```bash
pip install -e ".[dev]"
```

## CLI

The default run is a 2-layer, width-64 causal Transformer on 64 synthetic polarity pairs. Chosen completions repeat token `2`; rejected completions repeat token `3`. The task is separable on purpose, so a CPU run finishes in seconds and a correct implementation drives preference accuracy to 1.

```bash
align-kit --help
align-kit train --method dpo
align-kit train --method dpo --ipo
align-kit train --method orpo --lambda 0.5
align-kit train --method simpo --beta 2 --gamma 0.1
align-kit train --method kto --metrics-out metrics.jsonl
align-kit compare
align-kit inspect --data prefs.jsonl --method simpo
```

`train --method` accepts `dpo`, `orpo`, `simpo`, and `kto`. `compare` trains all four from the same seed, the same polarity pairs, and the same batch order, then prints a table. `inspect` scores reward margin and preference accuracy on a JSONL file. Paired rows use `prompt`, `chosen`, and `rejected`. Unpaired KTO rows use `prompt`, `completion`, and `desirable`.

### Captured CPU run

The numbers below are the stdout of the commands above on this repository, seed `0`, default hyperparameters. DPO step 0 is the identity check: loss \(\log 2 \approx 0.693147\), rewards and KL at 0.

```text
step=0 method=dpo loss=0.693147 chosen_reward=0.000000 rejected_reward=0.000000 margin=0.000000 acc=0.0000 kl=0.000000 grad_norm=22.861280
step=1 method=dpo loss=0.034948 chosen_reward=1.620645 rejected_reward=-1.718649 margin=3.339294 acc=1.0000 kl=0.037789 grad_norm=0.849177
...
step=11 method=dpo loss=0.000013 chosen_reward=4.737360 rejected_reward=-6.502893 margin=11.240253 acc=1.0000 kl=0.436037 grad_norm=0.000256
done method=dpo steps=12 final_loss=0.000013 final_margin=11.240253 final_accuracy=1.0000
```

`align-kit compare` on the same seed:

```text
task=polarity seed=0 steps=12 batch_size=8 lr=0.005 examples=64 prompt_len=2 completion_len=4
model d_model=64 n_layers=2 n_heads=4 vocab_size=32
dpo: beta=0.5 loss_type=sigmoid label_smoothing=0.0
orpo: lambda=0.5
simpo: beta=2.0 gamma=0.1
kto: beta=0.5 desirable_weight=1.0 undesirable_weight=1.0
method  loss_start  loss_end  margin_start  margin_end  acc_start  acc_end  kl_end
------  ----------  --------  ------------  ----------  ---------  -------  --------
dpo     0.693147    0.000013  0.000000      11.240253   0.0000     1.0000   0.436037
orpo    3.743775    0.025236  0.165843      9.892731    1.0000     1.0000   2.893593
simpo   0.590102    0.000012  0.321755      11.463770   1.0000     1.0000   0.412528
kto     0.500000    0.001312  0.000000      13.550849   0.0000     1.0000   1.171765
```

Loss scales differ by construction: DPO and KTO start at \(\log 2\) and \(1/2\) because the reference matches the policy, while ORPO's loss includes the chosen negative log-likelihood. Compare methods by margin, accuracy, and KL. After 12 steps every method ranks the chosen completion above the rejected one on this task. ORPO keeps a larger KL to the initialization because its SFT term also raises the chosen likelihood.

`align-kit inspect --data prefs.jsonl --method simpo` on eight polarity pairs, scored by a fresh seed-0 policy:

```text
examples=8 method=simpo seed=0
reference=frozen copy of the seeded policy
beta=2.0 gamma=0.1
loss=0.547880
chosen_reward=-6.877921
rejected_reward=-7.295118
reward_margin=0.417197
preference_accuracy=1.000000
kl=0.000000
```

## Python API

```python
from align_kit import (
    AlignmentTrainer,
    TrainConfig,
    build_policy,
    generate_polarity_pairs,
    iter_pair_batches,
)

pairs = generate_polarity_pairs(32, seed=0)
policy = build_policy(seed=0, d_model=32, n_layers=1, n_heads=4, vocab_size=32)
trainer = AlignmentTrainer(
    policy,
    TrainConfig(method="dpo", beta=0.5, lr=1e-2, seed=0),
)
history = trainer.train(iter_pair_batches(pairs, batch_size=8, num_steps=12, seed=0))
print(history[0]["loss"], history[-1]["reward_margin"], history[-1]["preference_accuracy"])
# 0.6931471824645996 10.354822158813477 1.0
```

The loss functions take log-probabilities directly, which is the shortest way to check a formula:

```python
import math
import torch
from align_kit import dpo_loss

zeros = torch.zeros(4)
out = dpo_loss(zeros, zeros, zeros, zeros, beta=0.5)
assert math.isclose(float(out.loss), math.log(2.0), abs_tol=1e-6)
```

DPO and KTO expect summed sequence log-probabilities. ORPO and SimPO expect length-normalized averages. `sequence_logprobs(..., length_normalize=True)` produces the average.

## Verification

```bash
pytest -q
ruff check .
ruff format --check .
```

The suite checks hand-computed log-probabilities and KL values, mask alignment, closed-form losses, gradient signs, the detached KTO baseline, reference-free versus reference-based behavior, frozen reference weights, seeded determinism, CPU convergence of all four methods, and the CLI.

## Project structure

```text
align-kit/
  LICENSE
  README.md
  pyproject.toml
  src/align_kit/
    __init__.py
    __main__.py
    benchmark.py
    cli.py
    data.py
    logprobs.py
    losses.py
    models.py
    reference.py
    reporting.py
    seeding.py
    trainer.py
    version.py
  tests/
    test_cli.py
    test_data.py
    test_logprobs.py
    test_losses.py
    test_model.py
    test_trainer.py
```

## License

MIT. See [LICENSE](LICENSE). Copyright (c) 2026 Abimael Silva.
