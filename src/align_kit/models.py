"""Compact causal Transformer used as the trainable policy."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from align_kit.seeding import seed_everything


@dataclass(frozen=True)
class PolicyConfig:
    """Architecture of :class:`CausalTransformer`.

    Dropout defaults to 0 so a frozen eval-mode reference copy matches the
    policy bitwise at initialization. Nonzero dropout is supported, but then
    the train-mode policy and the eval-mode reference differ even at step 0.
    """

    vocab_size: int = 32
    d_model: int = 64
    n_layers: int = 2
    n_heads: int = 4
    max_seq_len: int = 128
    dropout: float = 0.0
    seed: int = 0

    def __post_init__(self) -> None:
        if self.vocab_size < 2:
            raise ValueError("vocab_size must be >= 2")
        if self.d_model < 1:
            raise ValueError("d_model must be >= 1")
        if self.n_layers < 1:
            raise ValueError("n_layers must be >= 1")
        if self.n_heads < 1 or self.d_model % self.n_heads != 0:
            raise ValueError("n_heads must be >= 1 and divide d_model")
        if self.max_seq_len < 2:
            raise ValueError("max_seq_len must be >= 2")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a non-negative int")


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention with a causal mask and optional key padding."""

    def __init__(self, config: PolicyConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.d_head = config.d_model // config.n_heads
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model)
        self.proj = nn.Linear(config.d_model, config.d_model)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, seq_len, channels = x.shape
        qkv = self.qkv(x).view(batch, seq_len, 3, self.n_heads, self.d_head)
        query, key, value = qkv.unbind(dim=2)
        query = query.permute(0, 2, 1, 3)
        key = key.permute(0, 2, 1, 3)
        value = value.permute(0, 2, 1, 3)

        scale = self.d_head**-0.5
        scores = (query * scale) @ key.transpose(-2, -1)
        causal = torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool).triu(1)
        # -inf so a fully masked row softmaxes to NaN and is then zeroed,
        # instead of collapsing to a uniform distribution over the keys.
        scores = scores.masked_fill(causal, float("-inf"))
        if attention_mask is not None:
            # True marks a real token. Masked keys cannot be attended to.
            key_keep = attention_mask[:, None, None, :].to(dtype=torch.bool)
            scores = scores.masked_fill(~key_keep, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        weights = torch.nan_to_num(weights, nan=0.0)
        mixed = weights @ value
        mixed = mixed.permute(0, 2, 1, 3).contiguous().view(batch, seq_len, channels)
        return self.proj(mixed)


class MLP(nn.Module):
    def __init__(self, config: PolicyConfig) -> None:
        super().__init__()
        hidden = 4 * config.d_model
        self.fc_in = nn.Linear(config.d_model, hidden)
        self.fc_out = nn.Linear(hidden, config.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc_out(torch.nn.functional.gelu(self.fc_in(x)))


class Block(nn.Module):
    def __init__(self, config: PolicyConfig) -> None:
        super().__init__()
        self.ln_attn = nn.LayerNorm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.ln_mlp = nn.LayerNorm(config.d_model)
        self.mlp = MLP(config)
        self.drop = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.drop(self.attn(self.ln_attn(x), attention_mask=attention_mask))
        x = x + self.drop(self.mlp(self.ln_mlp(x)))
        return x


class CausalTransformer(nn.Module):
    """Decoder-only Transformer that maps token ids to next-token logits.

    ``forward`` returns logits of shape ``[batch, seq, vocab]``. Logit index
    ``t`` is the distribution of the token at position ``t + 1``.
    """

    def __init__(self, config: PolicyConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else PolicyConfig()
        cfg = self.config
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.reset_parameters(cfg.seed)

    def reset_parameters(self, seed: int) -> None:
        """Reinitialize every weight from a local generator keyed by ``seed``."""
        generator = torch.Generator()
        generator.manual_seed(seed)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02, generator=generator)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02, generator=generator)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if input_ids.ndim != 2 or input_ids.dtype != torch.long:
            raise ValueError("input_ids must be a LongTensor of shape [batch, seq]")
        batch, seq_len = input_ids.shape
        if seq_len > self.config.max_seq_len:
            raise ValueError(
                f"sequence length {seq_len} exceeds max_seq_len {self.config.max_seq_len}"
            )
        if seq_len > 0 and (
            int(input_ids.min()) < 0 or int(input_ids.max()) >= self.config.vocab_size
        ):
            raise ValueError(f"token id out of range for vocab_size={self.config.vocab_size}")
        if attention_mask is not None and attention_mask.shape != input_ids.shape:
            raise ValueError("attention_mask must match input_ids shape")

        positions = torch.arange(seq_len, device=input_ids.device)
        hidden = self.tok_emb(input_ids) + self.pos_emb(positions).unsqueeze(0)
        if attention_mask is not None:
            keep = attention_mask.to(device=hidden.device)
            hidden = hidden * keep.to(dtype=hidden.dtype).unsqueeze(-1)
        for block in self.blocks:
            hidden = block(hidden, attention_mask=attention_mask)
        hidden = self.ln_f(hidden)
        return self.lm_head(hidden)


def build_policy(
    seed: int = 0,
    *,
    vocab_size: int = 32,
    d_model: int = 64,
    n_layers: int = 2,
    n_heads: int = 4,
    max_seq_len: int = 128,
    dropout: float = 0.0,
) -> CausalTransformer:
    """Build a seeded causal policy and seed the global RNGs to match."""
    seed_everything(seed)
    config = PolicyConfig(
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        max_seq_len=max_seq_len,
        dropout=dropout,
        seed=seed,
    )
    return CausalTransformer(config)
