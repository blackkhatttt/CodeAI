"""Small decoder-only Transformer implemented directly with PyTorch."""
from dataclasses import asdict, dataclass
import math

import torch
from torch import nn


@dataclass
class ModelConfig:
    vocab_size: int = 259
    d_model: int = 192
    n_heads: int = 4
    n_layers: int = 4
    max_seq_len: int = 512
    dropout: float = 0.1

    def to_dict(self):
        return asdict(self)


class CausalSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        if config.d_model % config.n_heads != 0:
            raise ValueError("d_model debe ser divisible por n_heads")
        self.head_dim = config.d_model // config.n_heads
        self.n_heads = config.n_heads
        self.qkv = nn.Linear(config.d_model, config.d_model * 3)
        self.proj = nn.Linear(config.d_model, config.d_model)
        self.dropout = nn.Dropout(config.dropout)
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(config.max_seq_len, config.max_seq_len, dtype=torch.bool)),
        )

    def forward(self, x):
        batch, length, width = x.shape
        qkv = self.qkv(x).view(batch, length, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = [part.transpose(1, 2) for part in (q, k, v)]
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~self.mask[:length, :length], float("-inf"))
        weights = self.dropout(torch.softmax(scores, dim=-1))
        result = (weights @ v).transpose(1, 2).contiguous().view(batch, length, width)
        return self.dropout(self.proj(result))


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.d_model)
        self.attention = CausalSelfAttention(config)
        self.norm2 = nn.LayerNorm(config.d_model)
        self.mlp = nn.Sequential(
            nn.Linear(config.d_model, config.d_model * 4),
            nn.GELU(),
            nn.Linear(config.d_model * 4, config.d_model),
            nn.Dropout(config.dropout),
        )

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class CodeAINeuralCore(nn.Module):
    """Decoder-only Transformer with GPT-style small-weight initialization."""

    def __init__(self, config: ModelConfig | None = None):
        super().__init__()
        self.config = config or ModelConfig()
        self.token_embedding = nn.Embedding(self.config.vocab_size, self.config.d_model)
        self.position_embedding = nn.Embedding(self.config.max_seq_len, self.config.d_model)
        self.blocks = nn.Sequential(
            *[TransformerBlock(self.config) for _ in range(self.config.n_layers)]
        )
        self.final_norm = nn.LayerNorm(self.config.d_model)
        self.output = nn.Linear(self.config.d_model, self.config.vocab_size, bias=False)

        # PyTorch's default Embedding initialization has unit-scale variance.
        # That is too large for tied input/output embeddings and caused enormous
        # initial logits (the previous run started with loss > 120).
        self.apply(self._init_weights)

        # Scale residual projections to keep signal growth controlled with depth.
        residual_std = 0.02 / math.sqrt(2 * max(1, self.config.n_layers))
        for block in self.blocks:
            nn.init.normal_(block.attention.proj.weight, mean=0.0, std=residual_std)
            nn.init.normal_(block.mlp[2].weight, mean=0.0, std=residual_std)

        # Tie weights only after initialization so the shared matrix is initialized once.
        self.output.weight = self.token_embedding.weight
        with torch.no_grad():
            self.token_embedding.weight[0].zero_()  # PAD

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, token_ids, targets=None):
        _, length = token_ids.shape
        if length > self.config.max_seq_len:
            raise ValueError(
                f"Secuencia demasiado larga: {length} > {self.config.max_seq_len}"
            )
        positions = torch.arange(length, device=token_ids.device)
        x = self.token_embedding(token_ids) + self.position_embedding(positions)[None, :, :]
        logits = self.output(self.final_norm(self.blocks(x)))
        loss = None
        if targets is not None:
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )
        return logits, loss

    @torch.no_grad()
    def generate(self, token_ids, max_new_tokens=160, temperature=0.8, top_k=40):
        self.eval()
        for _ in range(max_new_tokens):
            context = token_ids[:, -self.config.max_seq_len:]
            logits, _ = self(context)
            logits = logits[:, -1, :] / max(temperature, 1e-4)
            if top_k > 0:
                values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < values[:, [-1]]] = float("-inf")
            next_token = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1)
            token_ids = torch.cat((token_ids, next_token), dim=1)
            if next_token.item() == 2:
                break
        return token_ids
