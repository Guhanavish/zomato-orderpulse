"""OrderPulseNet multi-input, multi-task PyTorch architecture (PRD Section 5.8)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field

from orderpulse.models.dataset import EMBEDDING_BASE_COLS

FIXED_EMBEDDING_DIMS: dict[str, int] = {
    "restaurant_id": 24,
    "zone_id": 12,
    "rider_id": 16,
}


def embedding_dim_for(col_name: str, cardinality: int) -> int:
    """Compute embedding width per PRD Section 5.8 rule of thumb.

    Uses fixed widths for high-cardinality entities (``restaurant_id=24``,
    ``zone_id=12``, ``rider_id=16``) and ``min(50, max(2, (k + 1) // 2))`` for others.

    Args:
        col_name: Base categorical column name.
        cardinality: Vocabulary size including index 0 (``<UNK>``).

    Returns:
        Positive integer embedding dimension.
    """
    if col_name in FIXED_EMBEDDING_DIMS:
        return FIXED_EMBEDDING_DIMS[col_name]
    return min(50, max(2, (cardinality + 1) // 2))


class OrderPulseNetConfig(BaseModel):
    """Serializable architecture configuration for ``OrderPulseNet``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    vocab_sizes: dict[str, int]
    cat_cols: tuple[str, ...] = EMBEDDING_BASE_COLS
    dense_dim: int = Field(default=32, ge=1)
    text_dim: int = Field(default=384, ge=1)
    text_proj_dim: int = Field(default=32, ge=1)
    hidden_dim_1: int = Field(default=256, ge=16)
    hidden_dim_2: int = Field(default=128, ge=16)
    dropout_1: float = Field(default=0.3, ge=0.0, lt=1.0)
    dropout_2: float = Field(default=0.2, ge=0.0, lt=1.0)
    use_text: bool = True
    use_embeddings: bool = True
    onehot_cap: int = Field(default=32, ge=4)


class OrderPulseNet(nn.Module):
    """Multi-input, two-head neural network predicting delay minutes and SLA-breach logit.

    Inputs:
        - ``cat_ids``: ``[B, n_cats]`` integer IDs (index 0 reserved for unknown IDs)
        - ``dense``: ``[B, 32]`` standardized dense features -> ``BatchNorm1d``
        - ``text_emb``: ``[B, 384]`` pre-computed MiniLM sentence embedding -> ``Linear(384, 32)``

    Shared Trunk:
        ``concat -> Linear(in, 256) -> BN -> ReLU -> Dropout(0.3)``
        ``-> Linear(256, 128) -> BN -> ReLU -> Dropout(0.2)``

    Heads:
        - ``head_reg``: ``Linear(128, 1)`` -> ``delay_min``
        - ``head_cls``: ``Linear(128, 1)`` -> ``breach_logit``
    """

    def __init__(self, config: OrderPulseNetConfig) -> None:
        """Build embedding tables, dense/text encoders, shared trunk, and task heads.

        Args:
            config: Validated ``OrderPulseNetConfig`` specification.
        """
        super().__init__()
        self.config = config
        self.cat_cols = config.cat_cols
        self.use_text = config.use_text
        self.use_embeddings = config.use_embeddings
        self.onehot_cap = config.onehot_cap

        self.vocab_limits: list[int] = []
        self.embeddings = nn.ModuleList()
        cat_out_dim = 0

        for col in self.cat_cols:
            vocab = max(2, int(config.vocab_sizes.get(col, 2)))
            self.vocab_limits.append(vocab)
            if self.use_embeddings:
                emb_dim = embedding_dim_for(col, vocab)
                self.embeddings.append(nn.Embedding(num_embeddings=vocab, embedding_dim=emb_dim))
                cat_out_dim += emb_dim
            else:
                cat_out_dim += min(vocab, self.onehot_cap)

        self.dense_bn = nn.BatchNorm1d(config.dense_dim)
        in_dim = cat_out_dim + config.dense_dim

        self.text_proj: nn.Linear | None = None
        if self.use_text:
            self.text_proj = nn.Linear(config.text_dim, config.text_proj_dim)
            in_dim += config.text_proj_dim

        self.trunk = nn.Sequential(
            nn.Linear(in_dim, config.hidden_dim_1),
            nn.BatchNorm1d(config.hidden_dim_1),
            nn.ReLU(),
            nn.Dropout(config.dropout_1),
            nn.Linear(config.hidden_dim_1, config.hidden_dim_2),
            nn.BatchNorm1d(config.hidden_dim_2),
            nn.ReLU(),
            nn.Dropout(config.dropout_2),
        )
        # Wide & Deep: direct linear shortcut from standardized dense features to
        # the regression head helps the network match tabular baselines while the
        # shared trunk learns nonlinear entity/text interactions.
        self.dense_skip = nn.Linear(config.dense_dim, 1)
        self.head_reg = nn.Linear(config.hidden_dim_2, 1)
        self.head_cls = nn.Linear(config.hidden_dim_2, 1)

    def forward(
        self,
        cat_ids: torch.Tensor,
        dense: torch.Tensor,
        text_emb: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run forward pass and return ``(delay_min_pred, breach_logit)``.

        Out-of-vocabulary or negative indices are mapped safely to index ``0`` (``<UNK>``).

        Args:
            cat_ids: Long tensor of shape ``[B, n_cats]``.
            dense: Float tensor of shape ``[B, dense_dim]``.
            text_emb: Float tensor of shape ``[B, text_dim]``.

        Returns:
            Tuple of 1D float tensors ``(delay_pred [B], breach_logit [B])``.
        """
        parts: list[torch.Tensor] = []

        if self.use_embeddings:
            for idx, (emb_layer, limit) in enumerate(
                zip(self.embeddings, self.vocab_limits, strict=True)
            ):
                col_ids = cat_ids[:, idx]
                safe_ids = torch.where((col_ids >= 0) & (col_ids < limit), col_ids, 0)
                parts.append(emb_layer(safe_ids))
        else:
            for idx, limit in enumerate(self.vocab_limits):
                width = min(limit, self.onehot_cap)
                col_ids = cat_ids[:, idx]
                safe_ids = torch.where(col_ids >= 0, col_ids % width, 0)
                parts.append(F.one_hot(safe_ids, num_classes=width).to(dtype=dense.dtype))

        parts.append(self.dense_bn(dense))

        if self.use_text and self.text_proj is not None:
            text_out: torch.Tensor = self.text_proj(text_emb)
            parts.append(text_out)

        fused = torch.cat(parts, dim=1)
        shared = self.trunk(fused)
        delay_pred = (self.head_reg(shared) + self.dense_skip(self.dense_bn(dense))).squeeze(-1)
        breach_logit = self.head_cls(shared).squeeze(-1)
        return delay_pred, breach_logit
