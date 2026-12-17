"""Entity-transformer policy/value model for the Slay the Spire PPO agent.

Each row of each encoded observation table becomes one token. The tokens of all
tables are concatenated in ``Featurizer.tables`` order (matching the token
offsets compiled by the featurizer), a learnable ``[CLS]`` token is prepended,
and a pre-norm Transformer encoder contextualizes the sequence. The policy head
scores every action slot from ``[CLS, source entity, target entity, verb]``;
the value head reads the ``[CLS]`` output.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from ppo_lab.featurize import Featurizer, TableFeatureSpec, TokenBatch


@dataclass(frozen=True)
class ModelConfig:
    d_model: int = 128
    n_layers: int = 2
    n_heads: int = 4
    ff: int = 256
    dropout: float = 0.0
    id_embed: int = 32
    num_hidden: int = 64
    verb_embed: int = 32
    head_hidden: int = 128


class _TableEncoder(nn.Module):
    """Embed one observation table's rows as ``d_model``-dimensional tokens."""

    def __init__(self, table: TableFeatureSpec, cfg: ModelConfig):
        super().__init__()
        self.id_embeddings = nn.ModuleList(
            nn.Embedding(int(column.size), cfg.id_embed)
            for column in table.id_columns
        )
        self.num_features = len(table.num_columns)
        self.num_proj = (
            nn.Sequential(nn.Linear(self.num_features, cfg.num_hidden), nn.ReLU())
            if self.num_features
            else None
        )
        in_features = cfg.id_embed * len(table.id_columns) + (
            cfg.num_hidden if self.num_features else 0
        )
        self.proj = nn.Linear(in_features, cfg.d_model)

    def forward(self, ids: torch.Tensor, nums: torch.Tensor) -> torch.Tensor:
        parts = [
            embedding(ids[..., index])
            for index, embedding in enumerate(self.id_embeddings)
        ]
        if self.num_proj is not None:
            parts.append(self.num_proj(nums))
        if parts:
            features = torch.cat(parts, dim=-1)
        else:
            features = ids.new_zeros((*ids.shape[:-1], 0), dtype=torch.float32)
        return self.proj(features)


class PolicyValue(nn.Module):
    """Masked 256-slot policy logits and a scalar state-value estimate."""

    def __init__(self, featurizer: Featurizer, cfg: ModelConfig = ModelConfig()):
        super().__init__()
        self.cfg = cfg
        self.table_names = tuple(table.name for table in featurizer.tables)
        self.table_encoders = nn.ModuleList(
            _TableEncoder(table, cfg) for table in featurizer.tables
        )
        self.table_embedding = nn.Embedding(len(self.table_names), cfg.d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, cfg.d_model))

        layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.ff,
            dropout=cfg.dropout,
            activation="relu",
            norm_first=True,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer, cfg.n_layers, enable_nested_tensor=False
        )

        action_spec = featurizer.action_spec
        self.register_buffer(
            "src_token", torch.tensor(action_spec.src_token, dtype=torch.long)
        )
        self.register_buffer(
            "tgt_token", torch.tensor(action_spec.tgt_token, dtype=torch.long)
        )
        self.register_buffer(
            "verb", torch.tensor(action_spec.verb, dtype=torch.long)
        )

        self.verb_embedding = nn.Embedding(9, cfg.verb_embed)
        self.action_head = nn.Sequential(
            nn.Linear(3 * cfg.d_model + cfg.verb_embed, cfg.head_hidden),
            nn.ReLU(),
            nn.Linear(cfg.head_hidden, 1),
        )
        self.value_head = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.head_hidden),
            nn.ReLU(),
            nn.Linear(cfg.head_hidden, 1),
        )

    @staticmethod
    def _gather_entity(hidden: torch.Tensor, token: torch.Tensor) -> torch.Tensor:
        """Gather ``hidden[:, token]``; a ``-1`` token pointer yields zeros."""
        gathered = hidden.index_select(1, token.clamp(min=0))
        exists = (token >= 0).to(gathered.dtype)
        return gathered * exists.unsqueeze(0).unsqueeze(-1)

    def forward(
        self, batch: TokenBatch, action_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tokens: list[torch.Tensor] = []
        valids: list[torch.Tensor] = []
        for index, (name, encoder) in enumerate(
            zip(self.table_names, self.table_encoders)
        ):
            fields = batch[name]
            valid = fields["valid"].bool()
            table_tokens = encoder(fields["ids"], fields["nums"])
            table_tokens = table_tokens + self.table_embedding.weight[index]
            table_tokens = table_tokens.masked_fill(~valid.unsqueeze(-1), 0.0)
            tokens.append(table_tokens)
            valids.append(valid)

        batch_size = tokens[0].shape[0] if tokens else action_mask.shape[0]
        hidden = self.cls.expand(batch_size, -1, -1)
        if tokens:
            hidden = torch.cat([hidden, *tokens], dim=1)
            valid_tokens = torch.cat(valids, dim=1)
        else:
            valid_tokens = hidden.new_zeros((batch_size, 0), dtype=torch.bool)
        padding = torch.cat(
            [
                torch.zeros(batch_size, 1, dtype=torch.bool, device=hidden.device),
                ~valid_tokens,
            ],
            dim=1,
        )
        hidden = self.transformer(hidden, src_key_padding_mask=padding)

        h_cls = hidden[:, 0]
        h_src = self._gather_entity(hidden, self.src_token)
        h_tgt = self._gather_entity(hidden, self.tgt_token)
        n_actions = h_src.shape[1]
        verb_embedding = self.verb_embedding(self.verb)
        action_input = torch.cat(
            [
                h_cls.unsqueeze(1).expand(-1, n_actions, -1),
                h_src,
                h_tgt,
                verb_embedding.unsqueeze(0).expand(batch_size, -1, -1),
            ],
            dim=-1,
        )
        logits = self.action_head(action_input).squeeze(-1)
        logits = logits.masked_fill(~action_mask.bool(), float("-inf"))
        values = self.value_head(h_cls).squeeze(-1)
        return logits, values
