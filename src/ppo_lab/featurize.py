"""Schema-driven observation featurization for the Slay the Spire PPO agent.

Every row of a schema observation table becomes one token. A token holds the
table's ID/enum column values (``ids``), its normalized numeric columns
(``nums``), and a per-row validity flag (``valid``). Token indices are assigned
from the runtime ``sts_env.Schema``; no column offsets are hard-coded.

A token at index 0 is reserved for the model's ``[CLS]`` embedding, so a
table's first row lands at ``offsets[table] >= 1``. ``Featurizer`` additionally
compiles the engine's flat action layout into token pointers: the source and
target entity tokens (or ``-1``) for each of the 256 action slots.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

if TYPE_CHECKING:
    from sts_env import Column


COMBAT_TABLES = (
    "scalars",
    "cards",
    "cards_b",
    "hand_dmg",
    "monsters",
    "powers",
    "potions",
    "options",
    "relics",
)
ACT_TABLES = COMBAT_TABLES + ("map", "paths", "bags")

TokenBatch = dict[str, dict[str, torch.Tensor]]

# action_layout["src_table"] codes, in code order. Code 0 means "no source".
_SRC_TABLES = ("", "cards", "potions", "options")

# Validity rules keyed by table name. "any" means OR of non-zero columns;
# "cards" means the rows of the ``cards`` table (cards_b / hand_dmg reuse them).
_VALIDITY: dict[str, tuple[str, tuple[str, ...]]] = {
    "scalars": ("all", ()),
    "cards": ("any", ("card_id",)),
    "cards_b": ("cards", ("card_id",)),
    "hand_dmg": ("cards", ("card_id",)),
    "monsters": ("any", ("monster_id",)),
    "powers": ("any", ("power_id",)),
    "potions": ("any", ("potion_id",)),
    "relics": ("any", ("relic_id",)),
    "options": ("any", ("kind",)),
    "map": ("any", ("symbol", "edges", "dyn")),
    "paths": ("any", ("exists",)),
    "bags": ("any", ("p",)),
}


@dataclass(frozen=True)
class FeatureSpec:
    """Which observation tables to encode; their order fixes token offsets."""

    tables: tuple[str, ...] = COMBAT_TABLES


@dataclass(frozen=True)
class ActionSpec:
    """Per-action token pointers into the encoded token sequence."""

    src_token: np.ndarray
    tgt_token: np.ndarray
    verb: np.ndarray


@dataclass(frozen=True)
class TableFeatureSpec:
    """Compiled column description for one observation table."""

    name: str
    rows: int
    id_columns: tuple[Column, ...]
    num_columns: tuple[Column, ...]


def normalize_numeric(x) -> np.ndarray:
    """Signed log compression ``sign(x) * log1p(|x|)`` as float32."""
    values = np.asarray(x)
    return (np.sign(values) * np.log1p(np.abs(values))).astype(np.float32)


def _to_device(value: Any, device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, Mapping):
        return {key: _to_device(item, device) for key, item in value.items()}
    raise TypeError(f"to_device expected tensors or mappings, got {type(value).__name__}")


def to_device(batch: TokenBatch, device) -> TokenBatch:
    """Recursively move every tensor in ``batch`` to ``device``."""
    return _to_device(batch, device)


def cat_token_batches(parts: Sequence[TokenBatch]) -> TokenBatch:
    """Concatenate token batches along the batch dimension."""
    parts = list(parts)
    if not parts:
        raise ValueError("cat_token_batches requires at least one batch")
    out: TokenBatch = {}
    for name, fields in parts[0].items():
        out[name] = {
            key: torch.cat([part[name][key] for part in parts], dim=0)
            for key in fields
        }
    return out


def index_token_batch(batch: TokenBatch, index) -> TokenBatch:
    """Select batch rows ``index`` from every tensor in ``batch``."""
    if not isinstance(index, torch.Tensor):
        index = torch.as_tensor(index, dtype=torch.long)
    return {
        name: {
            key: tensor.index_select(0, index)
            for key, tensor in fields.items()
        }
        for name, fields in batch.items()
    }


class Featurizer:
    """Compile a schema/action layout into token specs and encode observations."""

    def __init__(
        self,
        schema,
        action_layout: Mapping[str, Any],
        spec: FeatureSpec = FeatureSpec(),
    ):
        self.spec = spec
        schema_tables = schema.tables

        tables: list[TableFeatureSpec] = []
        offsets: dict[str, int] = {}
        table_shapes: dict[str, tuple[int, ...]] = {}
        validity: dict[str, tuple[str, tuple[int, ...]]] = {}

        next_token = 1  # token 0 is the model's [CLS] slot
        for name in spec.tables:
            rule = _VALIDITY.get(name)
            if rule is None:
                raise ValueError(f"unsupported observation table {name!r}")
            if name not in schema_tables:
                raise ValueError(f"observation table {name!r} is not in the schema")
            table = schema_tables[name]
            shape = tuple(int(dim) for dim in table.shape)
            rows = 1 if len(shape) == 1 else shape[0]

            id_columns: list[Column] = []
            num_columns: list[Column] = []
            for column in table.columns:
                if column.kind in ("id", "enum"):
                    if column.size is None:
                        raise ValueError(
                            f"table {name!r} column {column.name!r} of kind "
                            f"{column.kind!r} has no embedding size"
                        )
                    id_columns.append(column)
                elif column.kind in ("int", "bool", "bits"):
                    num_columns.append(column)
                elif column.kind == "reserved":
                    continue
                else:
                    raise ValueError(
                        f"table {name!r} column {column.name!r} has unknown "
                        f"kind {column.kind!r}"
                    )

            offsets[name] = next_token
            table_shapes[name] = shape
            next_token += rows
            tables.append(
                TableFeatureSpec(
                    name=name,
                    rows=rows,
                    id_columns=tuple(id_columns),
                    num_columns=tuple(num_columns),
                )
            )

            kind, column_names = rule
            if kind == "all":
                validity[name] = ("all", ())
            elif kind == "cards":
                cards_table = schema_tables.get("cards")
                if cards_table is None:
                    raise ValueError(
                        f"table {name!r} requires a 'cards' schema table for "
                        "its validity rule"
                    )
                card_columns = {col.name: col.offset for col in cards_table.columns}
                if column_names[0] not in card_columns:
                    raise ValueError(
                        f"table 'cards' has no column {column_names[0]!r} "
                        "required by the validity rule"
                    )
                validity[name] = ("cards", (int(card_columns[column_names[0]]),))
            else:
                columns_by_name = {col.name: col.offset for col in table.columns}
                missing = [col for col in column_names if col not in columns_by_name]
                if missing:
                    raise ValueError(
                        f"table {name!r} has no column(s) {missing!r} "
                        "required by the validity rule"
                    )
                validity[name] = ("any", tuple(int(columns_by_name[col]) for col in column_names))

        # Companion tables (cards_b, hand_dmg) read the cards table even when
        # the caller did not ask for the cards table itself.
        self._needs_cards = any(rule[0] == "cards" for rule in validity.values())
        if self._needs_cards:
            if "cards" not in table_shapes:
                table_shapes["cards"] = tuple(int(dim) for dim in schema_tables["cards"].shape)

        self.tables = tuple(tables)
        self.offsets = offsets
        self.n_tokens = next_token
        self._table_shapes = table_shapes
        self._validity = validity
        self.action_spec = self._build_action_spec(action_layout)

    def _build_action_spec(self, action_layout: Mapping[str, Any]) -> ActionSpec:
        verb = np.array(action_layout["verb"], dtype=np.int64, copy=True)
        src_table = np.asarray(action_layout["src_table"])
        src_row = np.asarray(action_layout["src_row"])
        tgt_row = np.asarray(action_layout["tgt_row"])
        if verb.ndim != 1:
            raise ValueError(f"action_layout['verb'] must be 1-D, got shape {verb.shape}")
        n_actions = verb.shape[0]
        arrays = (
            ("src_table", src_table),
            ("src_row", src_row),
            ("tgt_row", tgt_row),
        )
        for key, values in arrays:
            if values.shape != (n_actions,):
                raise ValueError(
                    f"action_layout[{key!r}] has shape {values.shape}, "
                    f"expected {(n_actions,)}"
                )

        rows_by_name = {table.name: table.rows for table in self.tables}
        src_token = np.full(n_actions, -1, dtype=np.int64)
        tgt_token = np.full(n_actions, -1, dtype=np.int64)

        for code, name in enumerate(_SRC_TABLES):
            if not name or name not in self.offsets:
                continue
            rows = rows_by_name[name]
            mask = (src_table == code) & (src_row >= 0) & (src_row < rows)
            src_token[mask] = self.offsets[name] + src_row[mask]

        if "monsters" in self.offsets:
            rows = rows_by_name["monsters"]
            mask = (tgt_row >= 0) & (tgt_row < rows)
            tgt_token[mask] = self.offsets["monsters"] + tgt_row[mask]

        return ActionSpec(src_token=src_token, tgt_token=tgt_token, verb=verb)

    def _check_obs(self, name: str, array: np.ndarray, batch_size: int) -> None:
        if array.ndim < 1:
            raise ValueError(f"observation table {name!r} must have a batch dimension")
        if array.shape[0] != batch_size:
            raise ValueError(
                f"observation table {name!r} has batch size {array.shape[0]}, "
                f"expected {batch_size}"
            )
        expected = self._table_shapes[name]
        if array.shape[1:] != expected:
            raise ValueError(
                f"observation table {name!r} has trailing shape {array.shape[1:]}, "
                f"expected {expected}"
            )

    def encode(self, obs: Mapping[str, np.ndarray]) -> TokenBatch:
        """Encode a batched observation dict into a CPU :data:`TokenBatch`."""
        missing = [table.name for table in self.tables if table.name not in obs]
        if missing:
            raise KeyError(f"observation is missing tables: {', '.join(missing)}")
        if not self.tables:
            return {}

        first = np.asarray(obs[self.tables[0].name])
        if first.ndim < 1:
            raise ValueError(
                f"observation table {self.tables[0].name!r} must have a batch dimension"
            )
        batch_size = int(first.shape[0])
        views: dict[str, np.ndarray] = {}
        for table in self.tables:
            array = np.asarray(obs[table.name])
            self._check_obs(table.name, array, batch_size)
            views[table.name] = array.reshape(batch_size, table.rows, -1)

        if self._needs_cards and "cards" not in views:
            if "cards" not in obs:
                raise KeyError(
                    "observation is missing table 'cards' required by the "
                    "cards_b/hand_dmg validity rule"
                )
            cards = np.asarray(obs["cards"])
            self._check_obs("cards", cards, batch_size)
            cards_shape = self._table_shapes["cards"]
            cards_rows = 1 if len(cards_shape) == 1 else cards_shape[0]
            views["cards"] = cards.reshape(batch_size, cards_rows, -1)

        out: TokenBatch = {}
        for table in self.tables:
            view = views[table.name]
            if table.id_columns:
                ids = np.stack([view[..., col.offset] for col in table.id_columns], axis=-1)
                ids = ids.astype(np.int64)
            else:
                ids = np.zeros((batch_size, table.rows, 0), dtype=np.int64)

            if table.num_columns:
                raw = np.stack([view[..., col.offset] for col in table.num_columns], axis=-1)
                nums = normalize_numeric(raw.astype(np.float64))
            else:
                nums = np.zeros((batch_size, table.rows, 0), dtype=np.float32)

            kind, columns = self._validity[table.name]
            if kind == "all":
                valid = np.ones((batch_size, table.rows), dtype=bool)
            elif kind == "any":
                valid = np.zeros((batch_size, table.rows), dtype=bool)
                for offset in columns:
                    valid |= view[..., offset] != 0
            else:  # "cards": reuse the cards table's first rows
                card_valid = views["cards"][..., columns[0]] != 0
                valid = card_valid[:, : table.rows]
                if valid.shape[1] != table.rows:
                    raise ValueError(
                        f"table {table.name!r} has {table.rows} rows but the "
                        f"cards table has only {card_valid.shape[1]}"
                    )

            out[table.name] = {
                "ids": torch.from_numpy(ids),
                "nums": torch.from_numpy(np.ascontiguousarray(nums, dtype=np.float32)),
                "valid": torch.from_numpy(valid),
            }
        return out
