"""Dump the sts_env observation/action schema and probe the three episode configs.

Run from the project root with the project venv:

    .venv\\Scripts\\python.exe scripts\\inspect_engine.py

The output is the source of truth for ``docs/engine-notes.md``. The script exits
non-zero if any episode config probe fails.
"""

from __future__ import annotations

import sys

import sts_env

# Global Constraints (see the implementation plan): every ``episode`` key lives
# inside ``sts``. These are the exact configs the training phases will use:
#   M1 combat, M2 single act, M3 whole run from Neow to the heart.
CONFIGS = {
    "combat": {"sts": {"sampler": "act1_starter_strong", "episode": "combat", "ascension": 10}},
    "act": {"sts": {"sampler": "act1_starter_strong", "episode": "act", "final_act": False, "ascension": 0}},
    "run": {"sts": {"episode": "run", "sampler": "act1_starter_strong", "neow_fraction": 1.0}},
}

# Tables the notes must cover (observed tables plus ring tables such as ep_stats/events).
REQUIRED_TABLES = [
    "scalars",
    "cards",
    "cards_b",
    "hand_dmg",
    "monsters",
    "powers",
    "potions",
    "options",
    "relics",
    "map",
    "paths",
    "bags",
    "mask",
    "ep_stats",
    "events",
]


def format_columns(table) -> str:
    parts = []
    for col in table.columns:
        text = f"{col.name}:{col.kind}@{col.offset}"
        if col.size is not None:
            text += f"[{col.size}]"
        if col.vocab is not None:
            text += f"<{col.vocab}>"
        if col.enum is not None:
            text += f"={col.enum}"
        parts.append(text)
    return ", ".join(parts)


def print_table(schema, name: str) -> None:
    table = schema.tables[name]
    print(f"{name} shape={table.shape} dtype={table.dtype} role={table.role}")
    print(f"  columns: {format_columns(table)}")


def probe_config(label: str, cfg: dict) -> bool:
    """Construct an env with ``cfg``, allocate ring/final pool, reset slot 0.

    Returns True on success. Any exception is printed and reported as a failure so
    the rest of the probes still run.
    """
    try:
        env = sts_env.VecEnv(1, num_threads=1, seed=1, config=cfg)
        ring = env.alloc_ring(2)
        env.alloc_final_pool()
        env.reset(0)
        mask = ring["mask"][0]
        print(f"{label}: OK (ring={len(ring)} tables, mask shape={mask.shape}, "
              f"legal actions row0={int((mask[0] != 0).sum())})")
        return True
    except Exception as exc:  # noqa: BLE001 - the probe must report, not abort
        print(f"{label}: FAILED {type(exc).__name__}: {exc}")
        return False


def main() -> int:
    env = sts_env.VecEnv(1, num_threads=1, seed=1)
    schema = env.schema()

    print("=== engine ===")
    print(f"sts_env file: {sts_env.__file__}")
    print(f"game: {schema.game}")
    print(f"schema.version: {schema.version}")
    print(f"schema.version_i32: {schema.version_i32}")
    print(f"schema.layout_version: {schema.layout_version}")
    print(f"schema.action_count: {schema.action_count}")
    print(f"schema.bytes_per_step: {schema.bytes_per_step}")
    print(f"schema.bytes_per_final_slot: {schema.bytes_per_final_slot}")
    print(f"schema.budget_bytes: {schema.budget_bytes}")
    print(f"schema.default_kf: {schema.default_kf}")
    print(f"schema.schema_hash: {schema.schema_hash}")
    print(f"schema.static_digest: {schema.static_digest}")

    print("\n=== table lists ===")
    print(f"obs_tables ({len(schema.obs_tables)}): {schema.obs_tables}")
    print(f"ring_tables ({len(schema.ring_tables)}): {schema.ring_tables}")
    print(f"static_tables ({len(schema.static_tables)}): {list(schema.static_tables)}")

    print("\n=== required tables ===")
    missing = [name for name in REQUIRED_TABLES if name not in schema.tables]
    if missing:
        print(f"MISSING REQUIRED TABLES: {missing}")
    for name in REQUIRED_TABLES:
        if name in schema.tables:
            print_table(schema, name)

    print("\n=== all obs/ring tables ===")
    for name in schema.obs_tables + schema.ring_tables:
        if name not in REQUIRED_TABLES:
            print_table(schema, name)

    print("\n=== static tables ===")
    for name in schema.static_tables:
        table = schema.static_tables[name]
        print(f"{name} shape={table.shape} dtype={table.dtype} role={table.role}")
        print(f"  columns: {format_columns(table)}")

    print("\n=== action_layout ===")
    layout = env.action_layout()
    print(f"action_layout keys: {list(layout)}")
    for key, value in layout.items():
        print(f"  {key}: shape={getattr(value, 'shape', None)} dtype={getattr(value, 'dtype', None)}")

    print("\n=== episode configs ===")
    ok = True
    for label, cfg in CONFIGS.items():
        print(f"config[{label}] = {cfg}")
        ok = probe_config(label, cfg) and ok

    print("\nRESULT:", "ALL CONFIGS OK" if ok and not missing else "PROBLEMS FOUND")
    return 0 if ok and not missing else 1


if __name__ == "__main__":
    sys.exit(main())
