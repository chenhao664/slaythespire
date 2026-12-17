# Engine notes — `sts_env` facts measured on this machine (M0)

Source: output of `scripts/inspect_engine.py` run with `.venv\Scripts\python.exe`
from the project root on 2026-12-16. Everything below is measured, not copied from
the design. Re-run the script after any engine change and update this file.

## Environment

- `self-sts-engine==1.6.0` (`sts_env`), wheel
  `self_sts_engine-1.6.0-cp311-abi3-win_amd64.whl` downloaded from the
  `StS-Apotheosis/Apotheosis` v1.6.0 GitHub release into `vendor/` and extracted
  with `zipfile` into `.venv/Lib/site-packages`. `pip install` is not used: it fails
  with a sandbox `PermissionError` (temp-dir write denied), and the same sandbox
  makes `python -m venv .venv --system-site-packages` fail in `ensurepip`, so the
  venv is created with `--without-pip` in addition to `--system-site-packages`.
- Python 3.15.2 (system interpreter); `torch 2.15.0+cu132` with
  `torch.cuda.is_available() == True`; `numpy 2.5.4`. torch/numpy come from system
  site-packages; the engine is installed into the venv only.
- `src/` is on `sys.path` via `.venv/Lib/site-packages/ppo_lab_src.pth`
  (generated, not committed).
- Import check: `.venv\Scripts\python.exe -c "import torch, numpy, sts_env, ppo_lab"`
  succeeds; `python -c "import torch"` in the same venv works, `sts_env` resolves
  inside `.venv/Lib/site-packages/sts_env`.

## Schema identity

| field | measured value |
| --- | --- |
| `schema.game` | `sts` |
| `schema.version` | `(2, 1)` |
| `schema.version_i32` | `513` |
| `schema.layout_version` | `1` |
| `schema.action_count` | `256` |
| `schema.bytes_per_step` | `13424` |
| `schema.bytes_per_final_slot` | `13166` |
| `schema.budget_bytes` | `13824` |
| `schema.default_kf` | `8` |
| `schema.schema_hash` | `7e56c7256371a200` |
| `schema.static_digest` | `7b9c48c0aa9c2aa3` |

`src/ppo_lab/env.py` pins `schema.version == (2, 1)`,
`schema.schema_hash == "7e56c7256371a200"` and
`schema.static_digest == "7b9c48c0aa9c2aa3"`; `SpireEnv` raises `RuntimeError`
on any mismatch. A future engine upgrade must update these constants deliberately.

## Table lists

- `obs_tables` (20): `scalars`, `cards`, `cards_b`, `hand_dmg`, `monsters`, `powers`,
  `potions`, `options`, `relics`, `map`, `mask`, `paths`, `bags`, `cards_draw`,
  `next_hand`, `act_deck`, `orbs`, `intents`, `counts`, `hashes`
- `ring_tables` (7): `events`, `ep_stats`, `terminated`, `truncated`, `outcome`,
  `error_code`, `final_ref`
- `static_tables` (9): `card_meta`, `relic_meta`, `potion_meta`, `power_meta`,
  `monster_meta`, `encounter_meta`, `move_meta`, `event_option_meta`, `neow_meta`

Note: `env.alloc_ring(T)` returns the union of `obs_tables` + `ring_tables` (27
tables) with leading axes `[T, N, ...]`; `obs_tables` includes `mask` (the Legal
action mask is a normal obs table, not a ring table).

## Table shapes, dtypes and columns

Every table shape below is the per-env shape; ring/obs buffers add leading axes as
described above. `name:kind@offset` is the schema column format; `[n]` delimits the
enum/vocabulary size when present.

### Required tables

- `scalars` shape `(80,)` dtype `int32` role `obs`
  - columns: `decision_kind:enum@0[32]=decision_kind`, `schema_version:int@1`, `act:int@2`, `floor:int@3`, `hp:int@4`, `max_hp:int@5`, `block:int@6`, `energy:int@7`, `energy_master:int@8`, `turn:int@9`, `cards_played_this_turn:int@10`, `attacks_played_this_turn:int@11`, `hand_size:int@12`, `draw_size:int@13`, `discard_size:int@14`, `exhaust_size:int@15`, `frozen_eye:bool@16`, `runic_dome:bool@17`, `select_source_kind:enum@18[16]=select_source_kind`, `select_source_id:int@19`, `select_purpose:enum@20[16]=select_purpose`, `select_min:int@21`, `select_max:int@22`, `select_picked:int@23`, `select_any_number:bool@24`, `select_can_cancel:bool@25`, `select_can_pick_zero:bool@26`, `skip_meaning:enum@27[8]=skip_meaning`, `damage_taken_this_combat:int@28`, `hp_lost_this_combat:int@29`, `discarded_this_turn:int@30`, `obs_overflow:int@31`, `gold:int@32`, `deck_size:int@33`, `potion_slots:int@34`, `_reserved35:reserved@35`, `room_kind:enum@36[16]=room_symbol`, `act_boss_id:id@37[128]<encounter>`, `event_id:id@38[128]<event>`, `event_screen:int@39`, `purge_cost:int@40`, `ascension:int@41`, `no_progress_turns:int@42`, `event_chance_monster:int@43`, `event_chance_shop:int@44`, `event_chance_treasure:int@45`, `card_blizz_randomizer:int@46`, `blizzard_potion_mod:int@47`, `final_act:bool@48`, `ruby_key:bool@49`, `emerald_key:bool@50`, `sapphire_key:bool@51`, `facing_left:bool@52`, `free_kill_plays_0:bits@53`, `free_kill_plays_1:bits@54`, `free_kill_plays_2:bits@55`, `free_kill_flags:bits@56`, `free_kill_exempt_0:bits@57`, `free_kill_exempt_1:bits@58`, `free_kill_exempt_2:bits@59`, `character:enum@60[8]=player_class`, `stance:enum@61[8]=stance`, `last_card_type:enum@62[8]=card_type`, `mantra_gained:int@63`, `frost_channeled:int@64`, `lightning_channeled:int@65`, `incoming_exp:int@66`, `incoming_max:int@67`, `incoming_next_exp:int@68`, `incoming_next_max:int@69`, `_reserved70:reserved@70`, `_reserved71:reserved@71`, `_reserved72:reserved@72`, `_reserved73:reserved@73`, `_reserved74:reserved@74`, `_reserved75:reserved@75`, `_reserved76:reserved@76`, `_reserved77:reserved@77`, `_reserved78:reserved@78`, `_reserved79:reserved@79`
- `cards` shape `(96, 15)` dtype `int16` role `obs`
  - columns: `card_id:id@0[512]<card>`, `loc:enum@1[16]=loc`, `pos:int@2`, `count:int@3`, `upgrades:int@4`, `cost:int@5`, `cost_for_turn:int@6`, `base_damage:int@7`, `damage:int@8`, `base_block:int@9`, `block:int@10`, `magic:int@11`, `misc:int@12`, `price:int@13`, `group:int@14`
- `cards_b` shape `(96, 12)` dtype `uint8` role `obs`
  - columns: `eligible:bool@0`, `playable_now:bool@1`, `cost_modified:bool@2`, `cost_modified_for_turn:bool@3`, `free_to_play_once:bool@4`, `ethereal:bool@5`, `exhaust:bool@6`, `retain:bool@7`, `innate:bool@8`, `pos_known:bool@9`, `bottled:bool@10`, `selected:bool@11`
- `hand_dmg` shape `(10, 6)` dtype `int16` role `obs`
  - columns: `tgt0:int@0`, `tgt1:int@1`, `tgt2:int@2`, `tgt3:int@3`, `tgt4:int@4`, `tgt5:int@5`
- `monsters` shape `(6, 24)` dtype `int16` role `obs`
  - columns: `monster_id:id@0[128]<monster>`, `spawn:int@1`, `list_pos:int@2`, `hp:int@3`, `max_hp:int@4`, `block:int@5`, `intent:enum@6[24]=intent`, `intent_dmg:int@7`, `intent_hits:int@8`, `half_dead:bool@9`, `dying:bool@10`, `escaping:bool@11`, `minion:bool@12`, `card_targetable:bool@13`, `potion_targetable:bool@14`, `last_move_1:id@15[1024]<move>`, `last_move_2:id@16[1024]<move>`, `last_move_3:id@17[1024]<move>`, `turns_taken:int@18`, `aux0:int@19`, `aux1:int@20`, `stolen_gold:int@21`, `gold_at_risk:int@22`, `_reserved23:reserved@23`
- `powers` shape `(64, 8)` dtype `int16` role `obs`
  - columns: `owner:enum@0[8]=power_owner`, `power_id:id@1[256]<power>`, `amount:int@2`, `amount2:int@3`, `just_applied:bool@4`, `power_type:enum@5[4]=power_type`, `card_id:id@6[512]<card>`, `card_upgrades:int@7`
- `potions` shape `(5, 8)` dtype `int16` role `obs`
  - columns: `slot_exists:bool@0`, `potion_id:id@1[64]<potion>`, `can_use_now:bool@2`, `target_required:bool@3`, `can_discard:bool@4`, `potency:int@5`, `_reserved6:reserved@6`, `_reserved7:reserved@7`
- `options` shape `(32, 12)` dtype `int16` role `obs`
  - columns: `kind:enum@0[16]=option_kind`, `content_id:int@1`, `p0:int@2`, `p1:int@3`, `p2:int@4`, `p3:int@5`, `p4:int@6`, `p5:int@7`, `p6:int@8`, `enabled:bool@9`, `ref_row:int@10`, `_reserved11:reserved@11`
- `relics` shape `(48, 6)` dtype `int16` role `obs`
  - columns: `relic_id:id@0[256]<relic>`, `counter:int@1`, `used_up:bool@2`, `grayscale:bool@3`, `aux0:int@4`, `aux1:int@5`
- `map` shape `(106, 3)` dtype `uint8` role `obs`
  - columns: `symbol:enum@0[16]=room_symbol`, `edges:bits@1`, `dyn:bits@2`
- `paths` shape `(8, 48)` dtype `uint8` role `obs`
  - columns: `exists:bool@0`, `symbol:enum@1[16]=room_symbol`, `row:int@2`, `to_boss:int@3`, `end_monster_min:int@4`, `end_monster_max:int@5`, `end_elite_min:int@6`, `end_elite_max:int@7`, `end_rest_min:int@8`, `end_rest_max:int@9`, `end_shop_min:int@10`, `end_shop_max:int@11`, `end_event_min:int@12`, `end_event_max:int@13`, `rest_monster_min:int@14`, `rest_monster_max:int@15`, `rest_elite_min:int@16`, `rest_elite_max:int@17`, `rest_none:bool@18`, `green_key:int@19`, `needs_wing:bool@20`, `flights_to_burning:int@21`, `next_shop_min:int@22`, `next_rest_min:int@23`, `next_elite_min:int@24`, `next_event_min:int@25`, `next_elite_max:int@26`, `next_rest_max:int@27`, `next_shop_max:int@28`, `shop_fights_min:int@29`, `shop_fights_max:int@30`, `campfire_fights_min:int@31`, `campfire_fights_max:int@32`, `early_elite_min:int@33`, `early_elite_max:int@34`, `early_rest_min:int@35`, `early_rest_max:int@36`, `late_elite_min:int@37`, `late_elite_max:int@38`, `late_rest_min:int@39`, `late_rest_max:int@40`, `elite1_rest_max:int@41`, `elite2_rest_max:int@42`, `elite3_rest_max:int@43`, `elite1_monster_min:int@44`, `elite2_monster_min:int@45`, `elite3_monster_min:int@46`, `rested_elite_max:int@47`
- `bags` shape `(48, 3)` dtype `int16` role `obs`
  - columns: `bag:int@0`, `id:int@1`, `p:int@2`
- `mask` shape `(256,)` dtype `uint8` role `obs`; no named columns (one bit per action slot)
- `ep_stats` shape `(32,)` dtype `int32` role `ring`
  - columns: `floor:int@0`, `act:int@1`, `win:bool@2`, `decisions:int@3`, `turns:int@4`, `passes:int@5`, `deck_size:int@6`, `relics:int@7`, `auto_steps:int@8`, `content_mask_id:int@9`, `seed_lo:bits@10`, `seed_hi:bits@11`, `outcome:enum@12[16]=outcome`, `final_gen:int@13`, `hp:int@14`, `illegal_actions:int@15`, `encounter_id:id@16[128]<encounter>`, `start_hp:int@17`, `start_max_hp:int@18`, `sampler_id:enum@19[16]=sampler`, `max_hp:int@20`, `ascension:int@21`, `scenario:int@22`, `exam_encounter_id:id@23[128]<encounter>`, `exam_hp:int@24`, `exam_max_hp:int@25`, `start_act:int@26`, `start_floor:int@27`, `last_encounter_id:id@28[128]<encounter>`, `heart_killed:bool@29`, `forfeit_keys:int@30`, `_reserved31:reserved@31`
  - required columns present: `win` (2), `hp` (14), `max_hp` (20), `decisions` (3), `outcome` (12), `floor` (0), `act` (1)
- `events` shape `(32,)` dtype `int32` role `ring`
  - columns: `dmg_dealt:int@0`, `dmg_taken:int@1`, `hp_lost:int@2`, `hp_healed:int@3`, `max_hp_delta:int@4`, `block_gained:int@5`, `kills:int@6`, `combat_won:int@7`, `elite_won:int@8`, `boss_won:int@9`, `floor_delta:int@10`, `act_delta:int@11`, `gold_delta:int@12`, `cards_added:int@13`, `cards_removed:int@14`, `cards_upgraded:int@15`, `relics_added:int@16`, `potions_used:int@17`, `potions_gained:int@18`, `victory:int@19`, `death:int@20`, `turns_ended:int@21`, `auto_steps:int@22`, `illegal:int@23`, `final_overflow:int@24`, `cards_played:int@25`, `escaped:int@26`, `stalled:int@27`, `escrow_lost:int@28`, `room_gold_lost:int@29`, `room_gold_x100:int@30`, `combat_gold_gained:int@31`
  - required columns present: `hp_lost` (2), `victory` (19), `death` (20), `floor_delta` (10), `elite_won` (8), `boss_won` (9), `combat_won` (7), `escaped` (26), `stalled` (27)

### Remaining obs/ring tables

- `cards_draw` shape `(96, 3)` dtype `int16` role `obs`
  - columns: `p_draw_d:int@0`, `p_draw_d3:int@1`, `p_draw_2d:int@2`
- `next_hand` shape `(16,)` dtype `int16` role `obs`
  - columns: `next_draw:int@0`, `next_block_min:int@1`, `next_block_max:int@2`, `next_attack_min:int@3`, `next_attack_max:int@4`, `next_block_e_min:int@5`, `next_block_e_max:int@6`, `next_attack_e_min:int@7`, `next_attack_e_max:int@8`, `_reserved9:reserved@9`, `_reserved10:reserved@10`, `_reserved11:reserved@11`, `_reserved12:reserved@12`, `_reserved13:reserved@13`, `_reserved14:reserved@14`, `_reserved15:reserved@15`
- `act_deck` shape `(64, 8)` dtype `int16` role `obs`
  - columns: `slot:int@0`, `change:enum@1[16]=deck_change`, `card_id:id@2[512]<card>`, `upgrades:int@3`, `relic_id:id@4[256]<relic>`, `max_hp_delta:int@5`, `enc_id:id@6[128]<encounter>`, `p_permille:int@7`
- `orbs` shape `(10, 3)` dtype `int16` role `obs`
  - columns: `orb_id:id@0[8]<orb>`, `passive:int@1`, `evoke:int@2`
- `intents` shape `(60, 23)` dtype `int16` role `obs`
  - columns: `move_id:id@0[1024]<move>`, `monster:int@1`, `when:enum@2[4]=intent_when`, `p:int@3`, `icon:enum@4[24]=intent`, `dmg:int@5`, `hits:int@6`, `block:int@7`, `block_allies:int@8`, `str:int@9`, `weak:int@10`, `vuln:int@11`, `frail:int@12`, `summon:int@13`, `slimed:int@14`, `burn:int@15`, `wound:int@16`, `dazed:int@17`, `void:int@18`, `split:bool@19`, `dies:bool@20`, `noop:bool@21`, `to_draw:bool@22`
- `counts` shape `(32,)` dtype `int16` role `obs`
  - columns: `monster:int@0`, `card:int@1`, `power:int@2`, `relic:int@3`, `potion:int@4`, `option:int@5`, `room:int@6`, `mapnode:int@7`, `mapnode_map:int@8`, `action:int@9`, `xrows:int@10`, `xopt:int@11`, `xbase:int@12`, `xunit:int@13`, `xy:int@14`, `xtok:int@15`, `xwcard:int@16`, `xwrelic:int@17`, `xfight:int@18`, `xenc:int@19`, `orb:int@20`, `intent:int@21`, `_reserved22:reserved@22`, `_reserved23:reserved@23`, `_reserved24:reserved@24`, `_reserved25:reserved@25`, `_reserved26:reserved@26`, `_reserved27:reserved@27`, `_reserved28:reserved@28`, `_reserved29:reserved@29`, `_reserved30:reserved@30`, `_reserved31:reserved@31`
- `hashes` shape `(24, 2)` dtype `int32` role `obs`
  - columns: `lo:int@0`, `hi:int@1`
- `terminated`, `truncated`, `outcome`, `error_code`: shape `()` dtype `uint8`; `final_ref`: shape `()` dtype `int16` (ring tables, no columns)

### Static tables

- `card_meta` shape `(512, 16)` dtype `int16`; columns `type:enum@0[8]=card_type`, `rarity:enum@1[8]=card_rarity`, `color:enum@2[8]=card_color`, `target:enum@3[8]=card_target`, `cost:int@4`, `cost_upgraded:int@5`, `damage:int@6`, `damage_upgrade_delta:int@7`, `block:int@8`, `block_upgrade_delta:int@9`, `magic:int@10`, `magic_upgrade_delta:int@11`, `ethereal:bool@12`, `exhaust:bool@13`, `innate:bool@14`, `retain:bool@15`
- `relic_meta` shape `(256, 4)` dtype `int16`; columns `tier:enum@0[16]=relic_tier`, `_reserved1..3`
- `potion_meta` shape `(64, 4)` dtype `int16`; columns `rarity:enum@0[8]=potion_rarity`, `target_required:bool@1`, `_reserved2`, `potency:int@3`
- `power_meta` shape `(256, 4)` dtype `int16`; all columns reserved
- `monster_meta` shape `(128, 4)` dtype `int16`; all columns reserved
- `encounter_meta` shape `(128, 8, 2)` dtype `int16`; columns `monster_id:id@0[128]<monster>`, `count:int@1`
- `move_meta` shape `(1024, 4)` dtype `int16`; columns `monster_id:id@0[128]<monster>`, `move_byte:int@1`, `_reserved2`, `_reserved3`
- `event_option_meta` shape `(128, 24, 4)` dtype `int16`; no named columns
- `neow_meta` shape `(24, 8, 4)` dtype `int16`; no named columns

## `action_layout()`

Keys returned: `verb`, `src_table`, `src_row`, `tgt_row`, `version`, `action_count`.

- `verb`: shape `(256,)` dtype `uint8`
- `src_table`: shape `(256,)` dtype `uint8`
- `src_row`: shape `(256,)` dtype `int16`
- `tgt_row`: shape `(256,)` dtype `int16`
- `version`: scalar int (`1`)
- `action_count`: scalar int (`256`)

The mask `ring["mask"][t]` has shape `(N, 256)` and is the per-slot legality mask
(the smoke test asserts `(mask != 0).any(axis=1).all()` for the starter state and
picks `mask.argmax(axis=1)` as a legal action). With the default config and
`N=1`, `mask[0]` has 6 legal action slots; with the `run` config it has 1 (Neow
choice at reset).

## Episode configs

All three configs from Global Constraints were constructed as
`VecEnv(1, num_threads=1, seed=1, config=cfg)`, then `alloc_ring(2)`,
`alloc_final_pool()`, `reset(0)` — all succeeded:

| phase | config | probe |
| --- | --- | --- |
| M1 combat | `{"sts": {"sampler": "act1_starter_strong", "episode": "combat", "ascension": 10}}` | OK, 6 legal actions |
| M2 act | `{"sts": {"sampler": "act1_starter_strong", "episode": "act", "final_act": false, "ascension": 0}}` | OK, 6 legal actions |
| M3 run | `{"sts": {"episode": "run", "sampler": "act1_starter_strong", "neow_fraction": 1.0}}` | OK, 1 legal action (Neow) |

`alloc_ring(2)` returned 27 tables (20 obs + 7 ring); `mask` therefore has shape
`(2, 1, 256)` inside the ring for `N=1`.

The probe configs above are raw engine configs (the M3 row omitted
`neow_ascension`, which is why the first M3 run drew A0/A20 by seed).
`SpireEnv._engine_config` now sends the full explicit config: all
gameplay-affecting switches at their measured defaults, `final_act` false for
combat/act and true for run, `neow_fraction` 0.0 for combat/act and 1.0 for run,
and `neow_ascension = ascension` for every episode kind. The effective config is
available as `SpireEnv.engine_config` and is recorded in each run's
`config.json` under `metadata.engine_config`.

## Smoke test

`tests/test_engine_smoke.py` (stdlib `unittest`):

- `test_schema_and_step`: `VecEnv(2, num_threads=1, seed=1)`, `schema.version[0] == 2`,
  `alloc_ring(2)`, `alloc_final_pool()`, `reset(0)`, `ring["mask"][0].shape == (2, 256)`,
  at least one legal action per env, `step(mask.argmax(axis=1).astype("int32"), 1)`,
  `env.engine_errors == 0`.
- `test_episode_configs_are_accepted`: all three configs above construct/allocate/reset
  successfully.
- Both tests are skipped when `sts_env` is not installed (import is guarded).

Run with `.venv\Scripts\python.exe -m unittest discover -s tests -v`.
