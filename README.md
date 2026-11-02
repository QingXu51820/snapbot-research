# MARVEL SNAP research stack

Passive match recorder + self-contained rules engine + imitation learning /
self-play RL + a UI-level agent for the real PC client.

This follows the *methodology* of [FirstLight_CR](https://gitlab.com/firstlight3/FirstLight_CR)
(replays → imitation learning → self-play RL → evaluation) but not its
infrastructure: Marvel Snap has no offline client build and no public replay
dataset, and the client is server-authoritative. What we do have is the local
state the client writes to disk, and that is enough to bootstrap both an
imitation-learning corpus and a rules-engine conformance suite.

> **Status: full-pool foundation, training gated.** The project imports a
> SnapComplete-only Ranked snapshot of 831 released cards, generated objects and
> locations. The existing deterministic rules exactly execute 87 of them; 744
> effects still require compilation and tests, so PPO training with the selected
> fixed deck is intentionally blocked. PyTorch 2.11.0+cu128 is installed and CUDA
> compute is verified on the RTX 5060.

## Quickstart

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# GPU training on the RTX 5060 (Blackwell / sm_120) needs the CUDA 12.8 build:
#   .\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cu128 torch

.\.venv\Scripts\python.exe -m pytest -q
```

The CLI is `snapbot`:

```powershell
.\.venv\Scripts\python.exe -m snapbot.cli coverage
.\.venv\Scripts\python.exe -m snapbot.cli demo-data --out runs\demo
.\.venv\Scripts\python.exe -m snapbot.cli record --interval 0.5
.\.venv\Scripts\python.exe -m snapbot.cli dataset --out runs\demo\il.npz --expert-episodes 64
.\.venv\Scripts\python.exe -m snapbot.cli train-il --dataset runs\demo\il.npz --out runs\il --epochs 5
.\.venv\Scripts\python.exe -m snapbot.cli train-ppo --out runs\ppo --updates 200 --matches 32
.\.venv\Scripts\python.exe -m snapbot.cli catalog-sync --source snapcomplete
.\.venv\Scripts\python.exe -m snapbot.cli catalog-audit
.\.venv\Scripts\python.exe -m snapbot.cli deck-select --out runs\fixed-deck.json
.\.venv\Scripts\python.exe -m snapbot.cli coverage --ranked-only --require-tested
.\.venv\Scripts\python.exe -m snapbot.cli benchmark --matches 4000 --workers 14
.\.venv\Scripts\python.exe -m snapbot.cli live --mode assist      # dry run, prints suggestions
```

## Pipeline

```
live client (GameState.json, CollectionState.json, SchemaState.json, ...)
        │  snapbot record           (poll 10-20 Hz, gzip raw, dedupe, emit episodes)
        ▼
recorded episodes  ──────────────►  calibration report (draw/energy/snap/cube math)
        │                                   │
        │  snapbot dataset                  │  engine RuleSpec updated from evidence
        ▼                                   ▼
IL samples  ──►  behaviour cloning  ──►  policy ──►  PPO self-play league
                                            │
                                            ▼
                                   live agent (shadow → assist → semi → auto)
```

## Commands

| Command | Purpose |
| --- | --- |
| `coverage` | Implemented vs. released cards/locations by series. |
| `record` | Poll the client state directory; archive raw snapshots and emit episodes. |
| `import` | Parse an archived `GameState.json` into an episode. |
| `view` | Render an episode turn by turn. |
| `calibrate` | Check engine assumptions (turns, stake, snap turns) against recorded matches. |
| `conformance` | Replay recorded matches through the engine and report board mismatches. |
| `demo-data` | Write a synthetic client state + episode (works without the game). |
| `dataset` | Build an IL dataset from expert rollouts and/or recorded episodes. |
| `train-il` | Behaviour cloning with top-1/top-3 metrics. |
| `train-ppo` | Self-play PPO against a league of checkpoints + scripted bots. |
| `catalog-sync` | Validate and store a release-gated SnapComplete Ranked snapshot. |
| `catalog-audit` | Show exact compile/test coverage and training blockers. |
| `deck-select` | Select the weekly Ranked Infinite 250+ fixed deck. |
| `eval` | Win rate and cube EV against greedy/random. |
| `benchmark` | Multiprocess self-play throughput. |
| `live-calibrate` | Verify the SNAP window and write the input layout file. |
| `live` | Run the live agent (`shadow`/`assist`/`semi`/`auto`). |
| `agent-run` | Run the fixed-deck continuous ladder supervisor and per-match MCP Agent loop. |

## Continuous MCP Agent

The continuous runner uses a local stdio MCP server for visibility-filtered
observations, semantic actions, card effects, synergy edges, and persistent
Combo Memory. It uses one Agents SDK run per match and an outer supervisor for
settlement detection, cooldown, and the next match.

Effect parsing and rule generation use SnapComplete English descriptions only.
Chinese names or translations may be used for display, but never as a source of
game logic.

Copy [examples/deck.example.json](examples/deck.example.json) to
`runs/deck.json` and replace the card list with the fixed deck configured in
the PC client. The catalogue must contain all twelve `def_id` values.

```powershell
.\.venv\Scripts\python.exe -m snapbot.cli catalog-sync
$env:OPENAI_API_KEY = "sk-..."
.\.venv\Scripts\python.exe -m snapbot.cli agent-run --config runs\deck.json --max-matches 5 --live
```

Without `--live`, `agent-run` performs the ladder setup without model calls or
mouse input. Live runs require a calibrated `data/live_layout.json`, an
installed SNAP client, a selected fixed deck, and `OPENAI_API_KEY`. Start with
`--max-matches 1` and verify the current layout before increasing the run.

## What is implemented

- **Recorder/parser** – reads `GameState.json`, `AccountState.json`,
  `CollectionState.json`, `SchemaState.json`, `PlayState.json`, resolves the
  client's `$ref`/`$id` JSON graph, reconstructs per-turn boards from
  `_to[i]._player{1,2}Cards[].TurnResolved`, snap turns, cubes and result, and
  reports unknown fields instead of guessing.
- **Rules engine** – 1-6 energy curve, 3 locations revealed over turns 1-3,
  initial 3 cards + 1 draw/turn, face-down play then priority-ordered reveal,
  lane capacity 4, snap/retreat stake maths, 7-turn Limbo games, 27 locations,
  57 cards + 3 tokens driven by a JSON DSL.
- **RL stack** – canonical 39-action space, entity-transformer policy/value
  network (card embedding + numeric features + candidate scoring), masked
  behaviour cloning, PPO with GAE, league of past checkpoints + scripted bots,
  head-to-head evaluation with cube EV.
- **Live layer** – window finder, normalized layout, SendInput drag/click with
  human-like curves and jitter, safety envelope (action/game rate caps,
  forced breaks, F12 / `runs/STOP` kill switch), and shadow/assist/semi/auto
  modes with post-action verification.
- **Conformance harness** – replays a recorded episode's plays/lands/turns
  through the engine and diffs per-lane power and the winner; this is the gate
  for promoting a card from "implemented" to "trusted".

## Adding a card

1. Add its spec to `snapbot/cards/data/implemented.json` (event + ops).
2. If a genuinely new op/condition/static is needed, implement it in
   `snapbot/engine/effects.py` (or `state.py` for statics).
3. Add a focused test in `tests/test_cards_effects.py`; the DSL validator test
   rejects unknown ops automatically.
4. Re-run `pytest` and `snapbot coverage`. A card is only "done" once its
   effect test passes and recorded-replay conformance agrees (conformance
   harness pending real data).

## Risk

Automating the live client on your main account is very likely a Terms of
Service violation and can get the account banned. The code includes a safety
envelope, but it cannot guarantee detection is impossible. Read
[docs/risk.md](docs/risk.md) before running anything other than `shadow` or
`assist`.
