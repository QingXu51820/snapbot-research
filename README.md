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

## 图形启动器

双击 `dist\SNAP自动对战\SNAP自动对战.exe`，选择对战模式与策略后直接开始。

需要依次执行多种模式时，在“按阶段执行”中编辑计划，再勾选“使用编排计划”。
阶段可在每局结束后按真实任务和票数切换；任务或资源阶段还能选择在
03:00、11:00、19:00 检查是否重新执行。规则和结果文件见
[docs/autoplay-plans.md](docs/autoplay-plans.md)。
每个训练模型都会作为独立候选出现在启动器；低胜率只显示为“候选可用（未晋级）”，
不会阻止启动。`runs/models/*/model.json` 的技术可用性检查只拒绝无法加载的
checkpoint、损坏清单等实际故障；通用模型可以与启动器中选择的任意合法卡组组合。
暂停在当前对局结束后生效；`F12` 或“停止”会在安全点结束任务。
“奖励领取”中的任务奖励和每日免费代币默认开启，商店信用点默认关闭。
任务与每日代币会在自动对战启动时先检查一次，不需要先完成一局。三类奖励
可分别自动领取已完成任务、3:00/11:00/19:00 刷新的 `Shop > Credits`
免费信用点，以及每日 3:00 刷新的免费代币。
商店奖励在刷新五分钟后、下一次对局结束时检查。

也可以不加载模型、不开始对局，单独领取每日免费代币：

```powershell
.\.venv\Scripts\python.exe -m snapbot.cli daily-token
```

如果让本程序自己持续运行，可使用 `--watch`；加入 `--start-snap` 后，
若领取时间已到且 SNAP 未启动，程序会启动游戏再领取。这两种模式都只在
手动启动的程序进程内运行，不加 Windows 计划任务或登录启动项：

```powershell
.\.venv\Scripts\python.exe -m snapbot.cli daily-token --watch --start-snap
```

领取结果写在 `runs\daily-token\last-result.json`。

从源码重新发布：

```powershell
dotnet publish tools\SnapAutoplayLauncher\SnapAutoplayLauncher.csproj `
  -c Release -o dist\SNAP自动对战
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
- **RL stack** – canonical 39-action space, entity-transformer policy,
  training-only privileged critic, masked behaviour cloning, batched PPO with
  GAE, PFSP league of past checkpoints + scripted bots, paired
  champion/challenger promotion evidence, and cube-EV evaluation.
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

## Fixed-deck training loop

Build a fresh, deck-scoped catalogue from the retained executable snapshot:

```powershell
.\.venv\Scripts\python.exe tools\build_fixed_deck_catalog.py `
  --deck runs\spectrum-zoo.deck.json `
  --source-root runs\spectrum-zoo.catalog `
  --out runs\spectrum-zoo-fixed.catalog `
  --version spectrum-zoo-fixed
```

PPO defaults to 16 lockstep games, 512 games per update, low-temperature
sampling, a 5,000-decision critic warm-up, an explicit 30% current-policy /
30% history / 40% calibrated-scripted opponent mix, and a final gate with the
validation seed plus three additional 800-match promotion seeds. New runs use
the `evidence` budget and reject less than 100,000 planned learner decisions.
Use `--experiment-budget smoke` only for wiring, failure and crash tests.

```powershell
.\.venv\Scripts\python.exe -m snapbot.cli train-ppo `
  --out runs\spectrum-zoo-next `
  --deck runs\spectrum-zoo.deck.json `
  --deck-strategy runs\spectrum-zoo.strategy.json `
  --catalog-root runs\spectrum-zoo-fixed.catalog `
  --updates 24 `
  --matches 1024 `
  --experiment-budget evidence `
  --gate-seeds 101,202,303 `
  --device auto
```

BC is disabled by default. For a bootstrap run that still needs supervised
retention, pass both `--bc-dataset` and an explicit nonzero `--bc-coef`
(normally `0.05-0.1`). Do not keep accumulating same-policy DAgger data after
the external gate stops improving.

Each run writes full resumable `latest.pt`/checkpoint state plus
`opponent_stats.json`, `deck_stats.json`, `league.json`, `gate.json` and
`metrics.json`. `gate.json` reports pure-policy and model-plus-strategy results
separately, including per-opponent-class training metrics and the final
validation-plus-promotion seed panel. A challenger is promoted only by paired
95% evidence, positive cube EV and no benchmark regression above three
percentage points. Online-learning checkpoints remain data-only until they
pass the same offline gates.

The staged Power -> Allocation -> Cube curriculum, its 841-entity catalogue
gate, profile artifacts and fail-closed stage commands are documented in
[docs/curriculum-training.md](docs/curriculum-training.md).

## Generalist base model

`train-ppo --generalist` trains one policy across SnapComplete meta decks plus
deterministic decks that cover every one of the 514 cards legal in a 12-card
deck. It requires no fixed deck and no hand-written per-card strategy file.
All 607 model card entities and 249 locations are present in the vocabulary.

```powershell
.\.venv\Scripts\python.exe -m snapbot.cli train-ppo `
  --generalist `
  --out runs\generalist-v1\cube-v1 `
  --resume runs\generalist-v1\allocation-v1\latest.pt `
  --curriculum-stage cube `
  --device cuda
```

The completed bootstrap run and its cross-seed evaluation are documented in
[docs/generalist-training.md](docs/generalist-training.md). The packaged
candidate is `runs/models/generalist-base-v1`. It is usable with a
caller-selected deck; `promotion_passed=false` records that it has not reached
the stronger 50% win-rate champion gate.

## Risk

Automating the live client on your main account is very likely a Terms of
Service violation and can get the account banned. The code includes a safety
envelope, but it cannot guarantee detection is impossible. Read
[docs/risk.md](docs/risk.md) before running anything other than `shadow` or
`assist`.
