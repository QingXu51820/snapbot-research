# AutoTavern-Inspired Pure Strong Guy Training Redesign

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rebuild the pure Strong Guy training pipeline so that evidence of improvement comes from terminal game outcomes against a realistic, held-out opponent distribution, rather than from a short run against one fixed opponent.

**Architecture:** Keep the current hybrid model as the production champion. Build a model-only challenger whose actions come exclusively from the neural policy, with Snap still disabled. Make the opponent league deck-aware and calibrated, enforce the configured category quotas per rollout, train at an evidence-scale budget, and promote only after paired evaluation against both the previous policy and the production hybrid on unseen seeds and opponent groups.

**Tech Stack:** Python, PyTorch, NumPy, the existing `SnapEnv`, entity/candidate Transformer, PPO, pytest.

## Global Constraints

- Use AutoTavern as the only external training reference for this redesign.
- Do not teach the pure challenger to Snap. `block_snap=true` remains mandatory.
- A pure challenger must not load `DeckStrategy` in live action selection.
- A frozen hybrid or strategy agent may be used only as an opponent or benchmark, never as a label source for the pure challenger.
- Terminal match outcome is the primary optimization target. Power and allocation terms are auxiliary diagnostics or stabilizers.
- A run with one fixed opponent is a smoke test, not learning evidence.
- Training opponents, validation opponents, and final exam opponents must be separated.
- Keep the current hybrid model live until the pure challenger passes every promotion gate and a real bridge shadow/live check.
- Preserve legal-action masks, STOP/PAUSE behavior, end-turn safety, card placement rules, match settlement, and reward claiming.
- Do not combine reward, opponent-distribution, architecture, and evaluation changes in one experiment.

## Current Evidence

The archived pure no-Snap package reports:

- 17 updates and 244,914 learner decisions in 419.53 seconds;
- 50.76% evaluation win rate;
- -0.1975 mean cubes;
- 44.87 total Power versus 47.05625 for the allocation predecessor;
- promotion against an allocation predecessor that won only 11.66% of the same benchmark.

The current hybrid reports 76.56% against the greedy benchmark and +0.4875 mean cubes. The pure package therefore beat the immediate training predecessor but was not close to the production champion.

The recorded pure training rollouts contain only `opponent_metrics["fixed"]`. Although the checkpoint configuration contains a nominal `30/30/40` league, the fixed-opponent path bypasses that league. In addition, `snapbot/ml/league.py` currently populates the calibrated category with greedy and random agents only. That is insufficient for an AutoTavern-style calibrated opponent contract.

## Target Contract

The implemented pipeline must expose these four independent evidence levels:

| Level | Purpose | Minimum Budget | Opponents | Promotion Authority |
| --- | --- | ---: | --- | --- |
| Smoke | Detect crashes and illegal actions | 100k decisions | Any | None |
| Pilot | Compare one changed axis over seeds | 1M decisions per seed | Strategy, history, calibrated | Candidate only |
| Evidence | Decide whether the method learned | 10M decisions | Exact 30/30/40 quota | Eligible for internal promotion |
| Production | Decide whether to replace hybrid | 30M+ decisions or positive scaling curve | Exact quota plus unseen exam | Eligible for live promotion |

The production benchmark floor starts at the current hybrid's measured result on the same seed, deck, location, and benchmark schedule:

- candidate win rate must be at least the hybrid win rate;
- candidate mean cubes must be at least the hybrid mean cubes;
- no benchmark subgroup may regress by more than 3 percentage points;
- the paired confidence interval must exclude zero;
- the result must reproduce on at least four unseen promotion seeds.

---

### Task 1: Define a deck-aware opponent-library contract

**Files:**
- Create: `snapbot/ml/opponent_library.py`
- Create: `tests/test_opponent_library.py`
- Create: `configs/opponent-libraries/strong-guy-v1.json`

**Interfaces:**
- Consumes: active catalogue decks, checkpoint paths, and optional strategy paths.
- Produces: `OpponentSpec`, `OpponentLibrary.load(path)`, `OpponentLibrary.by_split(split)`, and immutable opponent deck tuples.

- [ ] **Step 1: Write failing schema and validation tests**

```python
from pathlib import Path

import pytest

from snapbot.ml.opponent_library import OpponentLibrary


def test_library_rejects_duplicate_opponent_keys(tmp_path: Path) -> None:
    path = tmp_path / "library.json"
    path.write_text(
        '{"version":1,"entries":['
        '{"key":"same","kind":"greedy","split":"train","deck":"runs/a.deck.json"},'
        '{"key":"same","kind":"random","split":"train","deck":"runs/a.deck.json"}'
        "]}",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="duplicate opponent key"):
        OpponentLibrary.load(path)


def test_library_separates_train_validation_and_exam_splits(tmp_path: Path) -> None:
    path = tmp_path / "library.json"
    path.write_text(
        '{"version":1,"entries":['
        '{"key":"train-greedy","kind":"greedy","split":"train","deck":"runs/a.deck.json"},'
        '{"key":"exam-greedy","kind":"greedy","split":"exam","deck":"runs/b.deck.json"}'
        "]}",
        encoding="utf-8",
    )

    library = OpponentLibrary.load(path)

    assert [entry.key for entry in library.by_split("train")] == ["train-greedy"]
    assert [entry.key for entry in library.by_split("exam")] == ["exam-greedy"]
```

- [ ] **Step 2: Run the tests and verify the module is missing**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests\test_opponent_library.py
```

Expected: collection fails because `snapbot.ml.opponent_library` does not exist.

- [ ] **Step 3: Implement the immutable library contract**

```python
@dataclass(frozen=True)
class OpponentSpec:
    key: str
    kind: Literal["greedy", "combo", "model", "random"]
    split: Literal["train", "validation", "exam"]
    deck: tuple[str, ...]
    checkpoint: Path | None = None
    strategy: Path | None = None
    weight: float = 1.0


@dataclass(frozen=True)
class OpponentLibrary:
    entries: tuple[OpponentSpec, ...]

    @classmethod
    def load(cls, path: Path) -> "OpponentLibrary":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("version") != 1:
            raise ValueError("opponent library version must be 1")
        entries: list[OpponentSpec] = []
        seen: set[str] = set()
        for raw in payload.get("entries") or ():
            key = str(raw["key"])
            if key in seen:
                raise ValueError(f"duplicate opponent key: {key}")
            seen.add(key)
            deck_path = Path(raw["deck"])
            deck = tuple(
                json.loads(deck_path.read_text(encoding="utf-8"))[
                    "card_def_ids"
                ]
            )
            if len(deck) != 12 or len(set(deck)) != 12:
                raise ValueError(f"invalid opponent deck: {deck_path}")
            entries.append(
                OpponentSpec(
                    key=key,
                    kind=raw["kind"],
                    split=raw["split"],
                    deck=deck,
                    checkpoint=(
                        Path(raw["checkpoint"])
                        if raw.get("checkpoint")
                        else None
                    ),
                    strategy=(
                        Path(raw["strategy"])
                        if raw.get("strategy")
                        else None
                    ),
                    weight=float(raw.get("weight", 1.0)),
                )
            )
        return cls(entries=tuple(entries))

    def by_split(self, split: str) -> tuple[OpponentSpec, ...]:
        return tuple(item for item in self.entries if item.split == split)
```

The loader must reject duplicate keys, missing decks, non-12-card decks, duplicate cards, non-positive weights, unknown kinds, and training entries that reference an exam-only checkpoint.

- [ ] **Step 4: Add the first Strong Guy library**

Use at least:

- three scripted opponents with different deck identities;
- the current hybrid checkpoint as a frozen training opponent;
- two accepted model-only historical checkpoints;
- one meta-deck opponent pool for validation;
- a disjoint set of decks and seeds for the final exam.

The JSON entries must be concrete paths. Do not use placeholders or a wildcard directory that can accidentally make exam data enter training.

- [ ] **Step 5: Run focused tests**

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests\test_opponent_library.py
```

Expected: all tests pass.

---

### Task 2: Make the league deck-aware and populate the calibrated bucket

**Files:**
- Modify: `snapbot/ml/league.py`
- Modify: `tests/test_ppo_fixed_deck_self_play.py`
- Modify: `tests/test_training_method_contract.py`

**Interfaces:**
- Consumes: calibrated agents registered by callers.
- Produces: `LeagueSelection(agent, key, category, deck)` and
  `League.register_calibrated(*, key: str, agent: Any, deck: Sequence[str])`.

- [ ] **Step 1: Add a failing category/deck test**

```python
def test_league_selection_returns_category_and_opponent_deck() -> None:
    deck = (
        "Sunspot",
        "AntMan",
        "AmericaChavez",
        "Iceman",
        "SquirrelGirl",
        "Blade",
        "Angela",
        "Bishop",
        "StrongGuy",
        "SwordMaster",
        "KaZar",
        "BlueMarvel",
    )
    league = League(
        model=object(),
        registry=default_registry(),
        config=LeagueConfig(
            latest_weight=0.0,
            history_weight=0.0,
            calibrated_weight=1.0,
            history_size=0,
        ),
    )
    league.register_calibrated(
        key="meta-a",
        agent=GreedyAgent(registry=default_registry()),
        deck=deck,
    )

    selection = league.sample_opponent(random.Random(7))

    assert selection.category == "calibrated"
    assert selection.key == "meta-a"
    assert selection.deck == deck
```

- [ ] **Step 2: Run the test and verify failure**

```powershell
.\.venv\Scripts\python.exe -m pytest -q `
  tests\test_ppo_fixed_deck_self_play.py `
  tests\test_training_method_contract.py
```

Expected: fails because opponent selections do not carry deck information.

- [ ] **Step 3: Implement `LeagueSelection` and calibrated registration**

```python
@dataclass(frozen=True)
class LeagueSelection:
    agent: Any
    key: str
    category: str
    deck: tuple[str, ...]


def register_calibrated(
    self,
    *,
    key: str,
    agent: Any,
    deck: Sequence[str],
) -> None:
    validate_deck(deck)
    self._calibrated.append(
        (key, agent, tuple(deck), 1.0)
    )
```

Keep greedy and random as fallback opponents only when no calibrated entries exist. They must not silently define the calibrated category in evidence runs.

- [ ] **Step 4: Replace per-match random category choice with exact rollout quotas**

Add:

```python
def allocate_categories(
    self,
    total: int,
    rng: random.Random,
) -> list[str]:
    """Return exactly `total` category labels matching integer-rounded quotas."""
```

For `matches_per_update=1024` and `0.3/0.3/0.4`, the result must contain exactly 307 `self`, 307 `history`, and 410 `calibrated` labels after deterministic rounding.

- [ ] **Step 5: Run the focused suite**

```powershell
.\.venv\Scripts\python.exe -m pytest -q `
  tests\test_ppo_fixed_deck_self_play.py `
  tests\test_training_method_contract.py `
  tests\test_opponent_library.py
```

Expected: pass.

---

### Task 3: Make fixed-opponent runs ineligible as learning evidence

**Files:**
- Modify: `snapbot/ml/league.py`
- Modify: `snapbot/ml/ppo.py`
- Modify: `snapbot/cli.py`
- Modify: `tests/test_curriculum_training.py`
- Modify: `tests/test_training_method_contract.py`
- Modify: `tests/test_ppo_fixed_deck_self_play.py`
- Modify: `configs/opponent-libraries/strong-guy-v1.json`

**Interfaces:**
- Consumes: exact category allocations from `League` and
  `OpponentLibrary.by_split("train")`.
- Produces: materialized league agents/decks, rollout metadata with requested
  and actual shares, plus a hard evidence blocker when a fixed-only opponent
  path is used.

- [ ] **Step 1: Add a failing evidence-eligibility test**

```python
def test_fixed_opponent_run_cannot_be_evidence() -> None:
    metrics = {
        "opponent_metrics": {
            "fixed": {"matches": 1024},
        }
    }

    blockers = opponent_evidence_blockers(
        metrics,
        minimum_categories={"self", "history", "calibrated"},
    )

    assert "fixed-only opponent run is not evidence" in blockers
```

- [ ] **Step 2: Implement evidence blockers**

```python
def opponent_evidence_blockers(
    metrics: Mapping[str, Any],
    *,
    minimum_categories: set[str],
) -> list[str]:
    actual = set((metrics.get("opponent_metrics") or {}).keys())
    if actual == {"fixed"}:
        return ["fixed-only opponent run is not evidence"]
    missing = sorted(minimum_categories - actual)
    return [f"missing opponent category: {name}" for name in missing]
```

- [ ] **Step 3: Add requested versus actual quota diagnostics**

Each update must write:

```json
{
  "opponent_quota_requested": {
    "self": 307,
    "history": 307,
    "calibrated": 410
  },
  "opponent_quota_actual": {
    "self": 307,
    "history": 307,
    "calibrated": 410
  }
}
```

Fail the rollout when the actual counts differ from the requested counts.

- [ ] **Step 4: Require the league in evidence mode**

Reject `--experiment-budget evidence` when:

- `--opponent-deck` forces latest-only self-play;
- `--training-opponent greedy`, `combo`, or `greedy-combo` bypasses the league;
- calibrated entries are only greedy/random or have `is_fallback=true`;
- no opponent library is supplied;
- the library's model entries are not instantiated with the policy class and
  Snap/retreat flags from their checkpoints.

Smoke mode may still use a fixed opponent, but its manifest must say `evidence_eligible=false`.

- [ ] **Step 5: Materialize the real library policy-aware**

Add `League.register_library(library, *, registry, device, profiles)`.

- Greedy and random entries use deterministic seeds.
- Combo entries load their declared strategy.
- Model entries load their checkpoint manifest and construct the declared
  policy: `ConfidenceHybridAgent` with its declared strategy, or
  `SnapRetreatAgent` with `block_snap`, retreat turn and end-turn settings.
- Every registered opponent retains its declared deck.
- `configs/opponent-libraries/strong-guy-v1.json` gives the frozen hybrid entry
  its Strong Guy strategy path.
- Tests cover fallback classification, duplicate rejection, real-library
  materialization at least for greedy/combo entries, and policy construction
  for the current hybrid manifest.

- [ ] **Step 6: Run tests**

```powershell
.\.venv\Scripts\python.exe -m pytest -q `
  tests\test_curriculum_training.py `
  tests\test_training_method_contract.py `
  tests\test_ppo_fixed_deck_self_play.py `
  tests\test_opponent_library.py
```

Expected: pass.

---

### Task 4: Replace predecessor-only promotion with an absolute production floor

**Files:**
- Modify: `snapbot/ml/promotion.py`
- Modify: `snapbot/ml/ppo.py`
- Modify: `snapbot/cli.py`
- Modify: `tests\test_training_method_contract.py`
- Modify: `tools\gate_checkpoint.py`

**Interfaces:**
- Consumes: paired report for candidate versus previous stage and candidate versus production hybrid.
- Produces: `promotion_decision(report, *, production_floor: Mapping[str, float] | None = None, ...)`.

- [ ] **Step 1: Add a failing test for the real failure that occurred**

```python
def test_pure_no_snap_must_reach_absolute_floor_not_only_beat_predecessor() -> None:
    report = {
        "candidate_win_rate": 0.512,
        "champion_win_rate": 0.117,
        "candidate_mean_cubes": -0.196,
        "champion_mean_cubes": -0.787,
        "gain": 0.395,
        "gain_ci95": [0.377, 0.413],
        "groups": {"greedy": {"gain": 0.395}},
    }

    decision = promotion_decision(
        report,
        pure_no_snap=True,
        production_floor={
            "candidate_win_rate": 0.76,
            "candidate_mean_cubes": 0.45,
        },
    )

    assert decision["accepted"] is False
    assert decision["reason"] == "below_production_floor"
```

- [ ] **Step 2: Implement the absolute floor**

Production promotion requires:

```python
report["candidate_win_rate"] >= production_floor["candidate_win_rate"]
and report["candidate_mean_cubes"] >= production_floor["candidate_mean_cubes"]
```

Use the same benchmark schedule for candidate and production-floor measurements. The floors are recomputed from the current hybrid every time the library, catalogue, or location pool changes.

- [ ] **Step 3: Add subgroup floors**

When `production_floor` is supplied, no `report["groups"]` entry may have a
negative gain. Fail promotion if the candidate only improves the aggregate by
sacrificing one group. The floor values are loaded from a JSON file containing
`candidate_win_rate` and `candidate_mean_cubes`, with optional
`group_min_gain`.

- [ ] **Step 4: Run the gate tests**

```powershell
.\.venv\Scripts\python.exe -m pytest -q `
  tests\test_training_method_contract.py `
  tests\test_training_gate.py
```

Expected: pass.

---

### Task 5: Add train/validation/exam separation to the benchmark panel

**Files:**
- Create: `snapbot/ml/evaluation_splits.py`
- Modify: `snapbot/ml/promotion.py`
- Modify: `snapbot/ml/ppo.py`
- Modify: `snapbot/cli.py`
- Modify: `tools/gate_checkpoint.py`
- Create: `tests/test_evaluation_splits.py`
- Modify: `tests/test_training_method_contract.py`

**Interfaces:**
- Consumes: `OpponentLibrary.by_split`.
- Produces: `BenchmarkSplit(name, seeds, opponent_keys, decks, location_cohorts)`,
  `benchmark_split_blockers(...)`, `write_split_manifests(...)`, and
  `PPOConfig.exam_seeds`/CLI `--exam-seeds`.

- [ ] **Step 1: Add an overlap rejection test**

```python
def test_promotion_rejects_training_opponent_inside_exam_panel() -> None:
    blockers = benchmark_split_blockers(
        training_keys={"frozen-hybrid", "history-a"},
        validation_keys={"meta-b"},
        exam_keys={"frozen-hybrid"},
    )

    assert blockers == [
        "exam opponent also appears in training: frozen-hybrid"
    ]
```

- [ ] **Step 2: Implement split validation**

Do not permit an opponent key, deck, location cohort, or match seed to appear in both training and exam. Deck identity may be reused only when the opponent policy family and seed schedule are disjoint and the report labels it as a controlled exposure.

- [ ] **Step 3: Define three evaluation tiers**

1. Fast validation: one fixed seed and schedule, used only for update-to-update comparability.
2. Promotion: four unseen seeds, 1000 matches per seed, paired alternating seats.
3. Final exam: four different seeds, 1000 matches per seed, plus at least one opponent/deck family absent from training.

Do not select checkpoints using the final exam.

- [ ] **Step 4: Persist the split manifest**

Write `validation_split.json`, `promotion_split.json`, `exam_split.json`, and `training_split.json` beside every evidence run.

- [ ] **Step 5: Run tests**

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests\test_training_method_contract.py
```

Expected: pass.

---

### Task 6: Make terminal outcome the training contract for the pure no-Snap model

**Files:**
- Modify: `snapbot/ml/curriculum.py`
- Modify: `snapbot/ml/ppo.py`
- Modify: `snapbot/cli.py`
- Modify: `tests/test_curriculum_training.py`
- Modify: `tests/test_training_method_contract.py`

**Interfaces:**
- Consumes: terminal match result from `SnapEnv`.
- Produces: outcome-first reward configuration and a trainer audit proving the pure model owns card/lane/end-turn decisions.

- [ ] **Step 1: Add reward-shape tests**

```python
def test_pure_no_snap_terminal_reward_is_not_replaced_by_power(
    monkeypatch,
) -> None:
    import snapbot.ml.curriculum as curriculum_module

    monkeypatch.setattr(
        curriculum_module,
        "power_potential",
        lambda state, player=0: 10.0 if state == "before" else 40.0,
    )
    monkeypatch.setattr(
        curriculum_module,
        "allocation_potential",
        lambda state, player=0: 0.1 if state == "before" else 0.9,
    )
    config = CurriculumConfig.for_stage(CurriculumStage.CUBE)

    reward, breakdown = config.match_reward(
        state_before="before",
        state_after="after",
        terminal=-2.0,
        done=True,
    )

    assert reward == -2.0
    assert breakdown["power"] == 0.0
    assert breakdown["allocation"] == 0.0
    assert breakdown["cube"] == -2.0
```

- [ ] **Step 2: Keep auxiliary heads but remove them from the main reward**

Use:

```text
policy reward = terminal win/cube outcome
auxiliary loss = post-play Power + final allocation diagnostics
auxiliary coefficient = 0.02-0.05
```

Power or allocation must not reward intermediate moves in the terminal stage.

- [ ] **Step 3: Add a pure-action ownership audit**

The trainer must record:

```json
{
  "policy_mode": "model_only_no_snap",
  "runtime_strategy": null,
  "snap_blocked": true,
  "model_owns_play": true,
  "model_owns_lane": true,
  "model_owns_end_turn": true
}
```

Fail evidence mode if a deck strategy controls any of these decisions.

- [ ] **Step 4: Audit reward accounting at episode end**

Assert that:

- the terminal reward appears once;
- all preceding decisions receive zero direct reward in the cube stage;
- GAE propagates the terminal result backward;
- a retreat loss and defeat use the correct signed cube value;
- a blocked Snap action cannot enter the legal mask.

- [ ] **Step 5: Run tests**

```powershell
.\.venv\Scripts\python.exe -m pytest -q `
  tests\test_curriculum_training.py `
  tests\test_training_method_contract.py
```

Expected: pass.

---

### Task 7: Add evidence-scale training profiles

**Files:**
- Create: `snapbot/ml/training_profiles.py`
- Create: `configs/training/smoke.json`
- Create: `configs/training/pilot.json`
- Create: `configs/training/evidence.json`
- Create: `configs/training/production.json`
- Modify: `snapbot/cli.py`
- Create: `tests/test_training_profiles.py`

**Interfaces:**
- Consumes: training-profile name.
- Produces: concrete PPO configuration values and minimum evidence budgets.

- [ ] **Step 1: Write failing profile tests**

```python
def test_evidence_profile_requires_ten_million_decisions() -> None:
    profile = load_training_profile("evidence")

    assert profile.minimum_training_samples >= 10_000_000
    assert profile.evidence_eligible is True
    assert profile.actual_quota_required is True


def test_smoke_profile_is_never_evidence() -> None:
    profile = load_training_profile("smoke")

    assert profile.evidence_eligible is False
```

- [ ] **Step 2: Start with these controls**

Smoke:

```json
{
  "updates": 2,
  "matches_per_update": 1024,
  "parallel_envs": 16,
  "minibatch": 256,
  "epochs": 1,
  "eval_every": 1,
  "eval_matches": 200
}
```

Pilot:

```json
{
  "updates": 148,
  "matches_per_update": 512,
  "parallel_envs": 64,
  "minibatch": 512,
  "epochs": 1,
  "eval_every": 24,
  "eval_matches": 800,
  "minimum_training_samples": 1000000
}
```

Evidence:

```json
{
  "updates": 1422,
  "matches_per_update": 512,
  "parallel_envs": 64,
  "minibatch": 1024,
  "epochs": 1,
  "eval_every": 80,
  "eval_matches": 1000,
  "minimum_training_samples": 10000000
}
```

Production:

```json
{
  "updates": 4300,
  "matches_per_update": 512,
  "parallel_envs": 64,
  "minibatch": 1024,
  "epochs": 1,
  "eval_every": 160,
  "eval_matches": 1000,
  "minimum_training_samples": 30000000
}
```

These are experiment profiles. The first pilot must measure decisions per second and memory before adopting the production profile.
The match budgets assume at least 14 learner decisions per match, based on the
measured Strong Guy runs. A profile must fail its evidence contract rather than
silently lower the decision floor if the measured ratio is lower.
Keep each rollout at no more than 512 matches. Measured 4,096-, 2,048-, and
1,024-match rollouts still exhausted the machine while assembling the first
update, even after completed environments were released. Use more updates
rather than a larger per-update trajectory; the update counts above preserve
the same total matches, decision floor, and approximately the same evaluation
schedule.

- [ ] **Step 3: Stabilize PPO for larger rollouts**

Keep:

```text
gamma=1.0
clip=0.2
max_grad_norm=1.0
target_kl=0.02-0.03
```

Sweep only one axis at a time:

```text
lambda: 0.95 versus 0.98 versus 0.995
learning rate: 1e-6 versus 2e-6 versus 4e-6
entropy coefficient: 0.005 versus 0.01
```

Do not change reward, opponent mix, architecture, and PPO hyperparameters together.

- [ ] **Step 4: Add a scaling curve**

After evidence runs, record mean exam win rate and cube EV at:

```text
1M, 3M, 10M, 20M, 30M learner decisions
```

Continue only while the held-out curve is still rising. A flat curve means fix the data/objective before spending more compute.

- [ ] **Step 5: Run tests**

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests\test_training_profiles.py
```

Expected: pass.

---

### Task 8: Add Strong Guy behavior diagnostics

**Files:**
- Create: `snapbot/ml/strong_guy_diagnostics.py`
- Modify: `snapbot/ml/ppo.py`
- Modify: `snapbot/ml/evaluate.py`
- Modify: `snapbot/ml/promotion.py`
- Create: `tests/test_strong_guy_diagnostics.py`
- Modify: `tests/test_training_method_contract.py`

**Interfaces:**
- Consumes: per-match state/action/event logs.
- Produces: a JSON diagnostic record per update and opponent category.

- [ ] **Step 1: Add a diagnostic test**

```python
def test_blade_discard_before_strong_guy_is_reported() -> None:
    record = analyze_strong_guy_events(
        [
            {"event": "play", "player": 0, "def_id": "Blade", "turn": 1},
            {"event": "play", "player": 0, "def_id": "StrongGuy", "turn": 4},
        ]
    )

    assert record["blade_early_plays"] == 1
    assert record["strong_guy_online_after_blade"] == 1
```

- [ ] **Step 2: Record the failure modes that caused live losses**

At minimum:

- Blade played before the intended discard phase;
- Sword Master discarding a required setup card;
- Strong Guy never reaching the hand-size payoff;
- Ant Man lane never reaching four cards;
- Angela receiving fewer follow-up plays than projected;
- Bishop played after most play-count growth opportunities;
- ending a turn with affordable cards while no deliberate-pass trace exists;
- illegal actions and rejected actions;
- unspent Energy on turns with legal affordable plays;
- location-specific destruction, reveal-disabled, Ongoing-disabled, and placement-limit violations.

- [ ] **Step 3: Aggregate by opponent category and location**

Write:

```json
{
  "by_opponent_category": {
    "calibrated": {
      "matches": 1024,
      "strong_guy_buff_rate": 0.0,
      "early_blade_rate": 0.0,
      "ant_man_fill_rate": 0.0
    }
  },
  "by_location": {
    "Knowhere": {
      "matches": 18,
      "reveal_misplays": 0
    }
  }
}
```

- [ ] **Step 4: Gate on behavior, not only aggregate score**

Reject an otherwise improved candidate if:

- early Blade rate increases by more than 2 percentage points;
- Strong Guy payoff rate falls by more than 3 percentage points;
- end-turn-with-play rate rises by more than 1 percentage point;
- any hostile-location violation cohort regresses by more than 3 points.

- [ ] **Step 5: Run tests**

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests\test_strong_guy_diagnostics.py
```

Expected: pass.

---

### Task 9: Run one controlled model-capacity ablation

**Files:**
- Modify: `configs/training/evidence.json`
- Modify: `snapbot/ml/model.py` only if the existing width/layer controls are insufficient
- Create: `tools/run_model_capacity_ablation.py`
- Create: `tests/test_model_capacity_ablation.py`
- Modify: `tests/test_ml.py`
- Create: `docs/strong-guy-model-capacity-ablation.md`

**Interfaces:**
- Consumes: the exact same dataset, reward, opponent library, seeds, and evaluation schedule as the baseline evidence run.
- Produces: one baseline model result and one larger-model result.

- [ ] **Step 1: Measure the current model**

Record parameter count, tokens per sample, decisions per second, GPU memory, and validation loss for the current `d_model=128`, 4 layers, 4 heads model.

- [ ] **Step 2: Run a single larger configuration**

Use:

```text
d_model=256
layers=6
heads=8
```

Keep the dataset, opponent quota, reward, seeds, and PPO hyperparameters fixed. If memory requires a smaller batch, report that change explicitly because it is part of the ablation.

- [ ] **Step 3: Compare on the same exam**

Report:

- win rate;
- mean cubes;
- calibrated-opponent subgroup;
- hostile-location subgroup;
- final-turn subgroup;
- decisions per second;
- GPU memory;
- training cost per 1M decisions.

Promote the larger model only if it improves the held-out exam enough to justify the measured cost. Do not infer quality from parameter count alone.

- [ ] **Step 4: Document the result**

Write `docs/strong-guy-model-capacity-ablation.md` with both configurations and the exact command lines used.

---

### Task 10: Add live shadow verification and production promotion

**Files:**
- Modify: `snapbot/live/autoplay.py`
- Modify: `snapbot/cli.py`
- Create: `snapbot/live/shadow_gate.py`
- Modify: `tests/test_autoplay.py`
- Modify: `tests/test_live_control.py`
- Create: `tests/test_shadow_gate.py`
- Modify: `docs/status.md`

**Interfaces:**
- Consumes: a candidate that passed production evidence.
- Produces: shadow decision records and a separately authorized live promotion manifest.

- [ ] **Step 1: Add a shadow-only candidate mode**

The live champion controls input. The candidate evaluates the same bridge observation and records:

- candidate action;
- champion action;
- legal mask;
- bridge snapshot hash;
- model/checkpoint hash;
- strategy hash, which must be null for the pure candidate;
- accepted/rejected execution result;
- match outcome.

- [ ] **Step 2: Define the shadow gate**

Require at least:

- 1,000 accepted live decisions;
- all 12 cards observed;
- at least 50 matches across at least 20 locations;
- zero candidate illegal actions;
- no `end_turn_with_play` beyond the live champion's rate;
- no high-severity hostile-location regression;
- paired outcome evidence consistent with the deterministic exam.

A candidate that passes only offline evaluation remains a candidate.

- [ ] **Step 3: Promote with explicit separation**

The promotion manifest must contain:

```json
{
  "policy_class": "model_only_no_snap",
  "strategy": null,
  "block_snap": true,
  "production_floor_passed": true,
  "exam_split_passed": true,
  "shadow_gate_passed": true,
  "live_use_allowed": true
}
```

The previous hybrid remains archived and restorable.

- [ ] **Step 4: Run offline tests**

```powershell
.\.venv\Scripts\python.exe -m pytest -q `
  tests\test_deck_strategy.py `
  tests\test_bepinex_backend.py `
  tests\test_live_control.py `
  tests\test_autoplay.py
```

Expected: pass.

- [ ] **Step 5: Perform the real bridge verification**

Verify against the real client:

1. a turn with available Energy plays a card;
2. a turn with no playable card ends normally;
3. a turn whose Energy reaches zero after a play ends normally;
4. rejected plays are retried rather than converted to end-turn;
5. End Turn and Undo End Turn cannot be double-clicked;
6. match completion claims rewards and starts the next match;
7. the pure candidate metadata reports `strategy=null`, the promoted checkpoint hash, and `snap_blocked=true`.

Do not mark production promotion complete from unit tests alone.

---

## Execution Order

Run the work in this order:

```text
1. Opponent-library contract
2. Deck-aware league and exact quotas
3. Evidence blockers for fixed-opponent runs
4. Absolute production floor
5. Train/validation/exam separation
6. Outcome-first pure no-Snap contract
7. Training profiles and one-axis hyperparameter pilot
8. Strong Guy behavior diagnostics
9. Model-capacity ablation
10. Shadow verification and production promotion
```

The first real experiment after implementing Tasks 1-8 should change only one learning factor against a fixed control. The recommended first factor is the calibrated opponent distribution, because the current evidence never actually exercised it.

## Prespecified Experiments

### Experiment A: calibrated opponents

Control: current pure checkpoint with the current fixed opponent.

Treatment: same checkpoint, reward, architecture, seed, and budget; exact `30/30/40` self/history/calibrated league using the real opponent library.

Success:

- aggregate exam win rate improves by at least 2 percentage points;
- calibrated subgroup does not regress;
- cube EV does not regress;
- behavior diagnostics do not regress.

### Experiment B: scale

Control: the winning configuration from Experiment A at 1M decisions.

Treatment: identical configuration at 10M decisions.

Success:

- held-out win rate and cube EV improve;
- improvement appears on at least three of four promotion seeds;
- no subgroup regression exceeds 3 points.

### Experiment C: model capacity

Control: `d_model=128`, 4 layers.

Treatment: `d_model=256`, 6 layers.

Success:

- held-out improvement survives the same exam;
- measured cost per point of gain is acceptable;
- no new illegal-action or latency problem appears.

## Rejected Shortcuts

- Do not add more same-policy DAgger as the primary improvement path.
- Do not judge a run from `train_win_rate`.
- Do not promote a candidate merely because it beats a weak prior stage.
- Do not compare no-Snap cube EV against a snapping opponent without recording the stake asymmetry.
- Do not add search, a larger model, or more layers before the opponent and outcome contracts are correct.
- Do not reintroduce a hand-authored runtime strategy to rescue the pure model.

## Completion Criteria

The redesign is complete only when:

- evidence runs use a real calibrated opponent library and actual quotas match requested quotas;
- fixed-opponent runs cannot pass as evidence;
- candidate promotion includes an absolute production floor measured with the same schedule as the current hybrid;
- training and exam opponents/seeds are disjoint;
- the pure model owns card, lane, and end-turn actions with Snap blocked;
- at least one controlled pilot proves the opponent-library change is beneficial;
- at least one evidence-scale run reaches 10M decisions without contract violations;
- the best challenger beats or matches the production hybrid on the prespecified exam;
- the real bridge shadow gate passes;
- rollback to the hybrid champion remains available.
