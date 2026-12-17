# Clan bounty catalogue and classification

## Current evidence

- `App.State.dll` exposes `ClanManager`, `MissionManager`,
  `ObservableMission`, and `ObservableMissionGroup`.
- `SecondDinner.CubeMission.dll` exposes `MissionDefList.ClanMissionDefs`,
  `MissionDef`, `MissionGoal`, and the clan mission template helpers.
- `ClanState.json` exposes the currently offered bounties under
  `ServerState.BountyState.AvailableMissions`.
- The current client build contains 57 `Bounty...` mission definitions.

`snapbot.live.clan_bounties` reads the current offers and classifies both
current and known mission definitions.

## Classification

| Family | Count | Meaning |
| --- | ---: | --- |
| `deck_pair` | 12 | Win matches with a context-specific card pair in the deck |
| `resource_energy` | 8 | Spend Energy cumulatively or within one match |
| `location_result` | 7 | Win a location with card-count or Power conditions |
| `match_volume` | 6 | Play 8-13 cards within one match |
| `play_curve` | 6 | Play cards of a specific Cost |
| `mechanic_destroy` | 3 | Destroy cards |
| `mechanic_discard` | 3 | Discard cards |
| `mechanic_move` | 3 | Move cards |
| `play_trait` | 3 | Play End of Turn, Objective, or Skill cards |
| `match_result` | 2 | Win with a Snap or at eight Cubes |
| `mechanic_activate` | 1 | Activate cards |
| `location_fill` | 1 | Play four cards at every location |
| `mechanic_play` | 1 | Play cards cumulatively |
| `deck_card` | 1 | Win with a required card in the deck |

The machine-readable fields are:

- `family`: broad objective family;
- `scope`: cumulative account/event progress;
- `per_match`: goal is evaluated within one match;
- `requires_win`: progress requires a win;
- `action`: play, discard, destroy, move, activate, spend Energy, or win;
- `metric`: progress metric used for co-execution grouping;
- `fixed_threshold`: threshold encoded in the mission definition;
- `required_cost`, `required_tag`, `direction`, `pair_tag`: card, trait, lane,
  or pairing constraints;
- `requires_card_pair`: the deck must contain `CardDefId` and `CardDefId2`
  from `CustomParameters`;
- `known_definition`: false marks a new server-side mission type that needs a
  catalogue update.

## Co-execution grouping

Bounties are compatible when their classifications share a progress path:

- group identical `(family, metric, action, direction, pair_tag)` objectives;
- mechanic objectives can be combined when the deck supports both actions;
- per-match card volume and Energy goals can run in every match;
- win/location objectives can share the same winning games;
- card-pair goals can be merged when all required card IDs fit the deck;
- never merge mutually exclusive deck-pair constraints without checking the
  union of `CardDefId` and `CardDefId2`.

## Task selection categories

Automatic selection uses these task groups:

| Group | Definitions |
| --- | --- |
| Destroy | Destroy-card bounties |
| Discard | Discard-card bounties |
| Move | Move-card bounties |
| Fill | `BountyWinLocationWith4Cards` and `BountyPlayAllLocationsWith4Cards` |
| Generic | Cards played, one-match card volume, specific Cost, Energy, ordinary location wins and Snap wins |
| Misc | Activate, End of Turn, Objective and Skill cards |

Deck-card bounties, deck-pair bounties and eight-Cube wins are never selected
automatically. Unknown mission definitions are also excluded.

Selection is deterministic:

1. If a category has at least three offers, take its three highest-point tasks.
2. Otherwise take the highest-point two-task category plus the highest-point
   generic task.
3. If no category has two offers, take generic tasks, then misc tasks.
4. When several categories qualify, compare category point totals.
5. Equal points prefer tasks without a win requirement, then lower required
   progress, then original offer order.

After a task is claimed, the replacement first preserves an existing same-task
group. If none exists, it takes the highest-point generic task, then misc.
Conquest keeps one deck for the whole run and switches decks only after the run
ends.

## Runtime bridge

The BepInEx bridge reads active tasks from
`MissionDataProvider.ClanMissionList -> ObservableMission`, including current
progress, required progress, claimability, claimed state and reward bounty
points. It calls `ClanDataProvider.GrabBounty(missionId)` to accept an offer and
`ObservableMission.ClaimReward()` to claim a completed task.

Task mode never activates or foreground-clicks the SNAP window. Mission,
reward and deck operations all execute through the in-process bridge while the
game remains in the background.

Deck order is exposed by `CollectionManager.ObservableSortedDecks`. Position 1
is the bottom-right deck; numbering continues left and then upward.

## Launcher configuration

The launcher stores task-mode state and five complete strategy/game-deck
bindings under `runs/launcher-settings.json`:

- destroy;
- discard;
- move;
- fill;
- any.

Each binding records the strategy, deck file, model, checkpoint, optional deck
strategy and the in-game deck slot. Turning task mode off hides the controls but
does not erase these values. A missing specialized binding falls back to Any;
Any falls back to the launcher's top-level strategy.

## Commands

```powershell
.\.venv\Scripts\python.exe -m snapbot.cli clan-bounties
.\.venv\Scripts\python.exe -m snapbot.cli clan-bounties --json
.\.venv\Scripts\python.exe -m snapbot.cli clan-bounties --catalog
.\.venv\Scripts\python.exe -m snapbot.cli clan-bounties --live --json
.\.venv\Scripts\python.exe -m snapbot.cli autoplay `
  --auto-clan-bounties `
  --clan-bounty-config runs\launcher-settings.json
```

Task mode is supported for Ranked and Conquest. It is intentionally inactive in
the AI test mode. Online learning remains disabled.
