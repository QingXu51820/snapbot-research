# Findings & Decisions

## Active Requirements: Full Released Ranked Pool
- Only Ranked mode is in scope.
- Include released base cards and all released objects reachable in Ranked.
- Include released Ranked locations.
- Exclude unreleased, Conquest, LTGM, Golden Gauntlet, tournament and event-only objects.
- Use SnapComplete as the sole catalogue and meta-deck source.
- Select the fixed deck from Ranked Infinite, this week, 250+ matches by raw win rate.
- Train only after full compile/test coverage.
- Use cube EV as the primary PPO reward.

## Active Research Findings
- Current engine: 57 released cards, 3 tokens and 27 locations.
- Current action space is fixed at 39 actions and cannot model pending target choices.
- Current PPO uses the same default deck for both players.
- Weekly Ranked Infinite 250+ query returned 53 decks on 2026-11-02.
- Best current deck: `Batroc, Cosmo, FriendlyNeighborhoodCarnage, Hellion,
  HydraStomper, Juggernaut, Kraven, MobiusMMobius, SamWilson, Silk,
  SpiderManBrandNewDay, Vulture`.
- Metrics: 408 matches, 247 wins, 60.54% raw win rate, 34 players, +0.59 cubes/match.
- GPU PyTorch `2.11.0+cu128` is installed and CUDA matrix multiplication works.
- Existing full test suite passes: 83 tests.

## Active Technical Decisions
| Decision | Rationale |
|----------|-----------|
| Immutable raw + compiled SnapComplete snapshots | Reproducible training |
| Safe literal parser, no remote JS execution | Deterministic and safe sync |
| Release gate before compilation | Exclude future and event-only objects |
| Unified IR for cards/tokens/locations | One execution semantics |
| Dynamic pending-choice actions | Correct target selection |
| Strict unresolved blocker | Prevent approximate rules |
| Cube terminal reward | Maximize ladder progression |
| Weekly fixed deck + full Meta opponent pool | Approved training distribution |

## Native Client Reverse Engineering
- Installed client is Unity IL2CPP v31 with `GameAssembly.dll` (108.9 MB)
  and `global-metadata.dat` (29.2 MB).
- Il2CppDumper v6.7.46 completed a read-only metadata/script dump.
- Generated artifacts: `dump.cs` (59.2 MB), `script.json` (178.4 MB),
  `il2cpp.h` (91.6 MB), and `stringliteral.json` (4.8 MB).
- Recovered authoritative classes include `CardDef`, `LocationDef`,
  `CardDefData`, `AbilityDef`, `TriggerAbilityDef`, `OngoingAbilityDef`,
  `AbilitySystem`, and `TriggerAbility`.
- Recovered concrete action classes include `AddCostOngoingAction`,
  `AddPowerOngoingAction`, `DestroyAction`, `BounceToHandAction`,
  `DiscardCardsAction`, and `MultiplyPowerTriggerAction`.
- Recovered trigger classes cover EndOfTurn, StartOfTurn, StartOfGame,
  CardResolved, CardDestroyed, CardDiscarded, CardMoved, CardResurrected,
  LocationMorphed and related events.
- The client contains 408 Addressables bundles, a 17.7 MB Addressables
  `catalog.bin`, and current local `GameState.json` state files.
- Client method bodies are native IL2CPP code; exact effect semantics should be
  recovered through Ghidra/Il2CppDumper scripts rather than inferred from text.

## Active Resources
- Detailed plan: `docs/superpowers/plans/2026-11-02-full-ranked-card-pool.md`
- SnapComplete deck RPC: `https://ytdzngkbndthkutccrkn.supabase.co/rest/v1/rpc/get_deck_snapshot_v4`
- SnapComplete dictionary RPC: `https://ytdzngkbndthkutccrkn.supabase.co/rest/v1/rpc/get_card_dictionary`
- SnapComplete site: `https://snapcomplete.com/play/decks`

---

# Historical Findings: Continuous Ladder MCP Agent

## Requirements
- Continuous ladder must automatically finish one match, record the result, start the next match, and repeat until a stop condition.
- The MVP uses one fixed preconfigured deck.
- Card and location data must come from a current, complete, validated snapshot.
- Card ability text must be indexed structurally and combined with runtime observations to support combo reasoning.
- Combo Memory may learn only from own games and opponent-visible play.
- The model receives visibility-filtered observations and only semantic legal actions.
- Every action is tied to a snapshot and must be verified after execution.

## Research Findings
- The existing repository has passive state parsing, live window/input support, a safety envelope, and a UI controller in `snapbot.collectors` and `snapbot.live`.
- The current live controller chooses from the local engine action mask rather than a live legality layer. Continuous ladder needs a live adapter that does not depend on the limited local card registry.
- `GameState.json` parsing currently depends on `ClientResultMessage`; the live path therefore needs a separate current-state normalizer instead of reusing the completed-episode parser unchanged.
- The untapped.gg latest catalogue returned 791 English cards, 791 Chinese cards with matching `defId` sets, and 230 locations on 2026-10-26.
- Catalogue records contain `defId`, `name`, `description`, `cost`, `power`, `series`, and structured `attributes`.
- Existing `snapbot.cards.Registry` is intentionally limited to implemented engine cards. The new catalogue must be a separate layer rather than replacing this registry.
- Existing user changes are present in `snapbot/collectors/recorder.py`, `tests/test_collector.py`, and `tools/inspect_state.py`; new work must avoid reverting or committing them accidentally.
- The project virtual environment is Python 3.13.11 and currently has none of `mcp`, `openai-agents`, or `openai` installed.
- Current package indexes expose `mcp 2.3.0` and `openai-agents 0.24.0`; `openai-agents 0.24.0` accepts `mcp>=1.19,<3`.
- Official OpenAI Docs show local/private MCP servers connected through `agents.mcp.MCPServerStdio` and `Agent(..., mcp_servers=[server])`, with `Runner.run(...)` owning the model/tool loop.
- MCP package v1's stable `FastMCP` API is the safer implementation target for the pinned-compatible Agents SDK integration.
- The existing `tests/test_live.py` already uses dependency injection for the mouse controller and deterministic dry-run input, which will be reused for action executor tests.
- The live catalogue currently contains 791 card records and 230 location records; one special location has a blank display name and `Ruins` has a blank effect. Both are preserved rather than discarded.
- A successful conditional `304` check must update verification freshness without creating a new catalogue version.

## Technical Decisions
| Decision | Rationale |
|----------|-----------|
| Keep an immutable, versioned catalogue snapshot | Makes card-derived decisions reproducible and avoids partial updates |
| Separate raw ability text from parsed ability structure | Preserves source truth and allows unresolved cards to remain usable |
| Store combo evidence as directed, contextual edges | Prevents simple co-occurrence from masquerading as a synergy |
| Re-observe after every action | Eliminates stale-action replay and blind clicking |
| Persist operational state in SQLite | Supports auditability, recovery, and Combo Memory queries |
| Use dependency injection around client, model, clock, and input | Enables deterministic tests without a live game |
| Pin `mcp>=1.30,<2` and `openai-agents==0.24.0` for the first integration | Keeps the FastMCP server API stable and remains within the Agents SDK's supported MCP range |
| Keep MCP tool business logic outside the transport module | Allows exhaustive tests without spawning a subprocess for every behavior |
| Treat `304` as a successful freshness check | Prevents unchanged upstream data from becoming falsely stale after 24 hours |
| Preserve blank location effects with `description_missing` | Keeps every current object in the catalogue without inventing effect text |
| Use an exclusive lock file around `agent-run` | Prevents concurrent processes from controlling the same game window |

## Resources
- Product specification: `docs/superpowers/specs/2026-10-26-continuous-ladder-mcp-agent-design.md`
- Card source: `https://snapjson.untapped.gg/v2/latest/{en,zh}/cards.json`
- Location source: `https://snapjson.untapped.gg/v2/latest/{en,zh}/locations.json`
- Existing state reader: `snapbot/collectors/client_state.py`
- Existing live adapter: `snapbot/live/agent.py`
