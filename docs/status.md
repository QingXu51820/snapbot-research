# Status

Updated on 2026-11-03 on the local machine (Ryzen 9 8945HX, 32 GB RAM,
RTX 5060 Laptop 8 GB, Windows, Python 3.13.11, torch 2.11.0+cu128).

## Verification

| Check | Result |
| --- | --- |
| `pytest` | Full regression green: 1,516 passed, 4 transformer warnings |
| GPU smoke | CUDA matrix multiplication succeeds on RTX 5060 |
| SnapComplete Ranked entities | 829 |
| Exact compiled and tested DSL objects | 829 / 829 |
| Structurally parsed object texts | 829 / 829 |
| Strictly unresolved effects | 0; training gate open |
| Active snapshot | `5da598d50c64c62e` |
| IL2CPP behavior methods exported | 4,040 / 4,040; decompile failures 0 |
| Fixed deck A | 260 games, 61.54% raw win rate, +0.45 cubes/match |
| Fixed deck B | 279 games, 60.57% raw win rate, +0.55 cubes/match |
| Self-play throughput | 206 games/s (4000 matches, 14 workers) |
| Greedy vs random | 65% win rate, +0.73 cubes/match, 5.8 turns/match |
| IL smoke run | trains, produces `best.pt`, reports top-1/top-3 |
| Full-pool CUDA PPO smoke | 87 samples, one update, CUDA, writes `latest.pt` |
| Two-deck CUDA PPO smoke | 144 samples, 2 updates, fixed decks alternate seats |
| REA toolchain | REA 6.8.0 + Ghidra 12.1.4 + JDK 21 ready |
| Live agent | dry-run only; layout defaults not yet calibrated on a real client |

## SnapComplete full Ranked pool

- SnapComplete is the only catalogue and meta-deck source.
- Card and location effects are parsed exclusively from English descriptions;
  Chinese translations do not participate in rule inference.
- Unreleased cards, unreleased generated objects, Conquest and limited-time
  modes are excluded.
- Released tokens, skills and special objects reachable from Ranked-legal
  parents are included.
- Catalogue activation is fail-closed until all 829 entities have exact effects
  and behavior-test references.
- The active snapshot passes recursive executable-reference validation for card,
  generated-object and location IDs; locally injected generated cards remain
  allowed when every catalogue object is present by its exact ID.
- All 829 objects have a named behavior test. Runtime instrumentation exercised
  every one of the 337 card effect operations and all 46 card/static conditions.
- A parametrized engine smoke pass constructs and queries every active entity,
  executes each declared trigger or location resolution, and checks for
  negative costs, duplicate lane occupancy and invalid board locations.
- One hundred randomized full-pool matches terminate without pending-choice
  deadlocks and preserve the core board/cost invariants.
- Client-derived core capacity behavior is documented in
  `docs/native-core-rules.md`: Hand max 7, Location total max 8, four unit slots
  per player side, and failed zone moves leave the card in its source zone.
- Colossus now blocks negative Power changes; Knowhere blocks direct On Reveal
  execution; Otherworld/Warp World draw discounts expire after the draw turn;
  Sakaar Grand Prix grants its winner Energy on the following turn; and Asgard
  draws the declared two cards.
- `runs/fixed-deck.json` pins the current weekly Ranked Infinite 250+ deck.
- All 12 fixed-deck cards are executable; 50 random-action smoke matches terminate
  successfully with the full fixed deck.
- Dynamic pending-choice actions, deterministic event queues, raw-win-rate deck
  selection, Meta train/test splitting, Moveable actions and CUDA auto-selection
  are implemented.
- Read-only Ghidra export confirms `CardBehaviorDef.Abilities` is the client's
  per-card rule container. The complete behavior-method export, raw assembly,
  hashes and reproduction scripts are retained for native-rule translation.
- Native method translation now covers same-Power token creation for Brood and
  Mister Sinister, opponent-side placement for White Widow, and Widow's Kiss's
  full-location self-destruction.
- Native rule translation also covers last-card-played effects, deck-top cost
  changes, both-player Moveable grants, positional/conditional location auras,
  hand-based End of Turn triggers, Living Tribunal power splitting, and
  filtered Power stealing.
- Native resurrection translation covers discard, destroyed, last-turn and
  cost-grouped graveyard selectors, same-location revival, doubled Power, and
  Galactus's location destruction gate.
- Global location effects now cover per-player deck/hand generation, leftmost
  hand exchange, cross-deck draws, Worldship destruction and both TVA timing
  texts.
- Location mutation effects also cover Daily Bugle cross-hand copies, Great
  Portal high-Power generation, District X deck replacement, Transia board
  permutation and World Forge recurring replacement.
- Scheduled/generated location effects now cover X-Mansion, Sakaar, Mirror
  Dimension, Los Diablos and Noob Dimension.
- Card runtime text copying now covers Iron Lad, Chameleon, Absorbing Man and
  Astral Projection. Hand/deck rules also cover Corvus Glaive, Gwenpool,
  Bastion, Baron Zemo, Baron Mordo and Annihilus.
- Filtered ongoing auras now cover Diamondback, Jack Flag, Victoria Hand,
  Sword of Fu Xi, and Lin Lie's generated Sword chain.
- End of Turn coverage now includes Red Hulk from hand, Isca, Mary Jane,
  Zombie Power Man, Madripoor and Stark Island.
- Cross-location Power coverage now includes Baxter Building, Crown City,
  Clown City and The Nexus.
- Turn-start energy and Moveable coverage now includes both Souper Flow IDs,
  Duck World, New York and Jean Grey School.
- Play-here event filters now cover Titania, Elsa Bloodstone, Echo, Silk and
  Lockheed, including owner, Ongoing, self-exclusion and same-location gates.
- End-of-turn hand flow now covers Thaddeus Ross, Tā Lo, Marvel Boy and Eson.
- Fill/probability location rules now cover The Abbey, White Hot Room,
  Clubhouse and Danger Room.
- Character resurrection and merge semantics now cover Death (Fractured
  Frontier), Blob, Hulkbuster and Agony.
- Generation, copy and movement coverage now includes Maria Hill, Nick Fury,
  Master Mold, Mystique, Magneto and Namora.
- Delayed and merge-last-card coverage now includes Mother Askani, Man-Spider
  and Jessica Jones.
- Hand/deck flow now includes Dragon Lord, Anti-Polar Magneto, Esme Cuckoo,
  Kraglin, Mind Shot and Lamentis-1.
- Luna Snow now creates Ice Cubes on both sides, with Ice Cube's Energy and
  full-side self-destruction behavior tested.
- Event/replay coverage now includes Makkari, Morgan le Fay, Negasonic Teenage
  Warhead, Once And Future and Odin.
- Native random-allocation and discard-listener coverage now includes Kahhori,
  Karen Page, Kluh, Lady Bullseye and Miek.
- Native lowest-Power, hand-lock, side-switch, Spider-Man and global-cost
  coverage now includes The First Ghost Rider, Shanna, The Inversion, Tombstone,
  Spider-Man, Uncle Ben, Red Shift, Zero, Terrax, Toxie Doxie, Wave and the
  Ultron Soul Stone.
- Dynamic Activate actions are now part of the engine, observation, policy action
  encoding and PPO candidate scoring, with once-per-card consumption.
- Activate behavior coverage now includes Jennifer Kale, Hellcow, Black Widow,
  Karima Shapandar, Lasher, Warlock, Fantasticar, Awesome Andy, Black Swan,
  Bullseye, Chamber, Cobra, Danger, Fan Fei, King Eitri, Maverick,
  Scarlet Spider, Spider-Ham, Jocasta, Invisible Woman, Sparky,
  Zombie Captain Marvel and Fenris Wolf.
- Complex Activate lifecycle coverage now includes Araña's post-resolution
  bonus/move, Kid Omega's post-resolution destroy-and-copy power, Lockjaw's
  deck swap, Magus's text copy by unspent Energy, Symbiote Spider-Man's merge
  and copied reveal, and Askani'son's scaling generated-card Cost.
- Objective evaluation is now part of the engine and resolves once when its
  condition is first met. Covered conditions include Power thresholds,
  distinct in-play Powers, high-Cost counts, destruction counts, abilityless
  cards, ended-turn Energy streaks, created-card Cost, On Reveal play counts
  and total in-play Power reduction.
- Runtime transformation/copy coverage now includes Sentry's location
  restriction and Void token, Morph, Polymorph, Sersi, Nightmare, Rogue,
  Rogue Scion of Division, Tao Mandala and Mysterio's Illusion/Power swap.
- Start/End of Turn coverage now includes bonus Energy scaling, increased-Power
  Energy gain, winning-hand buffs, Moveable hand rewards, area affliction,
  once-per-game full-location rewards, Snap movement, random hand cost/power,
  highest-Power hand buffs and Warrior Falls fight resolution.
- Ongoing and play-copy coverage now includes Gorgon, Scorpion Brand New Day,
  Speed, Joaquin Torres, Gladiator, Grand Master, Leader, Shuri and Spider-Sense.
- The analysed Ghidra project produces complete pseudo-C for all 4,040 selected
  behavior methods: 980 behavior static constructors, zero decompile failures
  and zero truncated constructors.
- REA 6.8.0 is installed globally and registered as a Codex MCP server. Its
  native provider is Ghidra 12.1.4 with JDK 21. The retained read-only
  Il2CppDumper exports remain available for fast method-level evidence.
- Native post-card-resolution location rules now cover Black Vortex's random
  6-Cost morph, Crimson Citadel's cross-board random Power steal, Krakoa's
  deck-top Power grant and Tarnax's same-Cost character transform.
- Native Quantum Tunnel now swaps the post-resolution played card with the
  owner's random deck card, resolves the incoming card, and shuffles the deck.
- Native X-Mansion Ruins now destroys a random revealed ally and replaces it
  with the client's strict higher-Cost, same-Cost, then original-definition
  fallback order.
- Native Yashida Base now uses `Card.LatestResolutionOrder` at game end, and
  Valley of the Hand revives destroyed cards whose client previous zone was
  Location or Deck into available slots.
- SnapComplete generated objects now close over both card and location parents;
  `Unrevealed` reveal-indicator locations are excluded from the Ranked pool.
- Native merge/hand/deck families now cover Peni Parker, SP//dr, Phoenix Force,
  Strange Supreme, Surge, Pixie and Mole Man.
- Native location families now cover Destroyed Mansion, Vibranium Mines,
  Lemuria, Valhalla and Time Theater.
- Additional native coverage now includes Essex's Lab, Skrullos, Kvch,
  Hospice, Doctor Octopus Fractured Frontier, Drax Avatar of Life, Loki,
  Zombie Black Cat, Superior Iron Man, Aurora and Mole Man.
- Shared hand-entry triggering now covers The Collector without double-counting
  cards drawn from deck. First-play location constraints now cover both Jean
  Grey and Red Room with the native "if possible" fallback.
- Native reveal/information hooks now cover Galactus First Steps, Punisher War
  Machine, Daredevil and Howard the Duck.
- Native Ongoing composition now executes copied effects for Super-Skrull and
  Moonstone, while Roxxon Plaza, Shang-Chi Master of the Rings and the Ten Rings
  token chain now have executable behavior tests.
- Permanent Power increase events now drive the full Clea, Sebastian Shaw,
  Sub-Mariner and Venus Empowered family without recursive retriggering.
- Native return/discard actions now cover Beast, Black Knight, Blink and
  Boomerang. The engine also tracks next-turn temporary costs and the previous
  play used by Blink.
- The full IL2CPP dump remains available from Il2CppDumper, and the Ghidra
  exporter now also recovers non-`*Behavior` core methods. The exact
  `ZombieHordeAbilityDef.GrowZombieHorde` implementation established the
  one-per-player Horde lifecycle used by the newly translated Horde family.
- Delayed reveals now share one game-end queue used by Dark Dimension, Invisible
  Woman, Supergiant and Malekith.
- Thanos and Infinity Ultron stone families now cover deck injection, delayed
  draw, protection, unrestricted play, six-stone Power, and targeted
  Power/Drone/movement effects.
- Native row core methods establish that card slot index `< 2` is the front row
  and `>= 2` is the back row. Played cards now retain these slot indices, and
  Prodigy's front-card mapping follows the client's slot relationship.
- Front/back-row coverage now includes Captain Carter, Cosmic Ghost Rider,
  Crimson Behemoth, Fin Fang Foom, Mosh Pit, Prodigy, Sandstorm,
  En Sabah Nur and Apocalypse, Celestials' Chosen.
- Discard/destroy history now covers Colonel America, Fantomex and Tahiti.
  Opening-hand snapshots now drive Moira X and Sacred Timeline.
- Celestial Burial Ground and Techno-Organic Virus Infection now use the same
  shared zone history and played-card counters.
- Turn-history and delayed-hand coverage now includes Shou Lao, Star-Lord
  Master of the Sun, Vampire Killmonger and Vampiric Spear.
- Galacta now tracks each turn's first play away from her location; Iron
  Patriot's generated card resolves its conditional discount after the next
  turn's location result.

## Phase checklist

### Phase 0 — perception & data

- [x] Client state reader for the five known files, tolerant JSON prefix parsing,
      `$ref`/`$id` resolution, schema version extraction.
- [x] Recorder: gzip raw snapshots, dedupe by sha256, emit episodes per
      `GameId`, import archived files.
- [x] Episode reconstruction: both boards by `TurnResolved`, own draws/deck,
      snap turns, winner, cubes, concessions, unknown-field reporting.
- [x] Calibration report and text viewer.
- [x] Synthetic fixture + demo data so the pipeline runs without the game.
- [ ] Real client installed and recording verified against ≥100 live matches.
- [ ] Local account id wired into `record --account` for multi-account machines.

### Phase 1 — rules engine

- [x] Turn structure, energy, draws, location reveals, lane capacity,
      simultaneous play with priority-ordered reveal, snap/retreat/stake maths.
- [x] Trigger/effect DSL with validator; all 829 released Ranked objects compiled and tested.
- [x] Baselines (random, greedy), env API, deterministic seeds, 206 games/s.
- [x] Replay-conformance harness (`snapbot conformance`), verified on a crafted
      vanilla match.
- [ ] ≥95% conformance on real recorded matches in the implemented subset.
- [x] Series 2/3/4/5 effects and all released Ranked cards, generated objects and locations.

### Phase 2 — learning

- [x] Canonical action space, tensorizer, entity-transformer policy/value,
      masked behaviour cloning, PPO + GAE, league pool, evaluation.
- [ ] IL corpus from real matches (needs Phase 0 data).
- [ ] Full training runs and acceptance metrics (IL top-1 ≥ 40%, PPO ≥ 50% vs
      greedy) — only smoke runs have been performed.
- [ ] Belief features / effect-text embeddings for unseen cards.

### Phase 3 — live execution

- [x] Window finder, normalized layout, SendInput drag/click with jitter and
      Bezier curves, safety envelope, four deployment modes, verification.
- [ ] Layout calibrated on the real client (resolution/DPI dependent).
- [ ] Assist-mode run over ≥50 real games with ≥99% action success.
- [ ] Semi/auto rollout with session caps and kill-switch drill.

### Phase 4 — full card pool

- [ ] Series 2 → 3 → 4/5 expansion using the documented card workflow.
- [ ] Deck pool from the account's collection + meta list, deck-selection bandit.
- [ ] Continuous retraining and per-series regression gates.

## Next actions (in order)

1. Install the PC client, run `snapbot record`, play a few matches, then run
   `snapbot calibrate` and fix `RuleSpec` where the data disagrees.
2. Add the replay-conformance harness and make it the gate for new cards.
3. Grow the card pool series by series; keep `coverage` and conformance honest.
4. Rebuild the IL dataset from recorded episodes once ≥100 real matches exist.
5. Calibrate the live layout and run assist mode before any automated play.

## Shadow promotion gate (offline)

- Pure no-Snap live candidates are evaluated in shadow mode: the champion
  controls input and the candidate only records its action on the same bridge
  observation.
- The shadow gate requires 1,000 accepted decisions, all 12 Strong Guy cards,
  50 matches, 20 locations, zero candidate illegal actions, no end-turn-with-play
  regression, no hostile-location behavior regression, and exam consistency.
- Promotion manifest construction is fail-closed. It cannot set
  `live_use_allowed=true` until the production floor, exam split, and shadow
  gate all pass independently, and the pure candidate has `strategy=null` and
  `block_snap=true`.
- Offline tests cover the gate thresholds and manifest contract. Real BepInEx
  bridge verification is still required before live promotion.
