# Current Findings: Card Engine Semantic Audit

- Active catalogue `26f7c21cf40a283f` contains 854 entities: 510
  characters, 13 skills, 80 generated cards, and 251 locations.
- The structural audit in
  `tools/audit_card_engine_semantics.py` reports zero missing runtime
  registrations, effect handlers, keyword inferences, or generated-card type
  fields across all 854 entities.
- Sir Percy exposed a broader classifier error: engine branches still treated
  the presence of any static rule as proof of an `Ongoing:` keyword. Sauron,
  Rogue, Tao Mandala, Super-Skrull, Moonstone, Red Onslaught, and
  Onslaught-style doubling now use the declared keyword instead.
- Runtime `kind="card_token"` lost SnapComplete's generated `type`. Sixty-one
  generated character cards and nineteen generated skills are now preserved
  separately, so character targeting, skill triggers, random-skill effects,
  and character resurrection use the right class.
- On Reveal and End of Turn classification now uses actual card keywords,
  including the merged "On Reveal and When Destroyed:" header. Internal setup
  and delayed-resolution triggers no longer make Red Onslaught, Herbie,
  Nebula, Jessica Jones, or Widow's Kiss count as keyword cards.
- Text-copy operations now copy a target's effective copied text instead of
  its raw card identity. For example, Absorbing Man copies the ability that a
  modified card currently has.
- Deep Space ("Card text is disabled here") and Isle of Silence ("Ongoing
  effects are disabled here") are separate runtime operations. Isle of
  Silence now leaves On Reveal, Activate, and non-Ongoing static abilities
  active while disabling keyword Ongoing effects.
- The pure-model candidate tensor now encodes the declared `on_reveal`
  keyword instead of whether the compiled card contains an internal
  `on_reveal` trigger. The live location heuristic now uses the same declared
  Ongoing and On Reveal keywords.

# Current Findings: New Sabah Dump

- Added `runs/new-sabah-dump.deck.json`,
  `runs/new-sabah-dump.strategy.json`, and
  `configs/opponent-libraries/new-sabah-dump-v1.json`.
- The strategy now supports hard lane/cost conditions and explicit lane
  preferences (`nonempty`, `front_row_space`, `most_free_slots`,
  `most_other_free_slots`) while preserving the legacy Shadow King and lane
  preference behavior.
- Engine, BepInEx bridge, live observation and tensorizer now expose both
  current and initial cost. Tensor/global/candidate inputs grew by zero-padded
  channels (60/42/34) and existing checkpoints remain loadable.
- Doctor Doom Doomsday now chooses its Ongoing copy by highest initial Power
  and keeps the copied On Reveal text when no Ongoing target exists.
- Focused tests currently pass: new deck/strategy, cost semantics and
  tensorizer (49); BepInEx/live/training contract (160); deck strategy and
  active Doomsday catalog (105); ML/model/evaluation/opponent library (82).

- `DeckStrategy` already supports per-card `conditional_play` and lane
  preferences, but `_condition_met` only implements Shadow King's
  `min_reset_benefit`. New hard conditions are needed for lane free slots,
  declared-cost hand counts, and other-lane capacity; legacy conditions must
  remain unchanged.
- The tensorizer currently emits 58 token, 40 global and 32 candidate features.
  Both hand tokens and play candidates only receive current `cost`, not the
  declared/initial cost or the discount delta. `load_compatible_state_dict`
  already zero-pads wider input projections, so adding explicit channels is
  checkpoint-compatible.
- The BepInEx plugin's `BATTLE` response currently serializes only
  `CurrentCost`; it has access to `card.DefCost` and must serialize it too so
  live observations expose both costs.
- Doctor Doom Doomsday currently selects the Ongoing copy target by declared
  cost instead of the user-specified highest initial Power.
- There is an existing usable `anti-polar-magneto` packaged model with the same
  eleven non-Fin-Fang cards and strong historical results; it is a useful
  warm-start candidate after the input-width migration.
- The previous Strong Guy run is stopped at completed update 1238; update 1239
  had only begun rollout. Its artifacts remain under
  `runs/capacity-ablation-20261211-controlled-single-v2/baseline`.
- No `new-sabah-dump` deck, strategy, or training directory existed when the
  goal resumed.
- The existing `anti-polar-magneto` deck is not the requested deck: it contains
  `FinFangFoom`, while the requested New Sabah Dump contains
  `DrDoomDoomsday`.
- The engine already distinguishes `MatchState.declared_cost` (initial/declared)
  from `MatchState.cost_of` (currently payable), but the observation and
  tensorizer do not yet expose both values explicitly to the policy.

# Findings & Decisions

## 2026-12-08 Strong Guy New Training Run

- Catalogue `27482d306908bed6` passed 845/845/845 audit coverage and has zero
  training blockers after a freshness sync.
- The current active-location Greedy baseline for the Strong Guy deck is 46.442
  total Power, 2.897 Power/Energy and 43.25% two-lane wins on validation seed
  20261208.
- Stage A is a fresh initialization, not a resume of the old Power/Allocation
  experiments. Snapshot history is recorded every four updates so the history
  opponent category becomes available during the run.
- Stage A update 1 produced 14,805 decisions over 1024 matches. Training remains
  numerically finite with entropy 0.936 and approximate KL 0.0172.
- The current opponent-class counts before any snapshot are 456 self and 568
  calibrated, matching the normalized 30/40 category weights.

## 2026-12-08 External RL Training Contract

- Recent Snap/retreat checkpoints use `stage=power` and `cube_weight=0`.
  Their auxiliary terminal-cube EV is approximately `-0.02-0.06`, so the
  policy has neither a direct terminal-cube advantage nor a calibrated value
  head to replace it.
- `League.sample_opponent` leaves the latest model at weight `0.5` while
  multiplying history and scripted weights by PFSP factors near `0.05-0.13`.
  The observed effective mix is roughly 68% latest, 23% history and 9%
  scripted.
- AutoTavern's strongest transferable result is calibrated training opponents
  with exam libraries kept out of training. Galatea-Core reinforces this with
  explicit rule/history/self opponent quotas and per-opponent-class metrics.
- Validation and promotion must use separate seed sets. The current repeated
  fixed seed is useful for update comparability but cannot establish
  generalization.
- Small one-to-four-update branches are smoke tests. The project should reject
  them as evidence of a learning result and make the recommended larger
  experiment budget explicit.
- Existing DAgger datasets and explicit BC remain useful for bootstrap and
  compatibility. The default same-policy accumulation path must stop being the
  primary learning recommendation.
- The implementation now enforces positive cube weight for cube/Snap-retreat
  training, selects opponent categories at explicit 30/30/40 weights before
  PFSP, records metrics by opponent class, resolves three promotion seeds from
  the validation seed when none are configured, and rejects undersized evidence
  runs.
- BC is now disabled by default in the CLI. Existing BC datasets and weights
  remain compatible when both the dataset and a nonzero coefficient are passed
  explicitly.

## 2026-12-07 Learned Strong Guy Policy Goal

- The refreshed active snapshot is `27482d306908bed6` with 845 entities, 845
  compiled, 845 parsed, 845 tested, 0 unresolved and 0 training blockers.
  Runtime registry contains 611 card-like definitions and 249 locations.
- New entity `DoomWitch` was the only refresh blocker. Native method
  `DoomWitchBehavior.DebuffOtherLocations` filters every location except the
  card's own location and calls `Location.AddPowerForPlayer` for the opponent
  with `-ReducedPower`. The local compiler now maps this to the existing
  `aura_opponent_other_locations` static with amount `-4`.
- The native parity report
  `data/client/native-rule-parity-27482d306908bed6.json` currently records 799
  direct native behavior links, 30 no-effect/passive entities, 16 data-driven
  generic locations and 0 candidate/missing-test/unresolved entities.
- Majestic Wingbeat's runtime was correct at the refreshed +2 Power value; the
  older test hardcoded +3. The native method reads `AddedPower` and
  `ReducedCost` from its CardDef rather than embedding those values.
- Training now has an explicit `allow_end_turn_with_play` contract. When enabled,
  the learner may choose `END_TURN` even while an affordable play is legal,
  which is necessary for learning deliberate passing.
- The 188-location SnapComplete active set is the intended training universe.
  The 249 executable catalogue locations are retained for implementation
  conformance, not uniformly sampled during training.

- The active `data/catalog` snapshot currently resolves to
  `a913e47bdf5d3f7f`, with 610 card-like definitions, 249 locations and all 12
  Strong Guy deck cards executable. The current training gate reports only
  `catalogue snapshot is stale`, so freshness must be repaired before training.
- The live policy still composes `ConfidenceHybridAgent`, AllocationGuard and
  FinalTurnRetreatGuard. Because Strong Guy uses `plays_only=true`, adjusted
  model play actions beat the expert branch; the expert is not an independent
  tactical veto.
- In `runs/autoplay/match-3295.json`, the raw model chose Strong Guy in the
  middle lane and the expert chose the right lane. The location adjustment
  changed the model action to Murderworld in the left lane, and
  `model_plays_only` accepted that worse action. This is direct evidence that
  stacked manual corrections can corrupt an already safer model action.
- The live corpus must learn external and generated cards even with a fixed
  deck because locations can add, copy, transform, recruit or steal cards.
- Training and live decision masks are inconsistent today: live exposes
  `END_TURN` when an affordable play exists, while the training action mask
  generally removes it. A pure model cannot learn deliberate passing under the
  current training contract.
- The model already has entity tokens, dynamic location/card features, global
  state, candidate actions, legal masks, Power/allocation objectives and
  candidate-level final Power, final allocation and terminal Cube heads.
- Current champion evidence is package-heavy: the recorded 800-match gate has
  pure 76.5625% wins and +0.4875 Cube EV, package 81.625% wins and +0.725 Cube
  EV. A model-only replacement must compare against the package, not only the
  earlier champion.
- The latest 10,000-match location audit covers all 249 locations uniformly.
  Older cube-stage sampling blocker evidence is therefore stale and must be
  regenerated under the final training configuration.
- The repository already retains REA 6.8.0, Ghidra 12.1.4, full IL2CPP method
  exports for client 58.15.1, and curated native rules. These should be reused
  before performing another full binary analysis.
- Murderworld is a concrete cross-layer failure: compiler and engine tests
  existed, but no contract test previously required live LocationStrategy to
  understand scheduled destruction. The active catalogue already had the
  correct nested effect; the live strategy silently classified it as neutral.
- The current learned run selects checkpoint 80 for the autonomy candidate:
  pure 60.75% versus 52.1875% on 800 paired matches, while the plays-only
  package is tied at 73.3125% versus 73.625%. Pure policy quality is therefore
  established, but removal of the Snap/retreat expert is not yet justified.
- Moon Girl's hand-size contract is authoritative: cards added by `copy_hand`
  must stop at seven total cards. Violating this produced an exponential
  Stryfe/Moon Girl objective chain with more than 5,000 card instances on turn
  3. The fixed path has a direct regression test and no longer changes rule
  semantics.
- Reproducible evaluation can load the saved 1,030-deck training field from
  `runs/strong-guy-learned-v1/deck_stats.json`. This is the current fallback
  when the live SnapComplete deck endpoint returns no executable meta decks.
- Package DAgger on 21,540 learner-visited states improved pure play strength
  further to 63.375%, but the plays-only deployment package remained slightly
  behind the champion at 72.875% versus 73.625%. The current evidence supports
  the model for card/location choice, but not yet removal of expert
  Snap/retreat or placement safeguards.
- Snap frequency, not card play, is the dominant remaining behavioral gap.
  Across 200 paired matches the original pure model made 193 Snaps versus 103
  for the package champion and also retreated earlier. Restricting PPO to the
  expert continuation/Snap/retreat candidate set improved the standard package
  to 74.625% versus 73.8125%, but the 800-match interval remained inconclusive.
- Fixed confidence thresholds for Snap are not sufficient: lowering Snap
  frequency changed trajectories and often reduced Cube EV. The model needs
  better state-value learning for Snap decisions, not a global frequency cap.
- Counterfactual Snap branches are sensitive to continuation semantics. If the
  wait branch is allowed to Snap again in the same turn, labels mostly describe
  "Snap now versus Snap one action later", producing 925/972 continue labels
  and poor generalization. Suppressing same-turn re-Snap produces more
  meaningful labels but still does not yield a stable interaction-level gate.
- A separate counterfactual Snap head can fit validation labels but does not
  consistently improve new trajectories. This is distribution shift, not a
  masking or serialization defect; future work needs on-policy counterfactual
  iteration or a value model trained on full branch returns.
- One on-policy iteration was completed by collecting fresh counterfactual
  states from the gate policy and retraining on 1,889 combined labels. The
  gate remained useful in validation but not in new trajectories: at
  interaction thresholds it either retained excessive Snap frequency or
  suppressed too many Snap opportunities, reducing Cube EV. The counterfactual
  gate is therefore retained as an experiment, not a deployment policy.
- Scaling counterfactual training to 4,742 states did not resolve closed-loop
  distribution shift. A direct Cube-difference regressor selected a negative
  margin that classified almost every validation state as Snap-worthy; in 100
  interaction matches it Snapped every game and reached only +0.47 Cube EV
  versus +0.96 for the expert package. More counterfactual labels alone are not
  sufficient without a stronger value model and broader state coverage.
- Raw learned plays with expert Snap/retreat scored 73.75% versus 75.6875% over
  800 matches. The current card ordering and placement corrections therefore
  still provide measurable value and cannot be removed yet.
- A 25/75 logit ensemble between the snap-retreat model and the earlier
  checkpoint improved package win rate by +0.8125 points and Cube EV by
  +0.03125 in 800 paired matches, but remained below the required promotion
  gain and statistical interval.
- The current pure policy generalizes across all 188 active locations: a
  188 x 10 stratified panel scored 69.28% versus 56.25% for the champion, with
  stronger Cube EV. The remaining location weaknesses cluster around
  high-complexity mechanics rather than missing catalogue implementations.
- Naively oversampling the ten hardest locations degraded the 200-match local
  gate below 50% win rate. Hard examples need counterfactual or teacher
  supervision rather than simple exposure weighting.

## 2026-12-02 Anti-Polar Magneto Deck

- The supplied deck code decodes to:
  `AntiPolarMagneto`, `ArthurPendragon`, `CalibanHorseman`,
  `CaptainBritain`, `CaptainMarvel`, `DragonLord`, `EnSabahNur`,
  `FinFangFoom`, `Gorr`, `IronLad`, `Jubilee`, and
  `SirPercyBlackKnight`.
- The user explicitly requested that the model/deck be named after
  Anti-Polar Magneto, the 6-Cost 8-Power card.
- The deck's shared plan is to develop 4-Cost or higher cards, use
  Captain Britain and Arthur Pendragon to reward large plays, use
  En Sabah Nur/Caliban/Captain Marvel for lane conversion, and finish with
  Anti-Polar Magneto, Dragon Lord, Fin Fang Foom, Gorr, Iron Lad, Jubilee or
  Sir Percy Black Knight.
- All 12 card definition IDs resolve in the active registry. The catalogue
  audit reports 841/841/841 entities and zero training blockers.
- Focused tests drive the strategy through `DeckStrategy.adjust` and cover
  Captain Britain ordering, Arthur Pendragon lane pairing, En Sabah Nur
  front-row completion and Fin Fang Foom enemy-front targeting.
- BC produced 141,255 decisions across 5,600 match groups. Allocation IL reached
  79.6% action Top-1 on its teacher split.
- Power passed at 90,561 decisions and 8,192 matches.
- Allocation PPO self-play did not generalize, but the allocation IL actor plus
  deterministic strategy and AllocationGuard(12) passed an 800-match external
  gate at 53.88% two-lane wins and 11.52 overkill.
- Cube passed after 123,335 decisions and 12,288 matches.
- Final pure evaluation scored 67.5% wins and +0.586 Cube EV. The guarded
  package scored 73.44% and +0.781 Cube EV. The package gain over the preceding
  allocation package was statistically inconclusive, so the model remains
  usable/live-selectable but not formally promoted.

## 2026-12-01 Strong Guy Current-Location Retrain

- The promoted Strong Guy checkpoint predates the location-semantics update and
  uses 26 token, 20 global and 12 candidate features.
- Current observations provide 58 token, 40 global and 32 candidate features.
  `SnapPolicy.load` can zero-pad the old input projections, but legacy columns
  have no learned weight for the new turn, hand-value, payoff and adjacency
  channels.
- The live deck strategy still includes mechanical base-game overrides that
  overvalue Reed's Lab, Clubhouse, Sacred Timeline, Sanctum Infinitum and
  similar fill payoffs, and treats Hotel Inferno's banish effect generically.
- The new profile evaluator already encodes the user's revised Vormir,
  Brooklyn Bridge, Bifrost, generation-timing, collapse and card-payoff rules.
  The specialist strategy should consume that shared evaluator rather than
  duplicate per-card location rules.
- Strong Guy training/evaluation currently samples the full 249-location
  registry. The retrain must use the 188 executable active locations.
- Shared profile scoring now contributes to Strong Guy's lane choice and the
  two-lane allocation score. This keeps universal location logic in the base
  layer while preserving the deck's card ordering and discard rules.
- The final-turn two-lane planner only overrides normal deck priorities when
  the current board cannot win two lanes and a legal candidate can. It requires
  at least a 0.12 allocation-score gain, preserving established combo order.
- The current-location Strong Guy candidate passes its complete curriculum
  gates, but does not beat the existing champion in the paired gate. It is
  packaged as usable/live-selectable without replacing the current champion.

## 2026-12-02 Bar With No Name Live Diagnosis

- Live match `runs/autoplay/match-1832.json` turn 4 played Strong Guy into
  Bar With No Name while the player already led the least-Power location 1:0,
  raising it to 5:0 and losing the location condition.
- The shared hard constraint only protected a current least-Power lead when a
  positive card crossed from `own <= enemy` to `own > enemy`. It failed when
  the player was already above the opponent, which is also an actively losing
  state.
- Positive-Power cards are now treated as ability-unsafe at Bar With No Name
  whenever `own >= enemy`; low/non-positive fodder remains legal when it can
  preserve or improve the least-Power route.

## 2026-11-30 Generalist Location Reasoning v2

- The pasted location rules were supplied after the previous generalist
  checkpoint and were not present in its training inputs.
- Current model inputs include only eight derived profile features per card or
  location. They do not encode current turn, remaining turns, hand value,
  destroyed-payoff compatibility, adjacent locations, active-location status,
  or hot-location status.
- `LocationStrategy` contains useful dynamic checks, but the generalist model
  is currently a pure `PolicyAgent`; those live-only rules do not otherwise
  train the neural policy.
- `build_locations` currently shuffles every registry location uniformly.
  Tutorial/retired/rare locations therefore have the same draw weight as active
  locations unless a match explicitly supplies a location list.
- The requested rules need both static semantic definition and dynamic features.
  A name-only override cannot express Brooklyn Bridge's turn-5 restriction,
  Vormir's card-payoff tradeoff, Bifrost adjacency, or Grand Central's hand
  forecast.
- SnapComplete's current lifecycle RPC reports 189 active records. All except
  the synthetic `RevealOn1` reveal-countdown state resolve to executable
  locations, giving a 188-location training pool.
- Initial-location sampling must be recorded before the first location reveal.
  Later in-match location replacements are gameplay effects, not sampling
  bias.
- The first Allocation PPO run reduced two-lane wins to 29.5%. Allocation-aware
  teacher labels and allocation-stage IL produced a 41.95% two-lane model;
  applying only low-rate PPO on top preserved a passing 34.75% gate with
  35.281 total Power.
- A 12,032-reset audit of the active sampler produced chi-square 190.79, below
  the 300.8 critical value, after excluding in-match replacements.

## 2026-11-24 Strong Guy Deck

- The supplied deck screenshot and deck text agree on 12 cards: Sunspot, Ant
  Man, America Chavez, Iceman, Squirrel Girl, Blade, Angela, Bishop, Strong
  Guy, Sword Master, Ka-Zar and Blue Marvel.
- The active catalogue resolves all 12 card definition IDs and the compiled
  effects are executable:
  - Sunspot gains Power per unspent Energy at end of turn.
  - Ant Man gains 4 when his side is full.
  - America Chavez gives the deck top +3 Power.
  - Iceman adds +1 Cost to a random opponent-hand card, capped at 6.
  - Squirrel Girl creates a 1-Power Squirrel at each other location.
  - Blade discards the rightmost hand card.
  - Angela gains 1 after another card is played at her location.
  - Bishop gains 1 after each card its owner plays.
  - Strong Guy gains 6 while hand size is at most one.
  - Sword Master discards an odd-cost card from hand.
  - Ka-Zar gives 1-Cost allies +1 Power.
  - Blue Marvel gives other allies +1 Power.
- Current deck-code cards resolve to older base-stat conventions in some local
  assets, but the active compiled catalogue is authoritative: Strong Guy 3/4
  with +6, Sword Master 3/7, Ka-Zar 4/6 and Blue Marvel 5/3.
- The existing `power_head` predicts one state-level Power potential for the
  whole observation. It is not candidate-specific and cannot estimate the
  result of each legal card placement.
- PPO already records the actual state before and after each learner decision,
  so a selected-action post-play total-Power target can be added without
  inventing hidden labels or running many counterfactual simulations.
- The refreshed catalogue `601770edf1a0c195` contains 841 entities, including
  Sir Percy Black Knight. Its hand-size cost reducer is implemented and tested;
  all 841 entities compile, parse and have behavior-test references.
- The current SnapComplete site dropped the old `route-preloads` script in
  favour of `routePrefetch`; the catalogue client now discovers location data
  through the latter.
- The post-play Power head reaches roughly MAE 7.1 and explained variance 0.17
  on the latest rollout, enough to rank candidates but not reliable enough to
  replace the deck strategy as the default lane selector.
- Moving Strong Guy's priority ahead of Bishop and Ka-Zar improved the guided
  1000-match Stage-A result from a failed Power/Energy gate to 51.055 total
  Power and 3.197 Power per Energy.
- Stage A uses only play/end-turn. Its internal evaluation now passes the same
  curriculum action filter and the same deck to both seats; earlier low-Power
  results were caused by evaluation retreats and opponent-deck mismatch.
- Curated Stage B passed its 1000-match external gate with 48.23 total Power,
  47.7% two-lane wins, 0.65 second-lane margin, 8.865 overkill and +0.112 Cube
  EV using the model plus a rule-based overkill guard.
- Curated Cube training completed 156,694 learner decisions and 12,288 matches.
  Its 1000-match external gate passed with 53.07% wins and +0.099 mean cubes.
- The final 800-match paired gate showed the pure Cube model improving win rate
  by 16.06 points over the Allocation champion (95% CI 13.25-19.06 points,
  McNemar p=2.1e-25). The deployment package only improved by 0.5-0.75 points
  with an interval crossing zero, so promotion is still blocked.

## 2026-11-24 Live Allocation DAgger

- The existing live converter already filters rejected actions, groups samples
  by `match_id`, and records terminal cube rewards, but it labels samples with
  the action chosen by the old live policy.
- Existing logs contain 557 terminal matches, 6,901 valid samples and an
  intended-action acceptance rate of 83.38%. They are useful for state-
  distribution diagnostics, not sufficient as the main training volume.
- `PPOConfig.bc_coef` already supports a DAgger/BC auxiliary step. The current
  `behaviour_clone_step` does not discard samples whose label is illegal under
  the stored mask, so one bad label can turn the batch loss into infinity.
- A correct live-data loop records three actions per accepted state: the
  champion action that was executed, the shadow candidate action, and the
  teacher action. Training should prefer the legal teacher action, while
  retaining the executed action for behavior diagnostics.
- Live data should supply real opponent states; simulated PPO remains the
  source of counterfactual action consequences. The promoted live package is
  not changed by this collection path.
- The focused DAgger pipeline, required live regression suite and complete
  repository test suite pass. The active catalogue still audits at
  840/840/840 with zero unresolved entities.
- A real-client shadow run has not yet been performed because `runs/STOP`
  exists and SNAP/autoplay are not running. The next authorized launch must
  verify that one match file contains legal executed/candidate/teacher actions.

## 2026-11-23 Power/Allocation/Cube Rebuild

- The active catalogue is now `4190e8b6d8bf1476`, with 840 entities,
  840 compiled, 840 parsed, 840 tested and zero unresolved entities.
- Catalogue source hashes now ignore fetch timestamps, preventing every
  SnapComplete refresh from invalidating reviewed aliases and overrides.
- The latest copy changes use 123 source-hash-guarded semantic aliases and 29
  explicit overrides. Castle Doomstadt and Yashida Base are treated as real
  semantic changes rather than copied from obsolete rules.
- The active runtime registry has 606 card-like definitions (591 Ranked plus
  15 client-generated tokens) and 249 Ranked locations.
- Every runtime card and location has a strategic profile. The generated
  profile manifest reports 591/591 Ranked cards, 249/249 locations, 840 tested
  catalogue entities and zero invalid sparse rules.
- Spectrum Zoo's baseline over 1000 random-location Stage-A games is 45.481
  final total Power, 2.4648 Power per Energy, 43.5% two-lane wins, and 6.223
  average overkill.
- The original PPO collection path repeated card-spec construction, full legal
  action scans inside observation construction, and location lookups. Removing
  those duplicates plus batching snapshot-policy opponents raised measured
  Spectrum Zoo sampling to about 124-138 learner decisions/second on CUDA,
  above the 10x target relative to the previous ~11 decisions/second.
- PPO now trains power/allocation diagnostic heads, carries reward breakdowns
  and location triplets in rollout arrays, records card-use coverage, and emits
  stage metrics, location sampling, and gate artifacts.
- Curriculum entry is fail-closed: Allocation requires a passed Power gate;
  Cube requires a passed Allocation gate.
- v7 was trained with 18 token and 10 candidate features. The current
  tensorizer supplies 26 and 12, so `strict=False` still failed on same-name
  projection shapes. `SnapPolicy.load` now zero-pads those legacy input
  projections to the current width, preserving all learned columns. The
  original v7 checkpoint remains unchanged and was verified to start the real
  autoplay Python process successfully.
- A formal training rollout exposed unbounded recursion when multiple
  "repeat other On Reveal" cards were present. The repeat handler now uses the
  same once-per-chain guard as Misery, preventing self-referential loops while
  still allowing each distinct source to resolve once per trigger chain.
- CUDA RNG restore required converting checkpoint tensors back to CPU
  `uint8` byte tensors; schema-v2 resume now works after a GPU run.
- The first long Stage-A run exposed a PPO guard bug: KL was computed from the
  already-clamped PPO ratio, so an extreme update could report negative KL and
  evade early stopping. KL now uses the raw ratio, the loss ratio is separately
  capped, and updates stop once the configured target KL is exceeded.

## Session 2026-11-12: Zabu Front-Row Chosen Deck
- The assistant must personally make the opposing side's decisions. A fixed
  `ComboAgent` or model-vs-model league cannot substitute for that requirement.
- Interactive PPO must batch multiple assistant-played matches before updating.
  A one-match 4-cube loss at `5e-5` caused the model to retreat on its first
  decision in the next match; that checkpoint is rejected.
- Batched interactive PPO uses three matches, `2e-5`, ragged-candidate padding
  and mixed-outcome checks before selecting a checkpoint.
- Card-priority rules select the card while preserving the model's lane when
  that lane is legal. Explicit game rules may still override the lane for
  front-row objectives, enemy-front targeting, or same-lane activation.
- Blind first-turn Snaps were the main cube leak: 27 of 28 Snaps in one sample
  occurred on turn 1 with all lanes tied at zero. Snap is now blocked before
  turn 4 and high-confidence Snaps require two lanes plus a total margin.
- The final candidate's three independent evaluations total 500 matches:
  268 wins, 222 losses, 10 draws, 54.69% win rate and `+0.10` mean cubes.
- The assistant personally played 22 simulator matches across evaluation and
  batched interactive updates: 19 wins, 3 losses, net `+23` cubes.
- After the opening random priority, subsequent reveal priority is determined
  by lanes won; if lane wins tie, total Power decides; only a full tie is random.
- Multiple Jocasta cards in one lane must not recursively reactivate each other.
  A per-activation-chain visited set now makes the trigger terminate.
- SnapComplete refresh `2072a6b44b8bf9dd` contains 836 Ranked entities. New
  Lancelot and Mordred effects were added before the snapshot was activated.
- User deck code decodes to: `Zabu`, `CaptainBritain`,
  `DraxAvatarOfLife`, `Warlock`, `ArthurPendragon`, `EnSabahNur`,
  `Doom2099`, `Jocasta`, `IronLad`, `CosmicGhostRider`, `DrDoom`,
  `AntiPolarMagneto`.
- Active catalogue `2072a6b44b8bf9dd` contains all 12 cards as released,
  Ranked-legal, executable definitions.
- Exact effects used by the strategy:
  - Zabu discounts each 4-Cost card in deck by 1.
  - Captain Britain buffs each later 4+ play by 1 and discounts a random hand
    card by 1.
  - Drax Avatar of Life gains 3 at End of Turn against a higher-Power opponent
    play, then may move to that card if winning its destination.
  - Warlock discounts random hand cards once per unspent Energy on Activate.
  - Arthur Pendragon pulls a free Excalibur to its location; Excalibur gives
    the owner's 4+ cards +2.
  - En Sabah Nur transforms after every location has a full two-slot front row
    into the 4/8 Apocalypse, Celestials' Chosen.
  - Doom 2099 adds a DoomBot 2099 at End of Turn only when exactly one card was
    played. DoomBot 2099 buffs other DoomBots and Doctor Doom.
  - Jocasta Activate triggers other Activate cards in its lane without using
    their Activate uses, making Warlock the primary partner.
  - Iron Lad copies the current deck-top text; its value is composition- and
    order-dependent, not a fixed combo line.
  - Cosmic Ghost Rider removes text from front-row enemies at its location.
  - Doctor Doom adds 5-Power DoomBots to the other locations.
  - Anti-Polar Magneto places one 3- or 4-Cost hand card at each other location.
- Engine row order is authoritative: slot index `< 2` is front row and `>= 2`
  is back row. Placement therefore controls future front-row completion.
- Existing `DeckStrategy` already supports ordering, hard card requirements,
  turn deadlines and generic lane preferences, but lacks turn-specific card
  priorities, activation profitability rules, exact-one-play protection and
  placement cues that inspect enemy rows, front rows or same-lane partners.
- The prior checkpoint is not a valid warm start because card vocabulary size
  and IDs change. Train a fresh policy on the new fixed deck.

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
- Client version is `58.15.1`. `GameAssembly.dll` SHA-256 is
  `62470EAB01B9B3DDF8D7C2F5DD83A276FB1F40E9A5B0C26FD52B682359F4C19B`;
  `global-metadata.dat` SHA-256 is
  `29BAE4AFB1D97FE776BE829F13391FCB2B17F504300C032141EA3F61544AAD9A`.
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
- Ghidra selective decompilation works without analysing the whole DLL. The
  first pass exported 850 behavior-list/infrastructure methods, and the second
  pass exported 4,040 `*Behavior` methods with zero decompile failures.
- There are 752 card-behavior classes and 227 location-behavior classes in the
  metadata. `CardBehaviorDef.Abilities` is the per-card rule container, and
  `CardBehaviorDefList.Create<Card>()` links each card to its behavior class.
- Ghidra misidentifies IL2CPP write-barrier thunks as unconditional branches in
  some static constructors and removes the subsequent blocks. The raw
  instruction stream remains intact; the exporter now supports fixed function
  extents and assembly output for cross-checking those cases.
- Running the exporter against the saved full-analysis project resolves the
  write-barrier thunks. The resulting full-analysis export has 4,040/4,040
  successful bodies, including 980 complete behavior static constructors and
  zero remaining truncation warnings.
- Native method mapping confirmed:
  - `BroodBehavior.AddBroodlings` creates `TokenCount` Broodlings with
    `GetPowerWithModifiersOnly`.
  - `MrSinisterBehavior.AddClone` creates one Sinister Clone with the same
    current-Power modifier.
  - `WhiteWidowBehavior.AddCard` creates Widow's Kiss for
    `Player.GetOpponent` at White Widow's location.
  - `WidowsKissBehavior.DestroyIfFull` checks the current location with the
    card owner's player, then calls `Game.DestroyCard`.
- The latest SnapComplete candidate has 831 Ranked objects, 396 exact
  implementations and 435 unresolved effects. It remains inactive because the
  training gate is correctly blocking PPO.
- Additional native groups translated from method bodies include:
  - `Player.LastCardPlayed` copy/move semantics for Frigga and Ghost-Spider.
  - `Deck.GetTopCard` plus permanent cost assignment for Hydro-Man.
  - Cloak's cross-player location moveability grant.
  - conditional per-location power for Mojo, Orka, Omega Red and Ms. Marvel.
  - End-of-turn hand resolution for Black Cat and Moondragon.
  - Living Tribunal's rounded raw-total distribution across all locations.
  - Cassandra Nova and Dragon of the Moon filtered permanent Power stealing.
- Named-card owner auras now resolve against the target definition; this fixed
  the previous source/target mix-up and restored DoomBot 2099 and Ozymandias.
- The latest SnapComplete candidate has 831 Ranked objects, 412 exact
  implementations and 419 unresolved effects. The training gate remains closed.
- Native resurrection selectors are distinct and now represented separately:
  Ghost Rider uses the discard pile, Firelord merges discard/destroyed with a
  3-Cost filter, Elixir filters by previous-turn destruction, Hela revives one
  random card per distinct discarded Cost, and Adamantium Infusion filters by
  previous location plus revealed state before doubling the highest Power.
- The latest SnapComplete candidate has 831 Ranked objects, 418 exact
  implementations and 413 unresolved effects. The training gate remains closed.
- Global location methods use ordered per-player resolution. The translation
  now covers Subterranea rocks, Hub random cards, Triskelion hand filling,
  The Peak leftmost-card exchange, Weirdworld cross-deck draws, Worldship
  location destruction, and both TVA text/timing variants.
- The latest SnapComplete candidate has 831 Ranked objects, 426 exact
  implementations and 405 unresolved effects. The training gate remains closed.
- Additional location mutation coverage includes simultaneous cross-hand copies
  for Daily Bugle, filtered 10+ Power generation for Great Portal, 10-card deck
  replacement for District X, whole-board permutation for Transia, and recurring
  other-location replacement for World Forge.
- The latest SnapComplete candidate has 831 Ranked objects, 431 exact
  implementations and 400 unresolved effects. The training gate remains closed.
- Scheduled location translation now supports fixed/relative turn staging,
  random board placement, location copying and ruin conversion. Noob Dimension
  uses the Series field to generate zero-cost Series 1 cards for both players.
- The latest SnapComplete candidate has 831 Ranked objects, 436 exact
  implementations and 395 unresolved effects. The training gate remains closed.
- Runtime card text copying is represented by a copied-definition reference and
  merged at rule-view time, so Iron Lad, Chameleon, Absorbing Man and Astral
  Projection reuse the target's actual triggers/statics without changing their
  base cost or Power.
- The latest SnapComplete candidate has 831 Ranked objects, 446 exact
  implementations and 385 unresolved effects. The training gate remains closed.
- Auras can now filter by negative or increased Power, creation-in-hand origin,
  and same-location named-card requirements. This covers Diamondback, Jack Flag,
  Victoria Hand, Sword of Fu Xi and Lin Lie.
- The latest SnapComplete candidate has 831 Ranked objects, 451 exact
  implementations and 380 unresolved effects. The training gate remains closed.
- End-of-turn resolution now includes hand cards, live lane winner/loser
  conditions, moved-this-turn tracking, highest-Cost location filters and
  one random hand cost reduction per player.
- The latest SnapComplete candidate has 831 Ranked objects, 457 exact
  implementations and 374 unresolved effects. The training gate remains closed.
- Cross-location location effects are now part of `lane_power`: winner bonuses
  can target all other locations or adjacent locations, loser bonuses target
  adjacent locations, and The Nexus projects its player's location Power to the
  remaining locations.
- The latest SnapComplete candidate has 831 Ranked objects, 461 exact
  implementations and 370 unresolved effects. The training gate remains closed.
- Turn-start effects now include per-player snapped Energy, winner Energy,
  destination-limited New York movement and unrestricted Jean Grey School
  movement for cards present at turn start.
- The latest SnapComplete candidate has 831 Ranked objects, 466 exact
  implementations and 365 unresolved effects. The training gate remains closed.
- `when_card_played_here` now supports event-location, trigger-self exclusion,
  event-owner and Ongoing-card filters. This corrected Silk and enabled Titania,
  Elsa Bloodstone and Echo; Lockheed uses the same turn's one-Cost play record.
- The latest SnapComplete candidate has 831 Ranked objects, 470 exact
  implementations and 361 unresolved effects. The training gate remains closed.
- Hand/resource flow now covers first qualifying 10+ Power draw, one random
  hand card for each player, three random one-Cost cards, and Eson moving only
  a card created in hand to its location.
- The latest SnapComplete candidate has 831 Ranked objects, 474 exact
  implementations and 357 unresolved effects. The training gate remains closed.
- One-shot location flags now distinguish first-to-two, first-to-fill and
  per-player fill rewards. Danger Room uses a fresh seeded random roll for each
  card played at that location.
- The latest SnapComplete candidate has 831 Ranked objects, 478 exact
  implementations and 353 unresolved effects. The training gate remains closed.
- Card kind is retained by the Registry so resurrection can distinguish skills
  from characters. Merge operations now remove the absorbed object from play
  while preserving its Power contribution on the target.
- The latest SnapComplete candidate has 831 Ranked objects, 482 exact
  implementations and 349 unresolved effects. The training gate remains closed.
- Random card generation now respects `count` in addition to cost filters.
  Ongoing text copy uses the same runtime definition view as other copy effects,
  while enemy movement uses actual 3/4-Cost filters.
- The latest SnapComplete candidate has 831 Ranked objects, 488 exact
  implementations and 343 unresolved effects. The training gate remains closed.
- Delayed triggers can bind to a specific future turn and inspect that turn's
  location play history. Last-played merge supports direction-sensitive merging
  followed by source Power doubling.
- The latest SnapComplete candidate has 831 Ranked objects, 491 exact
  implementations and 340 unresolved effects. The training gate remains closed.
- Hand/deck operations now distinguish copying a deck card from moving the
  original, apply permanent assigned Cost/Power, branch on banished top-card
  cost, and draw before clearing remaining decks for Lamentis-1.
- The latest SnapComplete candidate has 831 Ranked objects, 497 exact
  implementations and 334 unresolved effects. The training gate remains closed.
- Luna Snow generates an Ice Cube on both sides. Ice Cube's existing catalogue
  entry now has explicit Start of Turn Energy gain and full-side destruction.
- The latest SnapComplete candidate has 831 Ranked objects, 498 exact
  implementations and 333 unresolved effects. The training gate remains closed.
- Play-here triggers can enforce character-only and once-per-game filters.
  End-of-turn hand cards can jump directly to play, and Odin can invoke other
  cards' On Reveal handlers without a fixed-card special case.
- The latest SnapComplete candidate has 831 Ranked objects, 503 exact
  implementations and 328 unresolved effects. The training gate remains closed.
- Native decompilation establishes that Kahhori assigns one random target per
  card currently in hand; Karen Page selects one revealed character at each of
  Costs 1, 2 and 3; Kluh uses each player's own distinct in-play Costs to reduce
  random positive-Cost hand cards; Lady Bullseye takes distinct revealed enemies
  up to unspent Energy plus one; and Miek listens only to its owner's discards,
  then grants itself next-turn Moveable.
- The latest SnapComplete candidate `99561321efa5fb27` has 831 Ranked objects,
  508 exact implementations and 323 unresolved effects. The training gate
  remains closed.
- REA 6.8.0 is installed globally and registered with Codex. Its native analysis
  provider is Ghidra 12.1.4 on JDK 21. REA successfully parsed the installed
  IL2CPP metadata header; the full inventory exceeds its fixed 64 MiB report
  allowance, so the retained Il2CppDumper/Ghidra exports remain the fast path.
- Additional native rules now cover lowest-Power selection, hand locking,
  side switching, Spider-Man pairing, Rock insertion, next-card silencing,
  global cost caps and full-location rewards.
- The latest SnapComplete candidate `d2f42094529e7434` has 831 Ranked objects,
  532 exact implementations and 299 unresolved effects. The training gate
  remains closed.
- Activate is not a passive trigger family: the client exposes it as a player
  action. The engine now emits dynamic Activate candidates, consumes each
  card's Activate once, preserves non-consuming chained activation for Jocasta,
  and carries the action through tensorization and PPO without a fixed 39-slot
  restriction.
- The latest SnapComplete candidate `002b337bc11be2c2` has 831 Ranked objects,
  563 exact implementations and 268 unresolved effects. The training gate
  remains closed.
- Post-card-resolution hooks now support bonuses, destruction, movement and
  deck replacement after the played card's own reveal finishes. This preserves
  client timing for Araña, Kid Omega and Lockjaw instead of applying effects at
  drag time.
- The latest SnapComplete candidate `699dcb05acb17e41` has 831 Ranked objects,
  569 exact implementations and 262 unresolved effects. The training gate
  remains closed.
- Objectives are evaluated after game-state changes and marked complete before
  their effects run. This supplies reusable one-shot progression semantics for
  the Horseman and related cards without treating their counter text as a
  display-only field.
- Dynamic text-copy resolution now reads the effective copied specification in
  `run_effects` and trigger discovery, so copied On Reveal/Activate behavior
  executes rather than only changing displayed text.
- The latest SnapComplete candidate `78d1801c4908dc6f` has 831 Ranked objects,
  578 exact implementations and 253 unresolved effects. The training gate
  remains closed.
- Transformation now preserves owner/location while replacing card identity or
  copied text as appropriate. This distinguishes full-copy Morph from
  text-only steals and prevents copied abilities from remaining stale.
- The latest SnapComplete candidate `0a092da108e1d690` has 831 Ranked objects,
  587 exact implementations and 244 unresolved effects. The training gate
  remains closed.
- Start/End of Turn operations now share current-card Power, hand movement,
  once-per-game flags, location capacity and Snap history rather than being
  standalone approximations.
- The latest SnapComplete candidate `f53d0c24c63c26ec` has 831 Ranked objects,
  598 exact implementations and 233 unresolved effects. The training gate
  remains closed.
- Ongoing modifiers now participate directly in effective Cost and Power
  calculations, while pre-resolution next-card effects expire when the next
  play targets a different location.
- The latest SnapComplete candidate `443bece24dc17035` has 831 Ranked objects,
  607 exact implementations and 224 unresolved effects. The training gate
  remains closed.
- Game Start recovery now distinguishes ordinary start triggers from
  observation and setup effects. Native methods create and shuffle derived
  cards before the opening draw, while Uatu only expands the owning player's
  observation and does not alter location reveal timing.
- Agamotto's native implementation enumerates every `AllTokens()` definition
  rather than relying on display text; the current English catalogue resolves
  those to the four Ancient Arcana. Temporal Manipulation permanently adds
  Power to every owned Agamotto and moves out-of-play copies to hand.
- The latest SnapComplete candidate `267bb680b223950c` has 831 Ranked objects,
  612 exact implementations and 219 unresolved effects. The training gate
  remains closed.
- `after_card_resolved` is now a shared client-aligned hook used by Nicholas
  Scratch, Werewolf By Night, Xorn and Ezekiel Sims. It runs after the played
  card's reveal resolution rather than at drag/staging time.
- Movement listeners now distinguish first qualifying events per turn for
  Hercules and Scream, and Redwing can bind a random hand card to its previous
  location without replaying that card's On Reveal.
- Location reveal timestamps are retained so one-turn effects such as
  Fractured Frontier expire without affecting later turns. Scheduled location
  effects now cover Cave of The Dragon, Celestial Circuit, Genosha, Rocket Pad
  and Starlight Citadel.
- The latest SnapComplete candidate `91c4467400ba6b98` has 831 Ranked objects,
  638 exact implementations and 193 unresolved effects. The training gate
  remains closed.
- `after_any_card_destroyed` now exposes the destroyed card and its former
  location to hand/deck listeners. Angel can replace it directly, while
  Firehair temporarily copies and executes the destroyed card's On Reveal
  without permanently acquiring its text.
- Marrow's seven-point affliction is resolved as seven random one-Power hits,
  matching the client's with-replacement split rather than an even partition.
- The latest SnapComplete candidate `069b1bf864904706` has 831 Ranked objects,
  644 exact implementations and 187 unresolved effects. The training gate
  remains closed.
- Game-end effects now resolve before the terminal winner and cube result are
  computed. They are skipped on retreat and artificial truncation, while
  normal turn-limit and location-triggered endings evaluate movement, deck
  jumps and hand discard-power changes first.
- Captain Marvel and Martyr simulate candidate moves against the final scoring
  rules before relocating. M'Baku selects the lowest-Power open location using
  the owner's current location Power.
- The latest SnapComplete candidate `e2cb9ba9195f93c8` has 831 Ranked objects,
  648 exact implementations and 183 unresolved effects. The training gate
  remains closed.
- Snap-sensitive locations resolve at end of turn using the player's recorded
  Snap turn, matching the client's staged-option lifecycle. This now covers
  card displacement, highest-Power relocation, top-deck copying and
  destroy-at-plus-one-Cost replacement.
- The latest SnapComplete candidate `ea27b87d3ee4fa12` has 831 Ranked objects,
  652 exact implementations and 179 unresolved effects. The training gate
  remains closed.
- Kamar-Taj is implemented as a location-level repeat modifier on the existing
  deterministic On Reveal queue. Hand swaps change both physical hand lists and
  card ownership, while temporary play limits are keyed to the activating turn.
- The latest SnapComplete candidate `44b885bc62691e3c` has 831 Ranked objects,
  658 exact implementations and 173 unresolved effects. The training gate
  remains closed.
- Astral Plane copies are scheduled relative to the reveal turn and preserve
  the source card in hand. Stark Industries distributes Power as independent
  one-point random rolls over all revealed cards at the location.
- The latest SnapComplete candidate `b14354742a4fdf12` has 831 Ranked objects,
  662 exact implementations and 169 unresolved effects. The training gate
  remains closed.
- Native `PostCardResolvedTrigger` bodies now cover four one-shot location
  families without text inference:
  - Black Vortex filters random base-Cost-6 definitions and morphs the resolving
    card without modifiers.
  - Crimson Citadel selects one revealed enemy anywhere and steals permanent
    Power onto the resolving play.
  - Krakoa adds the resolving card's current Power to its owner's current top
    deck card.
  - Tarnax applies to every resolved character and morphs it into a different
    random character with the same base Cost.
- The latest SnapComplete candidate `846331c589a76bfa` has 831 Ranked objects,
  666 exact implementations and 165 unresolved effects. The training gate
  remains closed.
- Native action recipes now cover Beast's next-turn return cost, Black Knight's
  one-shot Ebony Blade creation, Blink's previous-play deck swap, and
  Boomerang's return/Activate hand steal.
- Generated-object and destruction templates now cover Project Unicorn,
  Sanctuary II, Valentina, Weapon X Wolverine, Ultron and Power Shot.
- A shared delayed-reveal queue now resolves Dark Dimension, Invisible Woman,
  Supergiant and Malekith cards before final scoring.
- The retained Il2CppDumper output and saved Ghidra project also export core
  methods outside `*Behavior`. `ZombieHordeAbilityDef.GrowZombieHorde` confirms
  that a player has one Horde across all locations; existing Hordes all gain
  Power, and a new Horde is spawned only when none exists.
- The Zombie Horde family now covers The Hunger, Zombie Nova, Giant-Man,
  Mister Fantastic, Scarlet Witch, Sentry, Venom, Blade, The Deadlands,
  Survivors Camp and Undead Metropolis.
- Thanos and Ultron Infinity Stone rules now cover the six-stone game-start
  shuffle, Soul/Space protections, Power Stone's completed-stone bonus,
  Infinity Ultron's two-stone generation, and the targeted
  Power/Reality/Space stone effects.
- The latest SnapComplete candidate `20f6a47870e58515` has 831 Ranked objects,
  707 exact implementations and 124 unresolved effects. The training gate
  remains closed.
- Exported core `Location.IsCardInFrontRow` / `IsCardInBackRow` methods confirm
  that front row is card slot indices 0-1 and back row is indices 2-3. New
  cards append after the last occupied client slot.
- Front/back-row rules now cover Captain Carter, Cosmic Ghost Rider, Crimson
  Behemoth, Fin Fang Foom, Mosh Pit, Prodigy, Sandstorm, En Sabah Nur and
  Apocalypse, Celestials' Chosen.
- The latest SnapComplete candidate `1c35dd7555b5fa4a` has 831 Ranked objects,
  716 exact implementations and 115 unresolved effects. The training gate
  remains closed.
- Distinct discard turns now drive Colonel America; Tahiti reacts to location
  discard/destroy zone departures; Fantomex consumes both discard and destroy
  history; opening-hand snapshots drive Moira X and Sacred Timeline.
- Celestial Burial Ground and Techno-Organic Virus Infection are now executable
  from their native same-Cost replacement and played-card counter semantics.
- The latest SnapComplete candidate `d17a93b589e3dce7` has 831 Ranked objects,
  723 exact implementations and 108 unresolved effects. The training gate
  remains closed.
- Shou Lao now counts distinct turns with at least two played cards; Star-Lord
  Master of the Sun counts ended turns with excess Energy; Vampire Killmonger
  generates and scales through the native Vampiric Spear hand steal.
- The latest SnapComplete candidate `8bd146f1bd08be6b` has 831 Ranked objects,
  727 exact implementations and 104 unresolved effects. The training gate
  remains closed.
- Galacta now uses a per-turn first-other-location marker, and Iron Patriot
  schedules its generated card's cost discount against the next turn's
  location winner.
- The latest SnapComplete candidate `e2296c5777dc41a4` has 831 Ranked objects,
  729 exact implementations and 102 unresolved effects. The training gate
  remains closed.
- The current SnapComplete candidate `059ec48ff6947387` has 831 Ranked objects,
  733 exact implementations and 98 unresolved effects. The training gate
  remains closed.
- SnapComplete location assets also contain `RevealOn1/2/3` with display name
  `Unrevealed`; these are reveal-countdown UI states, not playable locations.
  The candidate pool now excludes them.
- The current SnapComplete candidate `63355048a6a71424` has 829 Ranked objects,
  746 exact implementations and 83 unresolved effects. The training gate
  remains closed.
- The current SnapComplete candidate `30197490a98073da` has 829 Ranked objects,
  756 exact implementations and 73 unresolved effects. The training gate
  remains closed.
- The current SnapComplete candidate `26747952bd3742cc` has 829 Ranked objects,
  759 exact implementations and 70 unresolved effects. The training gate
  remains closed.
- The current SnapComplete candidate `f6a1eeb22b5a983e` has 829 Ranked objects,
  767 exact implementations and 62 unresolved effects. The training gate
  remains closed.
- The current SnapComplete candidate `cebbbe54d60d6300` has 829 Ranked objects,
  772 exact implementations and 57 unresolved effects. The training gate
  remains closed.
- Client method bodies establish that post-resolution location triggers require
  a card actually played at that location; cards later resolved into the same
  zone do not re-enter that trigger. Quantum Tunnel therefore swaps once.
- The installed client exposes `Card.LatestResolutionOrder` for Yashida Base
  and maps `ZoneId.Deck = 1`, `ZoneId.Location = 3`. Valley of the Hand uses
  exactly those two previous-zone values before shuffling revive candidates and
  filling available card slots.
- X-Mansion Ruins compares definition Costs, not modified current Costs. Its
  replacement order is strictly higher Cost, then equal Cost, then the original
  card definition when neither pool is available.
- SnapComplete runtime records expose generated parents in `parentCards` and
  `parentLocations`. The adapter previously ignored the latter, incorrectly
  dropping `Vibranium` even though `DestroyedMansion` and `VibraniumMines` are
  released Ranked locations. Location parents are now included in closure.
- Native Destroyed Mansion creates one Vibranium in each player's hand and one
  Rock at the location. Native Vibranium Mines creates three Vibranium cards in
  the played card owner's deck and then shuffles it.
- Native merge events apply to both the absorbed card and its surviving target.
  This establishes Peni Parker's next-turn Energy, Phoenix Force's permanent
  Moveable grant, and Strange Supreme's +2 Power from any merge involving it.
- Surge stores the exact deck-top card it modified and repeats only after that
  card is played and resolved. Pixie shuffles base Costs only among cards that
  both remain in deck and started there. Mole Man banishes the top card before
  creating Rocks whose base Power is the banished card's Cost.
- Essex's Lab distributes the signed Power of a random destroyed card one point
  at a time among the remaining revealed cards on that same side. Drax compares
  opponents' revealed characters played that turn, buffs before simulating the
  destination lane, and only moves when the simulated lane is winning.
- Loki uses the opponent's recorded starting deck rather than their current
  deck. Kvch generates a distinct random Activate card for each player at the
  location, and Skrullos transforms only revealed cards there at end of turn 4.
- Hospice doubles net Power changes at the location; Superior Iron Man doubles
  its own Cost reductions and net Power increases. Aurora independently applies
  one random ally buff for each of On Reveal, Ongoing, Activate and End of Turn
  at every location.
- Hand-entry events are captured at the outer effect interpreter boundary:
  newly created/moved cards count, while cards whose pre-effect zone was Deck do
  not. This implements The Collector without firing on ordinary draws.
- Jean Grey and Red Room share a first-play constraint. Alternate locations are
  illegal only when at least one hand card can legally be played at a required
  location, preserving the client's "if possible" condition.
- Galactus First Steps uses a `PreCardResolved` event so it can mark the next
  same-owner character before reveal, including while Galactus is in hand.
- Punisher War Machine marks a random empty location when drawn and resolves its
  objective when that location is won, adding Max Energy without adding current
  Energy.
- Super-Skrull and Moonstone are implemented below the individual effect code:
  `_spec_of` synthesizes copied static effects, so all existing cost, power,
  movement and restriction consumers automatically see the copied Ongoing
  behavior.
- Roxxon Plaza exposes paid move actions even for cards without Moveable. The
  one-Energy cost is charged only when the card is not using a free Moveable
  action.
- Post-permanent-Power-increase events compare `power_delta` at the outer effect
  boundary. A dispatch guard prevents Empowered reactions from recursively
  retriggering themselves, while subsequent hand-entry reactions remain active.
- The verified export is stored under
  `data/client/native-rules-58.15.1/`: 4,040 pseudo-C bodies and 4,040 matching
  assembly reports plus the complete full-analysis pseudo-C export.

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
- SnapComplete snapshot `5da598d50c64c62e` contains 829 active released Ranked
  objects. All 829 compile, have behavior-test references and pass the audit
  with zero unresolved effects or training blockers.
- The training gate recursively resolves every `card_def_id`, `card_def_ids`,
  `next_def_id` and `location_def_id` against the runtime registry. It also
  checks each catalogue ID by exact key, so locally injected generated cards do
  not create a false count mismatch.
- Native `KateBishopBehavior.AddArrows` takes two distinct objects from the
  card's `Card_AllTokens` pool. Native `InfinityUltronBehavior.AddStones` repeats
  that removal-based random selection `TokenCount` times.
  `CloningVatsBehavior.CreateCopy` creates the copy from the just-resolved
  source card rather than a synthetic card-definition name.
- Object-level behavior tests now name all 829 active released Ranked objects.
  Runtime instrumentation confirms execution of all 337 card effect operations
  and all 46 card/static conditions.
- A second parametrized pass constructs every active card and location through
  the public engine and checks cost, power, play/move legality, trigger or
  location resolution, non-negative costs, unique lane membership and valid
  board locations. All 829 entities pass.
- One hundred seeded random-action matches using the current fixed deck and full
  Ranked registry terminate within the engine step limit with no pending-choice
  deadlock, negative cost, duplicate lane membership or invalid board location.
- Native `GameConstants..cctor` sets Hand capacity to 7 and the base Location
  capacity to 8 total. The location's front/back slot layout yields four unit
  slots per player side. `Zone.MoveCard` checks `HasEmptyCardSlot` before doing
  any source-zone mutation, so a full-hand draw or return leaves the card in its
  source zone.
- Current two-deck self-play uses deck A and deck B from SnapComplete weekly
  Ranked-Infinite 250+ data, alternates their player seats, randomizes all three
  locations from the full Ranked pool, and keeps the current policy as opponent.
- The expanded behavior suite exposed and corrected five rule issues: Colossus
  accepted negative Power changes, Knowhere did not block direct On Reveal
  resolution, Otherworld/Warp World discounts persisted after their draw turn,
  Sakaar Grand Prix's Max Energy reward was erased by the next turn reset, and
  Asgard ignored its compiled two-card draw count.
- The local client currently has no complete historical match payloads:
  `GameState.json` is an empty idle game, player logs contain no
  `TurnResolved`/`ClientResultMessage` records, and `data/raw` contains only
  four small 2026-09-12 startup snapshots. The planned 100-match live
  conformance corpus therefore cannot be reconstructed from local files.
- English descriptions drive rule inference. Client IL2CPP/Ghidra evidence is
  retained under `data/client/` for exact native values, trigger timing,
  generated-object lists and special-case ordering.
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

## Growth-card training findings

- Immediate post-play Power is insufficient for Bishop, Angela and Sunspot.
  Their action value includes future card plays, future lane allocation and
  whether the hand can be emptied for Strong Guy.
- PPO already uses terminal Cube return, but long-horizon credit is sparse. The
  existing candidate Power head is supervised on the immediate post-action
  state rather than the completed episode.
- Hand-written priorities fix observed failures but cannot evaluate arbitrary
  states, locations and opponent boards.
- The first repeatable implementation will train candidate-level full-episode
  targets: final own Power, final allocation potential and terminal Cube.
- Hard legality and irreversible-risk filters remain separate from the learned
  ranker. The ranker only chooses among actions that survive those filters.
- The first full-episode-target experiment produced weak long-horizon metrics:
  final Power EV 0.0005, allocation EV -0.0798 and terminal Cube EV -0.773.
  Adding the growth reranker reduced the same-checkpoint package from 68.25%
  to 66.625% on a 400-match paired panel. It was rejected.
- The next required escalation is counterfactual top-k branch rollouts: clone
  the training environment, evaluate each safety-filtered candidate with the
  same continuation policy, and supervise the candidate heads with those
  branch outcomes.

## Active Findings: Venus/Nico/Thanos Prior Task (2026-11-04)

### Deck and Rules
- Fixed deck: Kitty Pryde, Nebula, Spider-Ham, America Chavez, Nico Minoru,
  Nightcrawler, Adam Warlock, Marvel Boy, Venus, Jane Foster Fractured
  Frontier, Elsa Bloodstone, Thanos Fractured Frontier.
- Venus only adds value when allied cards receive permanent Power increases.
  Marvel Boy, Jane Foster, America Chavez and suitable Nico outcomes are the
  deck's primary enablers.
- Marvel Boy can buff three 1-Cost cards at End of Turn. A same-turn opening
  with Marvel Boy and Venus should prefer Marvel Boy when its buff can fire;
  Venus follows on the next available turn rather than being treated as a
  standalone body.
- Nico's spell rotates at turn start while she remains in hand. The prior must
  evaluate the current spell, not a fixed card identity.
- Nico outcomes: Demon, destroy-and-draw-two, move right, +2 Power, replace
  location, copy after resolution, double Nico's Power.
- Nightcrawler's one Move should be preserved for blocked/awkward locations or
  filling a lane after an Elsa-style full-lane payoff.
- Adam Warlock prefers winning lanes where his draw condition can fire, with
  Venus as an additional permanent-Power synergy.
- Thanos is a high-priority five-cost play even when lower-cost cards could
  consume Energy. His On Reveal fires all loaded shots.
- Fixed shot firing order when loaded: Space, Reality, Time, Mind, Power, Soul.
  Load order is random; loaded shot identity/order must not be inferred from
  the firing order alone.
- Soul can destroy the weakest enemy at that location; negative-Power enemies
  must be excluded because destroying them is beneficial to the opponent.
- The built `SPECIAL` bridge command exposes Nico's current hand spell and the
  Thanos loaded-shot bitmask without parsing hidden randomness. The installed
  plugin remains the old build until the next controlled SNAP restart.

### Engine Findings
- `MatchState` stores `nico_spell_pending` and
  `loaded_infinity_shots` in player flags.
- `fire_loaded_infinity_shots` now consumes loaded shots in the fixed rule
  order Space, Reality, Time, Mind, Power, Soul, independent of random load
  order, and records each firing in match history.
- `SnapEnv.observation()` and the live bridge expose Nico's current spell and
  loaded Thanos shot set through `special_state`.
- Existing `DeckStrategy` already provides inspectable hard/soft ordering,
  conditional play, discard, placement and play-by-turn controls used by both
  PPO and live policy selection.
- v2's 100-match deterministic evaluation scored 62.63% wins with `+0.19`
  mean Cube EV. Training update 20 regressed to 47.5% / `-0.30`, so the
  framework correctly retained update 10's `best.pt`.

## Checkpoint Vocabulary Drift (2026-12-09)
- `Zenn-La` is present in every inspected catalogue and was sampled in Strong
  Guy training; it is not a missing or untrained location.
- The training catalogue `a913e47bdf5d3f7f` has 610 cards, 249 locations and an
  860-token vocabulary. `Zenn-La` is token 859.
- Current catalogue `27482d306908bed6` adds `DoomWitch`, producing 611 cards,
  the same 249 locations and an 861-token vocabulary. `Zenn-La` moves to 860.
- The checkpoint embedding has 860 rows, so current ID 860 is out of bounds.
  CUDA reports the error asynchronously at `global_proj`.
- Dynamic sorted vocabularies also silently remap in-range tokens whenever an
  entity is inserted in the middle of the order. Inference must use the mapping
  stored with the checkpoint.

## AutoTavern-Inspired Training Audit (2026-12-09)
- The archived pure no-Snap run used 17 updates and 244,914 learner decisions
  but recorded only `fixed` opponents. Its nominal 30/30/40 league was not the
  opponent distribution exercised by that run.
- `snapbot/ml/league.py` currently fills the calibrated bucket with greedy and
  random agents only. It is not yet a deck-aware, live-calibrated opponent
  library comparable to AutoTavern's final training distribution.
- The pure model passed promotion against a weak allocation predecessor:
  candidate 51.19% versus predecessor 11.66%. It did not reach the production
  hybrid's 76.56% greedy benchmark or +0.4875 cube EV.
- A fixed-opponent run and a run that only beats its immediate predecessor are
  insufficient evidence for replacement of the production model.
- The full redesign plan is
  `docs/superpowers/plans/2026-12-09-autotavern-inspired-training-redesign.md`.

## Cost Semantics Audit (2026-12-10)

- `DrDoomDoomsday` must be identified as `DrDoomDoomsday`, not the legacy
  `DrDoom` or unrelated `Doom2099`.
- Its native card text is: "On Reveal: Copy the text of the highest-Cost other
  ally with an On Reveal, then repeat for Ongoing."
- The copied On Reveal text resolves once. The final Ongoing copy replaces the
  card's keywords, so a Doom that copies Gorr no longer counts as an On Reveal
  card for Gorr's current-board count.
- User-supplied live-rule evidence establishes that both Doom target searches
  use card-declared cost, not the current discounted playable cost.
- Current simulator code violates that rule: `_op_copy_highest_cost_on_reveal_
  and_ongoing` calls `state.cost_of()` for both target lists.
- `state.cost_of()` includes `cost_delta`, temporary cost deltas, overrides and
  static cost modifiers. It therefore represents effective playable cost, not
  declared card cost.
- A local reproduction placed printed-5 `Dragon Lord` at current cost 1 beside
  printed-4 `Iron Lad` at current cost 4. The simulator selected Iron Lad even
  though Dragon Lord is the higher declared-cost On Reveal target.
- Existing Doomsday coverage validates one reveal/Ongoing copy order but does
  not distinguish declared cost from discounted current cost.
- The audit scope includes cards that:
  - compare two cards' costs;
  - select highest/lowest cost from hand, deck or play;
  - test Cost thresholds;
  - reduce/increase cost;
  - copy or transform into another card whose cost may change.

### Native Evidence

- Managed interop for `CubeGame.DrDoomDoomsdayBehavior` exposes the native
  methods `PickHighestCost`, `UseAndCopyHighestCost`, and their selector
  predicates. Interop Evidence:
  `ev_1c6772d863e13f920b8859e5d5a8cc731e50448d9db269bee6a7044710f78e31`.
- The analyzed client is `GameAssembly.dll`, SHA-256
  `b338e11a55eef7ad3cc13756e7cb90ad95954e99bc7ad34d6ceeb0fc49ea9fd4`.
- Native exports are retained under:
  - `data/client/native-core-58.15.1/doom-doomsday/`
  - `data/client/native-core-58.15.1/cost-selectors/`
- `DrDoomDoomsday.PickHighestCost` sorts candidates by a lambda at
  `0x9863b0`. That lambda reads `Card + 0x50`. The client `Card` layout maps
  `+0x50` to `DefCost`.
- `LowestDefCostSelector` and multiple explicit highest/lowest-Cost behavior
  helpers use the same `0x9863b0` lambda, confirming `DefCost` semantics.
- `TargetSelectorExtensions.ByDefCost` reads the same `Card + 0x50`.
- `TargetSelectorExtensions.ByCost`, by contrast, reads `Card + 0x1b0`, the
  current `OngoingStat<int> Cost`, then tests equality against its target.
- `Game.GetRandomLowestDefCostCard` is the client's tie-breaking helper for
  minimum declared cost. `DrDoomDoomsday` performs an explicit random roll
  among candidates whose `DefCost` equals the maximum.
- Therefore the client has two real cost views:
  - **declared/base cost** (`Card.DefCost`), used by explicit highest/lowest
    declared-cost selectors and the DrDoom helper;
  - **current effective cost** (`Card.Cost`), used by playability and by rules
    explicitly implemented with `ByCost`.
- Operations proven to use `DefCost` include:
  - Caliban's highest-Cost enemy target;
  - Doctor Doom Doomsday's two copy targets;
  - Hela's distinct discarded costs;
  - Invisible Woman and Namor's location comparison;
  - Kluh and Vampire Enchantress distinct-cost counts;
  - Pixie's base-Cost shuffle;
  - Rogue Scion's highest-Cost opponent-hand text steal;
  - Stryfe's highest-Cost On Reveal in hand;
  - Thor Doomsday's lowest-Cost deck card;
  - Genosha's card destruction threshold;
  - Madripoor's highest-Cost cards;
  - New Avengers Tower's lowest-Cost card;
  - Throne of Doom's highest-Cost cards.
- Operations proven to use current `Card.Cost` include:
  - Baron Zemo's lowest-Cost recruit;
  - Black Bolt's lowest-Cost discard;
  - Colleen Wing's lowest-Cost discard;
  - Gamora Guardians of the Galaxy's lowest-Cost destroy;
  - Lady Sif's highest-Cost discard;
  - Mirage and White Queen copying the opponent's lowest/highest current-Cost
    hand card;
  - Symbiote Spider-Man's lowest-Cost merge;
  - Yondu's lowest-Cost banish;
  - White Palace's highest-Cost hand addition.

### Implemented Contract

- `MatchState.declared_cost(eid)` is now the single declared/base-cost API. It
  honors `base_cost_override` but excludes all runtime deltas and modifiers.
- `MatchState.cost_of(eid)` now builds on `declared_cost` and remains the single
  effective-playable-cost API.
- Migration includes Doom, Caliban, Stryfe, Rogue Scion, Firelord, Hela,
  Kluh, Vampire Enchantress, Spider-Man Noir, Gambit Horseman, Reality Shot,
  Karen Page, Red Shift, Nightmare, Zabu, Polymorph, Sersi, Magus, Majestic
  Wingbeat, Ms. Marvel, Chronosphere Sphinx, New Avengers Tower, Throne of
  Doom, Genosha, Madripoor and Celestial Burial Ground.
- Current-cost behavior is explicitly retained for Jane Foster, Colleen Wing,
  White Palace, current-cost hand/deck selectors, even/odd cards, Bullseye,
  Goose, Plunder Castle and Asteroid M.
- Blink now implements its mixed native comparison:
  previous card `DefCost <=` deck candidate current `Cost`.
- `tests/test_cost_semantics.py` contains 28 cross-card regressions that force
  declared and current costs to diverge.
- The reusable rule contract is documented in `docs/cost-semantics.md`.

### Verification

- Cross-card and affected engine/catalogue suite: `297 passed`.
- Mandatory project regression suite for deck strategy, BepInEx, live control
  and autoplay: `244 passed`.

## Conquest Run Completion

- A completed Conquest run can leave a stale battle state with `turn > 0` and
  `finished=false` while the Conquest home `PlayConquest/btn_start` is visible.
- `Advance_match_result` previously returned `None` in every case, so the
  autoplay reward gate could not distinguish a completed run from the start of
  the next battle.
- The bridge-level result contract is now:
  - `True`: the Conquest run is complete and the mode-start UI is stable;
  - `False`: a different battle has already started.
- Mode-ready UI takes precedence over stale battle state, but only after two
  stable polls and the requested settle grace.
- The live bridge currently reports `controller=false` on the home screen.
  Calling the real `advance_match_result` returns `True`, and the live
  autoplay reward gate consumes that result as `rewards_ready=True`.
- A live mission-only collection run entered the mission screen, reported
  `no claimable mission rewards`, and returned to the home screen.

## Launcher Start Disabled

- `试炼之地` uses key `ai-test`, league `ConquestProvingGrounds`, conquest
  navigation and tier 0.
- Both the launcher and CLI originally recognized Conquest only through
  `conquest-*` string prefixes, so `ai-test` was incorrectly rejected for
  automatic clan bounties.
- The CLI now classifies via `mode.navigation == "conquest"`; the launcher
  recognizes `ai-test` plus all Conquest-prefixed modes.
- There were two launcher checks: `HasValidLaunchSelection()` and `StartRun()`.
  The latter still contained the original rejection dialog and was the cause
  of the second failure.
- The rebuilt real control panel keeps `试炼之地 + 联盟任务` together, enables
  Start, emits no compatibility warning, and launches the autoplay process.

## Clan Bounty Deck Selection

- Automatic clan bounties switch to dedicated decks only for `destroy`,
  `discard`, `move`, and `fill`; `generic` and `misc` fall back to the `any`
  binding.
- Every bounty observed in the long Conquest run was `generic` or `misc`.
  Examples: play cards, play 2/4/5-Cost cards, spend Energy, win a high/low
  Power location, and play Skill cards.
- Current live active tasks are `BountyPlay4CostCards` and
  `BountyPlay2CostCards`, both `generic`, which resolves to the `any` binding
  at deck slot 1.
- If a Move, Discard, Fill, or Destroy task becomes active, the live bindings
  resolve to slots 20, 21, 1, and 19 respectively.

## Team Clash Discovery (2026-12-16)

- The live UI bridge already exposes stable Team Clash entry, Play, Missions,
  and deck-selection button paths without OCR.
- `CustomGameMissionsView` exposes mission tile labels, but `MISSIONINFO` only
  scans ordinary `MissionScreen` controls and returns empty for Team Clash.
- Six Team Clash faction toggles share the same path and blank label, so the
  generic UI command cannot reliably distinguish target factions.
- Client metadata exposes `CustomGameReactiveMissionView`, `ObservableMission`,
  `CustomGameEventDataProvider.TryGetObservableMissionGroup`, `DeckGroups`,
  and `UpdateSelectedDeckInPlayManager`.
- Client mission definition keys include faction-specific names such as
  `CustomGamePlayAvengersCards`, `CustomGamePlayGuardiansDecks`, and
  `CustomGamePlayThunderboltsDecks`.
- Live `TEAMUPSTATE` now reads `SubMissions`; the event currently exposes six
  real missions plus one wrapper placeholder. Live progress and rewards match
  the client screen, including Avengers 40+40, Web-Slingers 60, Guardians 60,
  Thunderbolts 20, and generic Win Locations 40.
- Live Team Clash has six deck groups, each with a `_Precon` and `_Custom`
  slot. The bridge can select a group and its prebuilt deck tab, confirm it,
  and observe the equipped group/deck changing in `TEAMUPSTATE`.
- Priority is deck-group-first: sum rewards of unfinished missions sharing a
  deck group, pick the highest total, then within that group prefer
  `Play...Decks` match tasks, then higher reward. Generic Win Locations does
  not steal priority from deck-specific tasks because any Team Clash deck
  progresses it.
- The live Team Clash event currently has zero tickets. `prepare()` stops with
  `team_clash_no_tickets` before any `Play` click; no gold or ticket purchase
  path is called.
- Follow-up live diagnosis on 2026-12-16 found that Team Clash does not hydrate
  `CustomGameEventDataProvider._ticketedEntryDataProvider`; it was null even
  though the wallet held `TeamUp_WeekendDec26=12` and the Play button showed
  `12/1`. `TryGetEventTicketCurrencyDef` does expose the correct
  `TeamUp_WeekendDec26` definition, so ticket balance must be read from the
  wallet `TicketCurrencies` entry for that definition/event, with the old
  provider only as a fallback.
