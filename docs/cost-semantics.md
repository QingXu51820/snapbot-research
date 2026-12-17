# Card Cost Semantics

MARVEL SNAP uses two different card-cost views. Treating every "Cost" rule as
the same value produces game-rule and training mismatches.

## Client Contract

The shipped client for version `58.15.1` stores:

- card-defined cost in `Card.DefCost` at `Card + 0x50`;
- current effective cost in `Card.Cost` at `Card + 0x1b0`.

Native evidence is retained under:

- `data/client/native-core-58.15.1/doom-doomsday/`
- `data/client/native-core-58.15.1/cost-selectors/`
- `data/client/native-rules-58.15.1/native-rules-fullanalysis/`

Client `GameAssembly.dll` SHA-256:

```text
b338e11a55eef7ad3cc13756e7cb90ad95954e99bc7ad34d6ceeb0fc49ea9fd4
```

### Declared cost

`MatchState.declared_cost(eid)` returns the card-defined cost before runtime
discounts, surcharges, temporary deltas, location modifiers and static current
cost changes. It still honors `base_cost_override`, which represents an actual
card-cost replacement.

Use declared cost for rules such as:

- highest/lowest card-definition Cost selection;
- "4-Cost or more" and similar card text thresholds;
- exact card-definition Cost checks;
- grouping cards by distinct printed Cost;
- transformations written as "a card that costs 1 more";
- base-Cost shuffles.

Native `TargetSelectorExtensions.ByDefCost` reads `Card + 0x50`.

### Current cost

`MatchState.cost_of(eid)` returns the current cost used to play the card and for
rules explicitly implemented by the client with current `Card.Cost`.

Use current cost for:

- Energy affordability;
- play restrictions such as Goose or Plunder Castle;
- current-cost cards drawn by Jane Foster;
- current-cost discard, recruit, copy and merge operations where the native
  rule reads `Card + 0x1b0`.

Native `TargetSelectorExtensions.ByCost` reads `Card + 0x1b0`.

## Mixed Rules

Some cards compare both values in one effect. Blink compares the previous
played card's declared Cost against a replacement card's current Cost:

```text
previous.DefCost <= candidate.Cost
```

Do not replace both sides with one cost helper.

## Verified Declared-Cost Consumers

The current engine uses declared Cost for at least:

- Caliban Horseman objective count and highest-Cost enemy;
- Doctor Doom Doomsday's On Reveal and Ongoing targets;
- Hela's distinct discarded Costs;
- Stryfe's highest-Cost On Reveal in hand;
- Rogue Scion of Division's highest-Cost opponent-hand text steal;
- Firelord's exact 3-Cost revival;
- Kluh and Vampire Enchantress distinct-cost counts;
- Spider-Man Noir's exact total Cost condition;
- Gambit Horseman's created-Cost objective and enemy destruction budget;
- Reality Shot's lowest-Cost ally;
- Karen Page's one ally at each of 1, 2 and 3 Cost;
- Red Shift's same-Cost replacement;
- Nightmare's same-Cost text replacement;
- Zabu's 4-Cost deck discount;
- Polymorph and Sersi's transform-to-one-more-Cost rule;
- Magus's unspent-Energy Cost match;
- Majestic Wingbeat's 5-Cost discount threshold;
- Ms. Marvel's no-repeated-Costs aura;
- Chronosphere Sphinx's highest-Cost deck card;
- New Avengers Tower's lowest-Cost card;
- Throne of Doom's highest-Cost aura;
- Genosha's highest-Cost survivor;
- Madripoor's highest-Cost buff;
- Celestial Burial Ground's same-Cost replacement.

## Verified Current-Cost Consumers

The current engine deliberately retains current Cost for at least:

- Baron Zemo's lowest-Cost recruit;
- Black Bolt's lowest-Cost discard;
- Colleen Wing's lowest-Cost discard;
- Lady Sif's highest-Cost discard;
- Mirage and White Queen's opponent-hand copies;
- White Palace's highest-Cost hand addition;
- Symbiote Spider-Man's lowest-Cost merge;
- Jane Foster's zero-Cost draw;
- Dragon of the Moon, Moon Knight and Sword Master even/odd-cost filters;
- Bullseye's low-current-Cost discard;
- Goose, Plunder Castle and Asteroid M play/movement restrictions.

## Adding Cost Rules

Before changing a cost call site:

1. Locate the native behavior method and its selector lambda.
2. Check whether it reads `Card + 0x50` (`DefCost`) or `Card + 0x1b0`
   (`Cost`).
3. Use `declared_cost` or `cost_of` explicitly.
4. Add a test where runtime discounts make the two values diverge.
5. For mixed rules, assert each side independently.

The cross-card regression contract is
`tests/test_cost_semantics.py`.
