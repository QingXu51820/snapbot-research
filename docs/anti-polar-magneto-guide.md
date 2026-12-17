# Anti-Polar Magneto

This fixed deck is named after its 6-Cost, 8-Power namesake. The plan is
simple: establish Captain Britain and Arthur Pendragon, commit several
4-Cost or higher cards, then convert extra hand cards into board presence.

## Deck

1. Anti-Polar Magneto
2. Arthur Pendragon
3. Caliban Horseman of Pestilence
4. Captain Britain
5. Captain Marvel
6. Dragon Lord
7. En Sabah Nur
8. Fin Fang Foom
9. Gorr the God Butcher
10. Iron Lad
11. Jubilee
12. Sir Percy Black Knight

The source deck code is stored in `runs/anti-polar-magneto.deck.json`.

## Strategy

- Play Captain Britain before the first available 4-Cost or higher card.
- Play Caliban early enough for three 4-Cost or higher allies to complete its
  objective.
- Place Arthur Pendragon with Captain Britain. Later large cards prefer the
  Excalibur lane.
- En Sabah Nur goes to the lane with the fewest front-row cards so both front
  rows can be completed.
- Fin Fang Foom contests a losing lane with a valuable enemy front-row card.
- Delay Gorr until several On Reveal cards are already in play.
- Keep a 3- or 4-Cost card in hand when Anti-Polar Magneto can add bodies to
  both other locations.
- Final-turn placement is chosen by projected two-lane outcome rather than
  immediate total Power.

Universal terrain, disabled-text, fill-protection, snap and retreat rules are
inherited from `snapbot/live/data/base-game.strategy.json`.

## Training

The complete pipeline used:

- 141,255 expert BC decisions across 56 executable meta opponents and 5,600
  match groups;
- IL best Top-1 69.50%;
- Power: 90,561 decisions and 8,192 matches;
- Allocation: 90,046 decisions and 8,192 matches, with the allocation IL actor
  retained after allocation PPO self-play failed its independent gate;
- Cube: 123,335 decisions and 12,288 matches.

All stages sample the 188 executable active locations.

## Evaluation

Power passed at 45.14 total Power and 2.567 Power per Energy, versus the Greedy
baseline at 36.76 and 2.185.

Allocation passed its 800-match external gate with 53.88% two-lane wins,
11.52 overkill and no Power regression.

Cube passed its 800-match stage gate at 64.57% wins and `+0.31` Cube EV.

Independent final evaluation:

| Policy | Win rate | Mean Cube EV |
|---|---:|---:|
| Pure | 67.50% | +0.586 |
| Guarded package | 73.44% | +0.781 |

The pure policy decisively passed the paired improvement gate. The guarded
package is usable and strong in absolute terms, but its paired gain over the
allocation champion was statistically inconclusive, so the artifact is marked
`promotion_passed=false`.

## Artifact

The packaged model is `runs/models/anti-polar-magneto`:

- `best.pt`
- `model.json`
- `deck.json`
- `strategy.json`
- `stage-gates.json`
- `champion-gate-800.json`

`usable=true` and `live_use_allowed=true`. Selecting this model does not replace
the currently configured Strong Guy deck.
