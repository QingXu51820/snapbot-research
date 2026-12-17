# Native Core Rules

Evidence was recovered from the installed Marvel Snap `58.15.1` client with
read-only Il2CppDumper and Ghidra exports.

Target identity:

- `GameAssembly.dll` SHA-256:
  `62470EAB01B9B3DDF8D7C2F5DD83A276FB1F40E9A5B0C26FD52B682359F4C19B`
- `global-metadata.dat` SHA-256:
  `29BAE4AFB1D97FE776BE829F13391FCB2B17F504300C032141EA3F61544AAD9A`

## Zone Identity And Capacity

`CubeGame.ZoneId` defines:

- Invalid `0`
- Deck `1`
- Hand `2`
- Location `3`
- Graveyard `4`
- SetAside `5`
- Banished `6`
- Trinket `7`

`GameConstants..cctor` builds `MaxNumberOfEntities` with Hand `7`, Location
`8`, unlimited Deck/Graveyard/SetAside/Banished/Trinket, and Invalid `0`.
`Game.GetMaxNumberOfEntities` returns this value and allows
`_overrideMaxHandSize` to replace the normal Hand limit.

`Zone.MoveCard` first calls the target zone's `HasEmptyCardSlot`. If that check
fails, it returns false without moving the card. `Zone.HasEmptyCardSlot`
compares the current card count with `Game.GetMaxNumberOfEntities`.

Consequences:

- A card cannot enter a hand that already contains seven cards.
- A draw while the hand is full fails and leaves the card in the draw source.
- A return-to-hand effect while the hand is full leaves the card in its current
  zone.
- Zone position and the source zone are updated only after the target zone
  accepts the move.

Evidence:

- `data/client/native-core-58.15.1/constants/bodies/0001_037787d0_CubeGame.GameConstants_.cctor.c`
- `data/client/native-core-58.15.1/zone-capacity/bodies/0004_037cc370_CubeGame.Zone_MoveCard.c`
- `data/client/native-core-58.15.1/zone-capacity/bodies/0003_037cc310_CubeGame.Zone_HasEmptyCardSlot.c`
- `data/client/native-core-58.15.1/zone-movement/bodies/0007_03791d70_CubeGame.Player_DrawCardInternal.c`

## Location Slots

The client exposes row helpers for each location. Earlier native inspection
established that slot indexes `0` and `1` are the front row and indexes `2` and
`3` are the back row, giving four unit slots per player side. The simulation
enforces the same per-player capacity.

Evidence:

- `data/client/native-core-58.15.1/card-slots/`
- `data/client/native-core-58.15.1/rows/`

## Simulation Contract For Two-Deck Self-Play

The two fixed-deck training mode must use normal match rules:

- Four cards visible on turn 1: three-card opening hand plus the turn draw.
- Energy ramps from 1 to 6 with one additional Energy per turn.
- Each player may occupy at most four slots at each location.
- Each match selects three distinct locations from the full Ranked location
  pool.
- Hand size never exceeds seven; draw and return-to-hand attempts fail while the
  hand is full.
