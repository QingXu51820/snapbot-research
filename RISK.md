# Risk, safety and ToS

## What the risk actually is

Automating Marvel Snap violates Second Dinner's Terms of Service. Likely
consequences range from action against a single match to permanent account
termination. Use a dedicated test account and begin with passive operation.

Factors that increase detection risk, roughly in order:

1. **Action injection / protocol hooking** (planned phase 3 optional): by far
   the most detectable because requests can be replayed or crafted.
2. **Superhuman timing**: instant responses, sub-second think times, dozens of
   matches per hour, playing through breaks.
3. **Mechanical input**: identical drag paths, pixel-perfect clicks, constant
   intervals between actions (UI automation without the safety envelope).
4. **UI-level automation with human pacing** (current default): the client
   generates every request itself; risk is lower but not zero.

## What is implemented to reduce it

- `SafetyEnvelope`: minimum action interval, actions/minute cap, games/hour cap,
  forced break after a streak of consecutive games.
- Human-like input: per-gesture duration sampling, Bezier drag paths, positional
  jitter, variable settle delays.
- Kill switch: press **F12** or create `runs/STOP`; the agent checks before every
  action.
- Deployment ladder: `shadow` (log only) → `assist` (suggestions) → `semi`
  (card plays only, human confirms snap/retreat) → `auto`.
- Dry-run by default: `snapbot live` sends no input unless `--live` is passed.

## What is *not* guaranteed

- No claim that detection can be avoided; server-side behavioural analysis may
  still flag the account.
- The safety numbers are guesses, not tuned against real telemetry.
- Running `auto` on a valuable account is a deliberate choice to accept this
  risk.

## Recommended operating rules

- Stay in `shadow`/`assist` until offline evaluation is good and the layout is
  calibrated.
- If switching to `semi`/`auto`, cap sessions (the defaults are ~10 games/hour,
  5 consecutive games), then review logs in `runs/`.
- Keep the kill switch reachable and test it once before a session.
- Never run two agents on the same machine simultaneously.
