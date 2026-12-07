# Contributing

1. Create a virtual environment and install `.[dev,ml]`.
2. Run the tests before submitting changes.
3. Add deterministic tests for rule, tensorizer, training, or live-control
   changes.
4. Do not add game captures, account state, downloaded catalogue snapshots,
   model checkpoints, compiled binaries, or secrets.
5. Clearly identify any code derived from another project and confirm that its
   licence permits reuse.

Run the main verification command:

```powershell
python -m pytest -q
```
