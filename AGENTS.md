# Repository ownership

This checkout is **snapbot-research**. Before editing or committing, verify:

```powershell
git remote get-url origin
git branch --show-current
```

The remote must be `QingXu51820/snapbot-research`.

## Owned here

- `snapbot/`: offline rules, models, strategies, training, Python live logic,
  orchestration, card shop matching, and game bridge adapters.
- `configs/`: model/training configuration and name dictionary/index data.
- `tests/`: Python tests for this repository.
- `tools/`: research, evaluation, data preparation, and Python utility scripts.
- Research documentation and model distribution metadata.

## Never commit here

- WinForms launcher source: `tools/SnapAutoplayLauncher/` or `src/SnapAutoplayLauncher/`.
- BepInEx plugin source: `tools/bepinex-plugin/` or `src/SnapDirectBridge/`.
- Live-client build output and packaged executables.
- Personal match records, screenshots, checkpoints, or `runs/` artifacts unless
  the task explicitly changes a tracked fixture.

Launcher and bridge source belong in the separate **snapbot-live** repository.
Python code here may call bridge commands, but must not own their C# source.

## Cross-repository changes

When a feature changes both bridge/UI and Python behavior, make two commits in
the correct checkouts and cross-reference them. Do not copy the other
repository's source into this tree as a shortcut.

Before every commit:

```powershell
git diff --cached --name-only |
  Select-String 'SnapAutoplayLauncher|SnapDirectBridge|bepinex-plugin|src/'
```

Any match means the commit is probably in the wrong repository. Also verify the
remote immediately before pushing and never use `git push --force` to correct
ownership mistakes.
