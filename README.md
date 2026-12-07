# Snapbot Research

An unofficial, open-source research stack for studying Marvel Snap through a
self-contained rules simulator, imitation learning, PPO self-play, evaluation,
and optional interaction with the Windows client.

The Python package (`snapbot`) is Apache-2.0 licensed. It includes:

- a deterministic card/location rules DSL and match engine;
- passive parsers for local client state files;
- behaviour cloning and PPO training;
- masked entity-transformer policy code;
- league, checkpoint, evaluation, and promotion utilities;
- a live-control layer shared with the companion
  [`snapbot-live`](https://github.com/QingXu51820/snapbot-live) application.

Marvel Snap and its card content are property of their respective owners. This
project is not affiliated with Second Dinner, Marvel, or Nuverse. Game content
is not relicensed by this repository; read [DATA_NOTICE.md](DATA_NOTICE.md).

## Quick start

Python 3.11-3.13 and Windows are recommended for the live stack. The simulator
and training code use no Windows-only API unless live commands are invoked.

```powershell
git clone https://github.com/QingXu51820/snapbot-research.git
cd snapbot-research
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev,ml,live]"
.\.venv\Scripts\python.exe -m pytest -q
```

For an NVIDIA Blackwell GPU, install the CUDA build of PyTorch separately:

```powershell
.\.venv\Scripts\python.exe -m pip install `
  --index-url https://download.pytorch.org/whl/cu128 torch
```

## Train without private match data

The repository contains a starter rules catalogue and deterministic synthetic
match generation. This path validates the complete training pipeline without
requiring an account, raw captures, or a downloaded meta database.

```powershell
.\.venv\Scripts\python.exe -m snapbot.cli demo-data --out runs\demo

.\.venv\Scripts\python.exe -m snapbot.cli dataset `
  --out runs\demo\il.npz `
  --expert-episodes 64

.\.venv\Scripts\python.exe -m snapbot.cli train-il `
  --dataset runs\demo\il.npz `
  --out runs\demo\il `
  --epochs 5 `
  --device auto
```

Run a small PPO self-play smoke test:

```powershell
.\.venv\Scripts\python.exe -m snapbot.cli train-ppo `
  --out runs\demo\ppo `
  --updates 2 `
  --matches 8 `
  --eval-matches 8 `
  --device auto
```

A short smoke run proves that training executes; it does not establish policy
quality. Compare checkpoints with deterministic evaluation over a substantially
larger match count before promotion.

## Prebuilt models

Published model packages are available from the
[`models-v1.0.0` release](https://github.com/QingXu51820/snapbot-research/releases/tag/models-v1.0.0).
The generalist package pairs with the first `SnapComplete ranked-infinite week`
launcher entry. It is a usable candidate, not a promoted champion. The Strong
Guy package is a promoted fixed-deck model and is fully executable with the
starter registry.

Install both packages locally:

```powershell
.\models\download-models.ps1 -Model all
```

See [MODELS.md](MODELS.md) for evaluation results, checksums, and package
contents.

## Use a larger catalogue

The starter registry is intentionally small. Larger experiments require a
catalogue snapshot that the operator is entitled to use. Place it under
`data/catalog` and inspect its fail-closed gate:

```powershell
.\.venv\Scripts\python.exe -m snapbot.cli catalog-audit `
  --root data\catalog
```

Remote integrations are disabled unless explicitly configured. This repository
does not include SnapComplete database snapshots, scraped assets, raw game
captures, replay archives, or trained checkpoints.

## Fixed-deck training

Create a deck file with 12 executable card IDs:

```json
{
  "name": "My Deck",
  "card_def_ids": [
    "AntMan",
    "Angela",
    "Armor",
    "Bishop",
    "CaptainAmerica",
    "Gamora",
    "Hawkeye",
    "Hulk",
    "IronMan",
    "MistyKnight",
    "Punisher",
    "SquirrelGirl"
  ],
  "model_id": "my-deck-v1"
}
```

Then run training against an executable catalogue:

```powershell
.\.venv\Scripts\python.exe -m snapbot.cli train-ppo `
  --deck runs\my-deck.json `
  --catalog-root data\catalog `
  --out runs\my-deck-v1 `
  --updates 200 `
  --matches 32 `
  --device auto
```

See [ARCHITECTURE.md](ARCHITECTURE.md), [CURRICULUM.md](CURRICULUM.md), and
[GENERALIST.md](GENERALIST.md) for the model and curriculum design.

## Run against the game

The companion repository builds the Windows control panel and BepInEx bridge:

```powershell
git clone https://github.com/QingXu51820/snapbot-live.git
```

Read [RISK.md](RISK.md) before enabling live input. Automated play may violate
the game's Terms of Service and can result in account restrictions or
termination. Start with passive or assisted observation.

## Licence and contributions

Original source is licensed under [Apache-2.0](LICENSE). Third-party
attributions are listed in [NOTICE](NOTICE). See
[CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).
