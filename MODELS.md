# Published models

The source repository stays lightweight, so model weights are attached to the
[`models-v1.0.0` release](https://github.com/QingXu51820/snapbot-research/releases/tag/models-v1.0.0)
instead of being committed to Git.

## Included packages

| Package | Role | Promotion status | Notes |
|---|---|---|---|
| `generalist-base-v2-model-v1.zip` | Deck-agnostic policy used by the first launcher entry | Candidate | 46.75%-48.19% across the reported active-location evaluations; not promoted |
| `strong-guy-model-v1.zip` | Deck-specific Strong Guy champion | Promoted | Fully executable with the starter registry |

The first launcher strategy, `SnapComplete ranked-infinite week`, has no fixed
model ID. The launcher therefore pairs that deck with the newest generalist
model. If you want a model that works immediately with the starter catalogue,
use the promoted Strong Guy package.

## Download and install

From the research repository:

```powershell
.\models\download-models.ps1 -Model all
```

Or install only one package:

```powershell
.\models\download-models.ps1 -Model generalist-base-v2
.\models\download-models.ps1 -Model strong-guy
```

Each package contains:

- `best.pt` with the published checkpoint;
- a sanitized `model.json`;
- a model card and model licence;
- evaluation and gate evidence;
- `SHA256SUMS`;
- an installer that places files under `runs/`.

Package archive hashes:

```text
18500EB048C8E0A4A2A35C8AFBE97B376AE3E73690E457FD2F8328774F6F8806  generalist-base-v2-model-v1.zip
5A8420ADBF808F5895F277376FA97EFC041275DE27A5BD4F991799ACA797D408  strong-guy-model-v1.zip
```

Model weights are published under Apache-2.0 by the publisher. Game data and
trademarks remain subject to [DATA_NOTICE.md](DATA_NOTICE.md).
