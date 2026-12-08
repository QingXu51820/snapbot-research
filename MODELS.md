# 模型包使用说明

为了让代码仓库保持轻量，模型权重放在 GitHub Release 中，而不是直接提交到
Git 历史。

发布页：

[Snapbot 模型包 v1.0.1](https://github.com/QingXu51820/snapbot-research/releases/tag/models-v1.0.1)

## 一、两个模型的区别

| 模型包 | 用途 | 状态 | 备注 |
|---|---|---|---|
| `generalist-base-v2-model-v1.zip` | 可接受调用方卡组的通用模型 | 候选 | 已知评估约 46.75%–48.19%，未晋级 |
| `strong-guy-model-v1.zip` | Strong Guy 固定十二卡卡组 | 已晋级 | 推荐首次实机验证；可配内置规则运行 |

启动器第一项 `SnapComplete ranked-infinite week` 没有专属 `model_id`，
因此会匹配通用模型。它适合研究，不应被描述为冠军模型。

## 二、下载

在 `snapbot-research` 根目录运行：

```powershell
.\models\download-models.ps1 -Model all
```

只下载一个：

```powershell
.\models\download-models.ps1 -Model generalist-base-v2
.\models\download-models.ps1 -Model strong-guy
```

如果本机已经有同名模型，脚本默认拒绝覆盖。确认要覆盖时加 `-Force`：

```powershell
.\models\download-models.ps1 -Model strong-guy -Force
```

## 三、安装后的文件

Strong Guy 应安装到：

```text
runs\models\strong-guy\
  best.pt
  model.json
  vocab.json
  cube-stage-gate.json
  eval-1000-hybrid.json
  eval-1000-pure.json
  gate-final-800.json
  gate-crossseed-800.json
  location-sampling-10k.json
```

同时应存在：

```text
runs\strong-guy.deck.json
runs\strong-guy.strategy.json
```

安装通用模型时还会得到：

```text
runs\generalist-starter.deck.json
runs\generalist-starter.strategy.json
```

没有完整目录时，选择 `Generalist Starter` 验证通用模型。

通用模型应安装到：

```text
runs\models\generalist-base-v2\
  best.pt
  model.json
  vocab.json
  stage-gate.json
  eval-*.json
```

## 四、校验

安装脚本会自动校验 ZIP 的 SHA-256。手动检查权重：

```powershell
Get-FileHash .\runs\models\strong-guy\best.pt -Algorithm SHA256
```

Strong Guy 权重：

```text
485E8CB1113708C9795F28737340FF0432DC19D756CA6B63C0E44AC208CA6ED0
```

通用模型权重：

```text
7568211874E2A051D0D2C3993D4B5EB70A386E35DB971DCF025CD1F0CDA55EF5
```

## 五、加载原理

`best.pt` 保存网络权重，`vocab.json` 保存卡牌和地点索引。没有完整卡牌目录时，
程序会使用仓库内置规则作为运行环境，但仍按 `vocab.json` 的索引向模型编码，
避免把训练时的卡牌编号重新排序。

这意味着：

- Strong Guy 的十二张卡都能在内置规则中找到；
- 通用模型可以加载，但某些新卡或特殊地点可能只能使用数值特征，无法执行完整
  卡牌效果；
- 需要完整行为一致性时，仍应提供 `data/catalog`。

## 六、评估结论

Strong Guy 的配对 800 场晋级门禁已通过：

- 纯模型胜率：76.56%；
- 纯模型平均魔方收益：+0.4875；
- 模型加策略胜率：81.63%；
- 模型加策略平均魔方收益：+0.725。

这些是确定性模拟器结果，不保证实机排位胜率。

通用模型在三个已知评估面板中的胜率约为 46.75%–48.19%，平均魔方收益为负，
因此只能标为候选。

## 七、许可证

发布者有权许可的模型权重和清单使用 Apache-2.0。游戏数据、卡牌文本、商标和
第三方目录不包含在该授权中，详见 [DATA_NOTICE.md](DATA_NOTICE.md)。
