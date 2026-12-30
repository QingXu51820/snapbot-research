# MARVEL SNAP 研究框架

包含被被动对局记录器、自包含规则引擎、模仿学习与自对弈强化学习，以及面向真实电脑客户端的界面级智能体。

本项目参考了 [FirstLight_CR](https://gitlab.com/firstlight3/FirstLight_CR) 的研究方法：
录像 → 模仿学习 → 自对弈强化学习 → 评估，但没有复用其基础设施。MARVEL SNAP
没有可用的离线客户端或公开录像数据集，对局结果由服务器决定。本项目利用客户端写入本地磁盘的状态文件，建立模仿学习语料和规则引擎一致性测试。

> **当前状态以本地目录审计结果为准。** 当前本地排位快照共有 853 个实体，包括
> 509 张角色牌、80 张衍生牌、251 个地点和 13 个技能。`coverage` 显示这 853 个
> 实体全部已编译、已解析并已测试，未解决效果为 0。`catalog-audit` 当前唯一的
> 训练阻塞项是“快照相对于目录源已过期”，需要重新同步目录，而不是卡牌或地形
> 尚未编译。实际状态可分别运行：

```powershell
.\.venv\Scripts\python.exe -m snapbot.cli coverage --ranked-only
.\.venv\Scripts\python.exe -m snapbot.cli catalog-audit
```

## 快速开始

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# RTX 5060（Blackwell / sm_120）上的 GPU 训练需要 CUDA 12.8 版本：
#   .\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cu128 torch

.\.venv\Scripts\python.exe -m pytest -q
```

## 异地部署需要准备什么

Git 仓库只保存代码、规则和测试。以下运行数据有意不进入 Git，克隆代码后必须单独准备：

- Python 环境：优先使用项目下的 `.venv`，也可以设置 `SNAP_PYTHON` 指向实际解释器；启动器会从项目上级目录、当前目录或 `SNAP_PROJECT_ROOT` 查找项目。
- 卡牌与地点目录：运行 `python -m snapbot.cli catalog-sync` 生成 `data/catalog` 活动快照。缺少该目录时只有仓库内置的基础规则，新卡牌及完整卡牌效果不可用。
- 模型：模型权重不进入 Git。在项目根目录运行
  `.\models\download-models.ps1 -Model all`，脚本会从 GitHub Release 校验并安装
  `generalist-base-v2`、`strong-guy` 及配套卡组/策略；也可以手工安装到
  `runs/models/<model-id>/`。
- 游戏桥接：安装与游戏版本匹配的 `SnapDirectBridge.dll`；缺少桥接时无法读取真实回合、手牌和结算结果。
- 本地统计：胜率与魔方来自本机 `runs/autoplay/match-*.json`，不会从其他机器同步。新部署在完成新对局前显示 0 属于正常现象。

启动器找不到活动卡牌目录或模型检查点时会直接在运行日志中提示缺少的资源，不再把它表现为“没有卡牌”或静默显示 0 胜率。

## 图形启动器

双击 `dist\SNAP自动对战\SNAP自动对战.exe`，选择对战模式与策略后开始运行。

需要依次执行多种模式时，在“按阶段执行”中编辑计划，再勾选“使用编排计划”。
阶段会在每局结束后根据游戏中的真实任务和票数状态切换；任务或资源阶段还可以在
03:00、11:00、19:00 检查是否需要重新执行。规则和结果文件见
[docs/autoplay-plans.md](docs/autoplay-plans.md)。

每个训练模型都会作为独立候选显示在启动器中。低胜率只会标记为“候选可用（未晋级）”，
不会阻止启动。`runs/models/*/model.json` 的技术可用性检查只拒绝无法加载的
检查点、损坏清单等实际故障；通用模型可以与启动器中选择的任意合法卡组组合。

暂停会在当前对局结束后生效；`F12` 或“停止”会在安全点结束任务。
“奖励领取”中的任务奖励、每日免费代币和 Gold Pass 免费金块默认开启，商店点数
奖励默认关闭。任务、每日代币与金块会在自动对战启动时先检查一次，不需要先完成
一局。四类奖励可分别领取已完成任务、在 03:00、11:00、19:00 刷新的
`Shop > Credits` 免费点数，以及每天只在 03:00 刷新的免费代币和 Gold Pass
免费金块；11:00 和 19:00 不会重查代币或金块。商店奖励会在刷新五分钟后、
下一次对局结束时检查。

也可以不加载模型、不开始对局，单独领取每日免费代币或金块：

```powershell
.\.venv\Scripts\python.exe -m snapbot.cli daily-token
.\.venv\Scripts\python.exe -m snapbot.cli daily-gold
```

使用 `--watch` 可以让程序持续运行；加入 `--start-snap` 后，如果领取时间已到且
SNAP 尚未启动，程序会先启动游戏再领取。这些模式只在手动启动的程序进程内运行，
不会创建 Windows 计划任务或登录启动项：

```powershell
.\.venv\Scripts\python.exe -m snapbot.cli daily-token --watch --start-snap
.\.venv\Scripts\python.exe -m snapbot.cli daily-gold --watch --start-snap
```

代币和金块领取结果分别写入 `runs\daily-token\last-result.json` 和
`runs\daily-gold\last-result.json`。

从源码重新发布：

```powershell
dotnet publish tools\SnapAutoplayLauncher\SnapAutoplayLauncher.csproj `
  -c Release -o dist\SNAP自动对战
```

命令行入口为 `snapbot`：

```powershell
.\.venv\Scripts\python.exe -m snapbot.cli coverage
.\.venv\Scripts\python.exe -m snapbot.cli demo-data --out runs\demo
.\.venv\Scripts\python.exe -m snapbot.cli record --interval 0.5
.\.venv\Scripts\python.exe -m snapbot.cli dataset --out runs\demo\il.npz --expert-episodes 64
.\.venv\Scripts\python.exe -m snapbot.cli train-il --dataset runs\demo\il.npz --out runs\il --epochs 5
.\.venv\Scripts\python.exe -m snapbot.cli train-ppo --out runs\ppo --updates 200 --matches 32
.\.venv\Scripts\python.exe -m snapbot.cli catalog-sync --source snapcomplete
.\.venv\Scripts\python.exe -m snapbot.cli catalog-audit
.\.venv\Scripts\python.exe -m snapbot.cli deck-select --out runs\fixed-deck.json
.\.venv\Scripts\python.exe -m snapbot.cli coverage --ranked-only --require-tested
.\.venv\Scripts\python.exe -m snapbot.cli benchmark --matches 4000 --workers 14
.\.venv\Scripts\python.exe -m snapbot.cli live --mode assist      # 预演，只输出建议
```

## 处理流程

```text
实时客户端（GameState.json、CollectionState.json、SchemaState.json 等）
        │  snapbot record           （以 10～20 赫兹轮询、压缩原始数据、去重并生成对局记录）
        ▼
已记录的对局  ──────────────►  校准报告（抽牌、能量、加倍和魔方计算）
        │                                   │
        │  snapbot dataset                  │  根据证据更新引擎 RuleSpec
        ▼                                   ▼
模仿学习样本 ──► 行为克隆 ──► 策略模型 ──► PPO 自对弈联盟
                                            │
                                            ▼
                                   实时智能体（shadow → assist → semi → auto）
```

## 命令说明

| 命令 | 用途 |
| --- | --- |
| `coverage` | 按系列统计已实现与已发布卡牌、地点的覆盖情况。 |
| `record` | 轮询客户端状态目录，归档原始快照并生成对局记录。 |
| `import` | 把归档的 `GameState.json` 解析成一局记录。 |
| `view` | 逐回合显示一局记录。 |
| `calibrate` | 用已记录对局检查引擎对回合、赌注和加倍回合的假设。 |
| `conformance` | 用引擎重放记录并报告棋盘状态差异。 |
| `demo-data` | 生成模拟客户端状态和对局记录，无需启动游戏。 |
| `dataset` | 使用专家策略生成的数据或已记录对局构建模仿学习数据集。 |
| `train-il` | 进行行为克隆训练并输出前 1、前 3 准确率。 |
| `train-ppo` | 与历史检查点联盟及脚本机器人进行自对弈 PPO 训练。 |
| `catalog-sync` | 校验并保存带发布门禁的 SnapComplete 排位快照。 |
| `catalog-audit` | 显示精确的编译、测试覆盖情况和训练阻塞项。 |
| `deck-select` | 选择每周排位无限场 250 级以上使用的固定卡组。 |
| `eval` | 对战贪心策略或随机策略时的胜率和魔方期望值。 |
| `benchmark` | 测量多进程自对弈吞吐量。 |
| `live-calibrate` | 校验 SNAP 窗口并写入输入布局文件。 |
| `live` | 运行实时智能体，支持 `shadow`、`assist`、`semi`、`auto`。 |
| `agent-run` | 运行固定卡组的连续天梯监督器和逐局 MCP 智能体循环。 |

## 卡组分享码

`tools.deck_code` 按当前桌面客户端的紧凑格式，把 12 个按顺序排列的卡牌 ID 或英文
名转换成游戏可导入的卡组分享码。规则、客户端证据和示例见
[docs/deck-code-format.md](docs/deck-code-format.md)。

```powershell
.\.venv\Scripts\python.exe -m tools.deck_code `
  --deck-json runs\new-sabah-dump.deck.json
```

## 连续 MCP 智能体

连续运行器使用本机标准输入输出 MCP 服务器，提供按可见性过滤的观察、语义动作、
卡牌效果、卡牌协同关系和持久组合记忆。每局运行一次 Agents SDK，并由外层监督器负责
结算检测、冷却和下一局启动。

效果解析和规则生成只能使用 SnapComplete 英文描述。中文名称或翻译可以用于界面显示，
但不能作为游戏逻辑的来源。

把 [examples/deck.example.json](examples/deck.example.json) 复制为
`runs/deck.json`，并把卡牌列表替换为电脑客户端中配置的固定卡组。卡牌目录必须包含
全部十二个 `def_id`。

```powershell
.\.venv\Scripts\python.exe -m snapbot.cli catalog-sync
$env:OPENAI_API_KEY = "sk-..."
.\.venv\Scripts\python.exe -m snapbot.cli agent-run --config runs\deck.json --max-matches 5 --live
```

不传 `--live` 时，`agent-run` 只完成天梯环境准备，不调用模型，也不发送鼠标输入。
实时运行需要已校准的 `data/live_layout.json`、已安装的 SNAP 客户端、已选择的固定
卡组以及 `OPENAI_API_KEY`。建议先用 `--max-matches 1` 检查当前布局，再增加局数。

## 已实现内容

- **记录器与解析器**：读取 `GameState.json`、`AccountState.json`、
  `CollectionState.json`、`SchemaState.json`、`PlayState.json`，解析客户端 JSON
  中的 `$ref`/`$id` 图，根据
  `_to[i]._player{1,2}Cards[].TurnResolved` 重建逐回合棋盘、加倍回合、魔方和胜负，
  遇到未知字段时报告问题而不是猜测。
- **规则引擎**：1 至 6 点能量曲线、第 1 至 3 回合揭示三个地点、初始 3 张牌且每回合
  抽 1 张、暗置出牌后按优先顺序揭示、每个地点 4 个卡位、加倍和撤退的赌注计算、
  Limbo 的 7 回合对局，以及由 JSON 领域语言驱动的 27 个地点、57 张卡牌和 3 个衍生物。
- **强化学习体系**：规范的 39 动作空间、实体 Transformer 策略、仅训练时使用的特权
  评论器、带掩码的行为克隆、使用 GAE 的批量 PPO、历史检查点与脚本机器人组成的 PFSP
  联盟、成对的冠军/挑战者晋级证据，以及基于魔方期望值的评估。
- **实时层**：窗口定位、归一化布局、带拟人曲线和抖动的 SendInput 拖动/点击、安全边界
  （动作与对局速率上限、强制休息、`F12` / `runs/STOP` 紧急停止），以及带动作后验证的
  `shadow`、`assist`、`semi`、`auto` 模式。
- **一致性测试框架**：通过引擎重放已记录对局中的出牌、落点和回合，并比较每条战线的
  战力与胜负；这是卡牌从“已实现”晋升为“可信”的门禁。

## 添加卡牌

1. 在 `snapbot/cards/data/implemented.json` 中添加规则定义（事件和操作）。
2. 如果确实需要新的操作、条件或静态效果，在 `snapbot/engine/effects.py` 中实现；
   静态效果可在 `state.py` 中实现。
3. 在 `tests/test_cards_effects.py` 中添加针对性测试；领域语言校验器会自动拒绝未知操作。
4. 重新运行 `pytest` 和 `snapbot coverage`。只有效果测试通过，并且真实录像重放结果一致，
   才能认为卡牌已经完成；一致性框架目前仍等待真实数据。

## 固定卡组训练循环

从保留的可执行文件快照构建新的卡组专用目录：

```powershell
.\.venv\Scripts\python.exe tools\build_fixed_deck_catalog.py `
  --deck runs\spectrum-zoo.deck.json `
  --source-root runs\spectrum-zoo.catalog `
  --out runs\spectrum-zoo-fixed.catalog `
  --version spectrum-zoo-fixed
```

PPO 默认使用 16 局同步对战、每次更新 512 局、低温采样、5,000 次决策的评论器预热，
对手比例明确设为 30% 当前策略、30% 历史策略、40% 校准后的脚本策略；最终门禁使用
验证种子和另外三个各 800 局的晋级种子。新训练使用 `evidence` 预算，并拒绝低于
100,000 次计划学习决策的运行。`--experiment-budget smoke` 只能用于验证接线、故障和
崩溃处理。

```powershell
.\.venv\Scripts\python.exe -m snapbot.cli train-ppo `
  --out runs\spectrum-zoo-next `
  --deck runs\spectrum-zoo.deck.json `
  --deck-strategy runs\spectrum-zoo.strategy.json `
  --catalog-root runs\spectrum-zoo-fixed.catalog `
  --updates 24 `
  --matches 1024 `
  --experiment-budget evidence `
  --gate-seeds 101,202,303 `
  --device auto
```

行为克隆默认关闭。如果引导训练仍需要保留监督信号，必须同时传入 `--bc-dataset`
和明确非零的 `--bc-coef`（通常为 `0.05-0.1`）。外部门禁停止改善后，不要继续积累
同策略 DAgger 数据。

每次运行都会保存可恢复的 `latest.pt`/检查点状态，以及 `opponent_stats.json`、
`deck_stats.json`、`league.json`、`gate.json`、`metrics.json`。`gate.json` 分别报告
纯策略和模型加卡组策略的结果，包括按对手类别统计的训练指标以及最终验证与晋级种子
组合。挑战者只有在成对比较达到 95% 证据、魔方期望值为正且基准性能下降不超过三个
百分点时才能晋级。在线学习检查点仍只能作为数据，必须通过相同的离线门禁。

`train-il` 和 `train-ppo` 的每次新训练都会独占一个输出目录。`--out` 指向尚未使用的
目录时直接使用该目录；如果目录已有训练产物，且 `--resume` 没有指向该目录内的检查点，
程序会自动创建同级的 `<目录名>-YYYYMMDD-HHMMSS-ffffff` 新目录，避免覆盖旧模型和
训练记录。继续训练同一目录内的检查点时仍写回原目录。实际输出目录会显示在命令结果和
`metrics.json` 的 `output_dir` 字段中。

分阶段的“战力 → 分配 → 魔方”课程、841 个实体的目录门禁、训练配置产物和失败即停止
的阶段命令见 [docs/curriculum-training.md](docs/curriculum-training.md)。

## 通用基础模型

`train-ppo --generalist` 会在 SnapComplete 主流卡组以及覆盖全部 514 张可组成十二张
卡组卡牌的确定性卡组上训练同一个策略。它不需要固定卡组，也不需要手写逐卡策略文件。
词表包含模块中的全部 607 个卡牌实体和 249 个地点。

```powershell
.\.venv\Scripts\python.exe -m snapbot.cli train-ppo `
  --generalist `
  --out runs\generalist-v1\cube-v1 `
  --resume runs\generalist-v1\allocation-v1\latest.pt `
  --curriculum-stage cube `
  --device cuda
```

已完成的引导训练和跨种子评估见 [docs/generalist-training.md](docs/generalist-training.md)。
打包候选模型位于 `runs/models/generalist-base-v1`，可用于调用方选择的卡组；
`promotion_passed=false` 表示它尚未达到更强的 50% 胜率冠军门禁。

## 风险

在主账号上自动操作真实客户端很可能违反服务条款，并可能导致账号被封。代码包含安全
边界，但不能保证永远不会被检测。运行 `shadow` 或 `assist` 之外的模式前，请先阅读
[docs/risk.md](docs/risk.md)。
