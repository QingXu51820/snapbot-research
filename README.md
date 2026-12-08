# Snapbot 研究版

这是一个非官方的 MARVEL SNAP 研究项目，包含规则模拟器、卡组解析、
模仿学习、PPO 自对弈、模型评估，以及可选的 Windows 实机控制层。

Python 包名为 `snapbot`，源代码使用 Apache-2.0 许可证。仓库主要提供：

- 可离线运行的卡牌、地点和回合规则模拟器；
- 本地客户端状态文件解析器；
- 行为克隆和 PPO 自对弈训练；
- 带合法动作掩码的实体 Transformer 模型；
- checkpoint、联赛、评估和晋级工具；
- 与 [snapbot-live](https://github.com/QingXu51820/snapbot-live)
  配套的实机决策代码。

MARVEL SNAP、卡牌名称、卡图和游戏文本的权利归各自权利人所有。本项目与
Second Dinner、Marvel、Nuverse 没有隶属或授权关系。游戏数据不会因为本仓库
的代码许可证而重新授权，详见 [DATA_NOTICE.md](DATA_NOTICE.md)。

## 先看结论

- 只想训练：使用本仓库和仓库内置的小型规则集即可开始。
- 想直接对战：还需要下载模型，并构建
  [snapbot-live](https://github.com/QingXu51820/snapbot-live)。
- 想使用完整环境和当前赛季全部卡牌：必须自己提供有权使用的完整
  `data/catalog` 目录。
- 没有完整目录时，新版本会回退到内置规则继续启动，但新卡牌和特殊地点可能
  识别不完整。
- 自动操作可能违反游戏服务条款，存在账号处罚风险。请先用被动或辅助模式。

## 一、环境要求

推荐环境：

- Windows 10/11 x64；
- Python 3.11、3.12 或 3.13；
- NVIDIA 显卡可选；
- 实际对战需要 Steam 版 MARVEL SNAP；
- 实际对战需要 .NET 8 SDK、BepInEx 6 IL2CPP 和已生成的 Interop DLL。

不建议使用来源不明的 Python 环境，也不要把整个项目放在包含空格或中文路径的
目录中。本文示例使用：

```text
D:\workspace\
  snapbot-research\
  snapbot-live\
```

## 二、安装训练仓库

```powershell
cd D:\workspace
git clone https://github.com/QingXu51820/snapbot-research.git
cd snapbot-research

python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev,ml,live]"
```

如果使用 RTX 50 系列或其他 Blackwell 显卡，建议单独安装 CUDA 12.8 版本：

```powershell
.\.venv\Scripts\python.exe -m pip install `
  --index-url https://download.pytorch.org/whl/cu128 torch
```

安装后检查：

```powershell
.\.venv\Scripts\python.exe -m snapbot.cli --help
.\.venv\Scripts\python.exe -m pytest -q
```

完整测试中，需要私有 `data/catalog` 的集成测试会自动跳过；这不代表代码失败。

## 三、不依赖真实对局数据完成训练

下面是最小可运行流程，不需要账号、录像或完整卡牌目录：

```powershell
.\.venv\Scripts\python.exe -m snapbot.cli demo-data `
  --out runs\demo

.\.venv\Scripts\python.exe -m snapbot.cli dataset `
  --out runs\demo\il.npz `
  --expert-episodes 64

.\.venv\Scripts\python.exe -m snapbot.cli train-il `
  --dataset runs\demo\il.npz `
  --out runs\demo\il `
  --epochs 5 `
  --device auto
```

运行一个很短的 PPO 自对弈烟测：

```powershell
.\.venv\Scripts\python.exe -m snapbot.cli train-ppo `
  --out runs\demo\ppo `
  --updates 2 `
  --matches 8 `
  --eval-matches 8 `
  --device auto
```

短时间训练只用于验证环境能正常运行，不能用于证明模型强度。选择或发布模型前，
至少应使用固定随机种子进行数百到数千场确定性评估，并同时查看胜率、平均魔方
收益和撤退行为。

## 四、下载现成模型

模型不直接放在 Git 历史中，而是放在
[模型发布页](https://github.com/QingXu51820/snapbot-research/releases/tag/models-v1.0.1)。

安装两个模型：

```powershell
.\models\download-models.ps1 -Model all
```

只安装一个：

```powershell
.\models\download-models.ps1 -Model generalist-base-v2
.\models\download-models.ps1 -Model strong-guy
```

两个模型的区别：

| 模型 | 适用方式 | 状态 |
|---|---|---|
| `generalist-base-v2` | 可作为第一个通用卡组项的模型 | 可加载候选，但未通过 50% 晋级门槛 |
| `strong-guy` | 固定 Strong Guy 十二卡卡组 | 已通过 800 场配对晋级门禁，推荐首次实机验证 |

下载脚本会校验 ZIP 的 SHA-256，然后解压并复制到 `runs\models`。安装完成后，
重新打开控制台或点击“刷新配置”。

没有完整 `data/catalog` 时，优先选择 `Generalist Starter`；这个入门卡组的
全部 12 张卡都包含在仓库内置规则中。

详细模型说明、指标和校验值见 [MODELS.md](MODELS.md)。

## 五、构建对战端

模型仓库只负责决策，Windows 控制面板和 BepInEx 桥接在另一个仓库：

```powershell
cd D:\workspace
git clone https://github.com/QingXu51820/snapbot-live.git
cd snapbot-live

$env:MARVEL_SNAP_DIR = "D:\steam\steamapps\common\MARVEL SNAP"
.\build.ps1
```

如果游戏不在默认 Steam 目录，请把 `MARVEL_SNAP_DIR` 改成真实的
`SNAP.exe` 所在目录。

构建成功后运行：

```powershell
.\dist\SNAP自动对战\SNAP自动对战.exe
```

建议第一次实机运行时：

1. 先关闭游戏内的自动领取奖励；
2. 回到游戏主界面，不要在对局或加载页启动控制台；
3. 选择 `Strong Guy · strong-guy`；
4. 对局数设为 `1`；
5. 确认日志出现“match started”；
6. 观察一局结束后再增加对局数。

## 六、屏幕方向、分辨率和窗口兼容性

部分电脑只有在竖屏、窄高窗口或特定分辨率下才能正常识别 UI 和按钮。根据实际
反馈，以下设置更容易成功：

- 游戏窗口保持竖屏或窄高比例；
- 不要使用被系统强制拉伸的全屏模式；
- Windows 缩放建议先使用 100%；
- 游戏窗口必须完整可见，不能被控制台、任务栏或其他窗口遮挡；
- 切换方向或分辨率后，必须重启游戏和 BepInEx 桥接；
- 运行中不要旋转屏幕、改变 DPI 缩放或拖动改变窗口比例。

如果当前是横屏且点击位置错误，可以按以下顺序排查：

1. 退出正在运行的自动任务；
2. 完全关闭 SNAP；
3. 把游戏切为竖屏/窄高窗口；
4. 重新打开 SNAP，确认进入主界面；
5. 重新打开控制台；
6. 只运行 1 局进行验证。

使用 BepInEx 直接点击时，理论上不依赖横竖屏；但旧版坐标点击、旧布局文件和
某些 UI 重排场景仍然会受宽高比影响。本项目现已优先使用桥接提供的 UI 路径和
实例 ID，教程仍把“竖屏可运行”保留为兼容性排查项，而不是写死为规则。

## 七、常见错误

### `no active SnapComplete catalogue snapshot`

旧版代码会把完整目录当作必需条件，所以下载了模型也会直接退出。

解决方式：

1. 更新 `snapbot-research` 到最新版；
2. 重新构建或至少重新打开控制台；
3. 没有完整目录时，新版本会提示后回退到内置规则；
4. 如果要使用当前赛季全部卡牌，请把有权使用的目录放到
   `data\catalog`，再运行：

```powershell
.\.venv\Scripts\python.exe -m snapbot.cli catalog-audit `
  --root data\catalog
```

### `TimeoutError: home navigation button not found`

这通常表示：

- 游戏还没进入主界面；
- 游戏正在加载；
- 当前界面不是控制代码认识的页面；
- 窗口被遮挡；
- 横竖屏或 DPI 切换后 UI 层级发生变化。

处理：回到主界面、关闭自动领取、重启游戏，再启动任务。奖励领取失败应被视为
非致命提示，不应阻止进入对战。

### `TimeoutError: match is still active`

自动领取奖励时对局已经开始或尚未结算。关闭“自动领取任务奖励/商店奖励/
每日代币”，先打完当前对局，或等回到主界面后再开启。

### `checkpoint not found`

通常是模型没有安装到正确位置。重新运行：

```powershell
.\models\download-models.ps1 -Model strong-guy -Force
```

然后检查：

```text
runs\models\strong-guy\best.pt
runs\models\strong-guy\model.json
runs\models\strong-guy\vocab.json
```

### 能找到模型，但没有卡组或策略

重新打开控制台，或点击“刷新配置”。Strong Guy 包应同时安装：

```text
runs\strong-guy.deck.json
runs\strong-guy.strategy.json
```

### 控制台退出码为 2

向上查看第一条红色错误。退出码本身不是根因；常见根因包括目录缺失、
checkpoint 不存在、Python 路径错误、桥接未启动、模型清单不可用。

### 对局能开始但没有点击

检查：

- 游戏窗口是否完整可见；
- `127.0.0.1:51888` 是否能连接；
- 日志中是否出现 `match started`；
- `runs\STOP` 是否残留；
- 是否切换过横竖屏但没有重启游戏。

## 八、使用更大的卡牌目录

仓库内置目录故意较小。要训练当前赛季全卡牌，需要有权限使用的完整目录快照，
放到 `data\catalog`。本仓库不会携带 SnapComplete 数据库快照、抓取资源、
真实账号录像或他人对局数据。

远程目录接口默认关闭；只有在明确拥有使用权限时才配置环境变量。

## 九、固定卡组训练

卡组必须包含 12 个唯一且可执行的卡牌 ID：

```json
{
  "name": "我的卡组",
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

训练命令：

```powershell
.\.venv\Scripts\python.exe -m snapbot.cli train-ppo `
  --deck runs\my-deck.json `
  --catalog-root data\catalog `
  --out runs\my-deck-v1 `
  --updates 200 `
  --matches 32 `
  --device auto
```

模型、训练课程和评估原理见：

- [ARCHITECTURE.md](ARCHITECTURE.md)
- [CURRICULUM.md](CURRICULUM.md)
- [GENERALIST.md](GENERALIST.md)
- [RISK.md](RISK.md)

## 十、日志、隐私和停止方式

- 正常日志在控制台显示；
- 完整结果在 `runs\autoplay`；
- 停止时写入 `runs\STOP`；
- 暂停时写入 `runs\PAUSE`；
- 不要公开 `runs`、`GameState.json`、`AccountState.json`、账号截图或桥接诊断；
- 中途停止应只结束对应的 Python 进程，不要终止整棵可能包含 SNAP 的进程树。

## 许可证

原创源代码使用 [Apache-2.0](LICENSE)。第三方说明见 [NOTICE](NOTICE)。
提交规则见 [CONTRIBUTING.md](CONTRIBUTING.md)，安全问题见
[SECURITY.md](SECURITY.md)。
