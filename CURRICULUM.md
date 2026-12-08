# “力量 → 分配 → 魔方”训练课程

这是固定卡组的高质量训练流程。训练按三个阶段进行，阶段门禁不通过时不能只靠
增加回合数自动进入下一阶段。

## 一、适用场景

适合：

- 已经固定一副 12 卡卡组；
- 有可执行完整目录；
- 希望逐阶段提升进攻、两路分配和 Snap/Retreat 决策；
- 需要可复现的 checkpoint 和晋级证据。

不适合：

- 第一次验证环境；
- 没有完整 `data/catalog`；
- 只想观看模型能否加载。

首次安装请先按主 README 的合成数据流程做烟测。

## 二、前置检查

### 1. 检查目录

```powershell
.\.venv\Scripts\python.exe -m snapbot.cli catalog-audit `
  --root data\catalog
```

必须确认：

- 卡组 12 张卡均存在；
- 卡牌效果均可执行；
- 目录不是候选快照；
- 没有未解析规则；
- 训练门禁的 blocker 为空。

### 2. 检查卡组

```powershell
Get-Content runs\strong-guy.deck.json
```

卡组必须：

- 正好 12 张；
- 没有重复 ID；
- 每个 ID 都能被当前目录执行；
- 与实际游戏客户端中的卡组一致。

### 3. 检查策略

策略文件应与卡组 `model_id` 一致。基础放置、地形、Snap 和撤退规则由
`snapbot\live\data\base-game.strategy.json` 继承，卡组文件只写该卡组特有规则。

## 三、阶段 A：力量

目标：先学会把能量转换成总力量和战力效率，不训练 Snap/撤退。

建议命令：

```powershell
.\.venv\Scripts\python.exe -m snapbot.cli train-ppo `
  --out runs\curriculum\power `
  --fresh-init `
  --deck runs\my-deck.json `
  --deck-strategy runs\my-deck.strategy.json `
  --catalog-root data\catalog `
  --curriculum-stage power `
  --updates 16 `
  --matches 512 `
  --parallel-envs 16 `
  --epochs 4 `
  --minibatch 128 `
  --device cuda
```

重点指标：

- 总力量；
- 每点能量的力量；
- 出牌覆盖率；
- 地点采样；
- 解析失败数。

阶段门禁至少要求样本量充分、力量有提升、地点覆盖完整且没有解析失败。只运行
几局时出现 `advance=false` 是正常现象。

## 四、阶段 B：两路分配

目标：从“总力量更高”转向“稳定赢两路”，降低无效溢出。

```powershell
.\.venv\Scripts\python.exe -m snapbot.cli train-ppo `
  --out runs\curriculum\allocation `
  --resume runs\curriculum\power\stage-power.pt `
  --deck runs\my-deck.json `
  --deck-strategy runs\my-deck.strategy.json `
  --catalog-root data\catalog `
  --curriculum-stage allocation `
  --curriculum-baseline runs\curriculum\power\power_metrics.json `
  --updates 16 `
  --matches 512 `
  --parallel-envs 16 `
  --device cuda
```

重点指标：

- 两路胜率；
- 第二路差值；
- 溢出力量；
- 力量回退。

只有上一阶段 `advance=true` 且本阶段满足门禁时，才继续下一阶段。

## 五、阶段 C：魔方决策

目标：在已有出牌能力上学习 Snap、Retreat 和长期魔方收益。

```powershell
.\.venv\Scripts\python.exe -m snapbot.cli train-ppo `
  --out runs\curriculum\cube `
  --resume runs\curriculum\allocation\stage-allocation.pt `
  --deck runs\my-deck.json `
  --deck-strategy runs\my-deck.strategy.json `
  --catalog-root data\catalog `
  --curriculum-stage cube `
  --curriculum-baseline runs\curriculum\allocation\allocation_metrics.json `
  --updates 16 `
  --matches 512 `
  --parallel-envs 16 `
  --device cuda
```

重点指标：

- 平均魔方收益；
- 胜率；
- 撤退率；
- 错误撤退；
- 对手撤退；
- 不同随机种子的稳定性。

训练胜率不能代替固定评估。晋级必须与旧冠军使用配对评估，并同时满足胜率和
魔方收益要求。

## 六、评估与晋级

至少执行：

```powershell
.\.venv\Scripts\python.exe -m snapbot.cli eval `
  --checkpoint runs\curriculum\cube\stage-cube.pt `
  --opponent greedy `
  --matches 800 `
  --device cuda
```

晋级原则：

- 对固定贪心对手胜率至少 50%；
- 平均魔方收益为正；
- 配对置信区间支持提升；
- 同时评估卡组两侧和不同座位；
- 评估集与训练对手池分离；
- 不允许只根据一局或一次更新晋级。

## 七、监督脚本

```powershell
.\.venv\Scripts\python.exe `
  tools\rl_supervisor\supervise.py `
  --metrics runs\curriculum\cube\metrics.json
```

脚本可能返回：

- `continue`
- `reduce_learning_rate`
- `increase_exploration`
- `rollback`
- `stop_for_diagnosis`
- `collect_more_data`

它只调整学习率、采样量、epoch 和探索率，不会自动修改动作空间、奖励函数、
网络结构、卡组或安全边界。

## 八、常见失败

- 目录未通过门禁：先补规则和测试，不要开始 PPO。
- 短烟测未晋级：样本不足，属正常。
- 值损失尖峰且魔方收益差：回滚并诊断。
- 熵持续坍缩：适度提高探索。
- 评估没提升但覆盖率上升：不能视为模型变强。
- 在线更新后变差：停止在线更新，回到已离线晋级的 checkpoint。
