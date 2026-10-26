# 连续天梯 MCP Agent 设计

## 目标

在现有 `snapbot` 仓库上增加一条可持续运行的 Marvel Snap 天梯自动化链路：

- 通过本地 MCP server 向模型暴露结构化游戏状态、卡牌知识和语义动作。
- 使用 Agents SDK 在单局中运行受控 Agent loop。
- 使用外层状态机完成连续天梯：结算、冷却、开始下一局和故障恢复。
- 首版使用预先配置的固定卡组。
- 持续同步最新全部卡牌和地点数据。
- 从自己的实际对局及对手可见操作中积累卡牌配合经验。

目标是让模型参与战术推理，同时由本地代码保证动作合法、状态不过期、失败可停止、历史可追溯。

## 非目标

- 首版不自动生成卡组，也不根据环境动态换卡组。
- 首版不接入外部攻略、卡组网站、环境数据或视频字幕作为 combo 经验来源。
- 首版不开发强化学习或模仿学习流程。
- 不开发网络协议注入、请求构造或反检测能力。
- 不支持移动端客户端。

## 设计原则

1. 模型只处理语义局面和合法动作，不接触鼠标坐标或任意输入能力。
2. 游戏执行层是唯一可以读取客户端状态和写入输入事件的组件。
3. 模型只能看到玩家在当前局面下可见的信息；向模型输出状态前必须执行可见性过滤。
4. 规则推理、真实对局经验和模型判断分别保存，不能混成不可解释的单一分数。
5. 单局 Agent 会话有界，跨局状态由外层状态机维护。
6. 数据源失败时使用最近一次通过校验的快照；无法确认数据足够新时阻止开始新局。
7. 所有实际动作先校验后执行，完成后重新观察，不盲目重放。

## 总体架构

```text
LadderSupervisor
  |- fixed deck configuration
  |- per-match SnapAgentRunner
  |    |- Agents SDK agent loop
  |    `- local MCP client
  |- GameAdapter through Snap MCP server
  |- SQLite repository
  `- stop / cooldown / retry policy

Snap MCP Server
  |- visibility-filtered observation
  |- semantic action validation and execution
  |- card and synergy queries
  `- session and ladder status

Card services
  |- CatalogSync
  |- AbilityIndex
  `- ComboMemory

Marvel Snap PC client
  |- local state files
  `- Windows UI input
```

### LadderSupervisor

负责跨局流程，不负责具体出牌：

- 检查运行环境、单实例锁和停止开关。
- 同步并验证卡牌目录。
- 验证固定卡组配置。
- 识别大厅、对局、结算和异常界面。
- 为每局创建独立的 `SnapAgentRunner`。
- 在明确检测到结算后记录结果，执行冷却并开始下一局。
- 在不可恢复错误、连续失败或达到停止条件时进入 `PAUSED`。

### SnapAgentRunner

每局创建一个 Runner 和一个独立 Agent 会话。一个 Agent run 在局内持续执行：

```text
observe -> reason -> query knowledge -> execute action -> observe
```

局结束后保存结果并销毁该局会话。长期经验通过 Combo Memory 工具查询，而不是保留所有历史对话。

### Snap MCP Server

作为本地私有 MCP server 运行，首版使用 stdio transport 连接 Agents SDK。它不向公网暴露端口。

MCP 工具分为以下类别：

- 只读局面工具：`observe_game`、`get_session_status`。
- 只读知识工具：`get_card`、`get_synergies`、`get_combo_memory`。
- 受控写工具：`execute_action`。
- 生命周期工具：`get_ladder_status`、`request_stop`。

只读工具标记 `readOnlyHint: true`。`execute_action` 必须标记会改变外部状态，并带有严格输入 schema。开始下一局、选择固定卡组和配置生命周期由 Supervisor 调用本地服务完成，不向模型开放自由操作。

### GameAdapter

封装现有 `snapbot.live` 能力：

- 读取客户端状态文件并解析可见局面。
- 定位 SNAP 窗口。
- 执行拖拽、点击和界面切换。
- 把坐标操作隐藏为语义动作。
- 执行后验证动作是否真实生效。

### Card Services

- `CatalogSync`：同步、校验和版本化卡牌与地点目录。
- `AbilityIndex`：把效果描述转换为可查询的结构化能力。
- `ComboMemory`：保存实战中的配合证据和聚合统计。

## 外部接口

### `observe_game`

返回：

```json
{
  "snapshot_id": "opaque-versioned-id",
  "client_revision": 42,
  "phase": "in_match",
  "match": {
    "match_id": "visible-client-id",
    "turn": 3,
    "energy": 3,
    "snaps_left": 1,
    "stake": 2,
    "priority": true
  },
  "hand": [],
  "board": [],
  "locations": [],
  "legal_actions": [
    {
      "action_id": "play:<hand-eid>:<lane>",
      "kind": "play",
      "card": {},
      "lane": 0
    }
  ]
}
```

不得返回对手未揭示手牌、不可见牌库顺序或仅供客户端内部使用的隐藏字段。

### `execute_action`

输入：

```json
{
  "snapshot_id": "opaque-versioned-id",
  "action_id": "play:<hand-eid>:<lane>"
}
```

处理顺序：

1. 验证 `snapshot_id` 仍对应当前客户端状态。
2. 验证动作出现在该快照的 `legal_actions` 中。
3. 检查当前没有其他动作正在执行。
4. 执行对应的语义 UI 操作。
5. 重新观察并验证预期状态变化。
6. 记录动作、耗时、校验结果和错误。

返回结果至少包含 `accepted`、`executed`、`verified`、`state_changed`、`reason` 和 `record_id`。调用方必须重新调用 `observe_game`，不得依赖旧快照继续选择动作。

### `get_card`

按 `def_id` 返回中英文名称、费用、战力、系列、原始效果、结构化能力、目录版本和解析可信度。

### `get_synergies`

接受当前 `snapshot_id`，以及可选的主卡或候选动作。返回与当前手牌和场面相关的一至两跳配合边，并附带来源文本和证据类型。

### `get_combo_memory`

按当前 `snapshot_id` 返回相关历史组合的聚合统计和少量原始对局引用。只返回当前可见卡牌和候选动作相关经验。

## 连续天梯状态机

```text
CHECK_ENV
  -> ACQUIRE_LOCK
  -> SYNC_CATALOG
  -> VERIFY_DECK
  -> FIND_LOBBY
  -> START_MATCH
  -> RUN_AGENT
  -> MATCH_ENDED
  -> RECORD_RESULT
  -> COOLDOWN
  -> START_NEXT_MATCH
```

### 正常流程

1. 启动时获取单实例锁。
2. 检查卡牌目录、固定卡组配置和客户端可用性。
3. 从大厅选择固定卡组并开始第一局。
4. 每局创建新的 Agent Runner 和会话。
5. 当客户端状态明确进入结算态时结束该局 Agent run。
6. 写入战绩和 Combo Memory 后进入冷却。
7. 冷却结束且所有停止条件未触发时开始下一局。

### 固定卡组

首版配置包含：

- 卡组名称。
- 12 个卡牌 `def_id`。
- 在客户端中定位该卡组所需的信息。
- 是否允许在卡组不是当前激活卡组时自动切换。

启动时验证卡组结构，并从账号收藏信息确认所需卡牌均可见。无法确认时停止，不尝试使用其他卡组。

### 界面识别

状态机优先使用结构化客户端状态。窗口标题或截图只用于消解结构化状态无法区分的界面。

必须区分以下阶段：

- 客户端不存在。
- 大厅。
- 选择或确认卡组。
- 对局开始中。
- 回合行动。
- 回合揭示。
- 对局结算。
- 未知界面。

任何无法确认的界面都进入 `PAUSED`。

## 动作事务

动作 ID 由服务端生成，模型不能拼接任意坐标。首版动作类型：

- `play`
- `end_turn`
- `snap`
- `retreat`

每个快照包含唯一 `snapshot_id`。`snapshot_id` 由客户端状态版本和内容哈希共同生成。

动作执行需要满足：

- 同一 `action_id` 在同一快照中只能被执行一次。
- 执行期间持有动作锁。
- 执行完成后验证至少一个与动作相关的可观察变化。
- 验证失败后不得直接重试原动作，必须先重新观察。
- 同一回合连续校验失败达到上限后暂停。

## 最新卡牌数据

### 主数据源

卡牌和地点使用以下 untapped.gg 公开 JSON：

```text
https://snapjson.untapped.gg/v2/latest/en/cards.json
https://snapjson.untapped.gg/v2/latest/zh/cards.json
https://snapjson.untapped.gg/v2/latest/en/locations.json
https://snapjson.untapped.gg/v2/latest/zh/locations.json
```

这些接口是第三方社区数据源，不作为官方 API 承诺。完整数据以通过本地验证的最新快照为准。

### 同步策略

- 启动时同步一次。
- 运行期间默认每 15 分钟检查一次。
- 使用 `ETag` 和 `Last-Modified` 做条件请求。
- 资源未变化时不重新解析。
- 资源变化时下载全部四个文件到暂存目录。
- 暂存数据通过校验后原子切换为当前快照。

### 快照校验

新快照必须满足：

- 四个资源都成功下载且可解析。
- 中英文卡牌 `defId` 集合完全一致。
- 中英文地点 `defId` 集合完全一致。
- `defId` 无重复。
- 卡牌和地点名称、效果描述不为空。
- 条目数量和字段覆盖率与上一快照相比没有异常下降。
- 保留全部卡牌、技能、衍生物和特殊对象，不按收藏或发布状态过滤。

失败时保留旧快照，不覆盖当前版本。

### 新鲜度策略

每次快照保存：

- `catalog_version`
- 四类资源的 ETag
- `Last-Modified`
- 下载时间
- 内容哈希
- 校验报告

若连续 24 小时无法成功验证远端版本，Supervisor 默认阻止开始新局。运行中的对局可以完成，但停止后再检查目录。

若客户端报告的数据版本明显领先目录，同样标记为过期。

## 卡牌能力与配合索引

每条目录记录同时保留原始文本和结构化能力。

### 原始文本

- 中英文名称。
- 中英文完整效果。
- 费用、战力、系列。
- `defId` 和来源字段。
- 来源 URL、ETag 和内容哈希。

### `AbilitySpec`

结构化能力至少表达：

- 触发事件。
- 条件。
- 目标范围。
- 目标筛选。
- 操作。
- 数值或公式。
- 持续时间。
- 是否随机。
- 原文证据片段。
- 解析状态和可信度。

已知语法使用确定性解析器。歧义描述由模型生成受 schema 约束的 JSON，并验证每个结构化操作都能追溯到原文。无法可靠解析的条目进入 `unresolved` 状态，但不能从目录中删除。

### 配合边

配合边表达方向和有条件关系：

```text
source card/event
  -> required context
  -> target card/payoff
  -> observed or inferred benefit
```

候选关系来自：

- 摧毁及其被摧毁触发。
- 弃牌及其弃牌获益。
- 移动及其移动获益。
- 添加、复制和手牌增长。
- 能量、费用和抽牌变化。
- 持续效果与区域、费用、战力和牌数条件。
- 地点事件与卡牌触发。

每条边保留原文证据。模型可以撤销或质疑低可信度推理，但不能删除原始事实。

## Combo Memory

首版只学习自己的实际对局和对手可见操作，不导入外部攻略、公开卡组、环境数据或视频内容。

### 原始记录

每次动作保存：

- 对局和回合。
- 动作前可见局面。
- 模型选择的动作。
- 服务端校验结果。
- 动作后可见局面。
- 揭示顺序、战力变化和可观察触发。
- 最终胜负和魔方结果。

### 归因

对局结束后离线分析：

1. 找到同一事件或连续回合中相关的可见卡牌。
2. 与 `AbilitySpec` 和配合边进行匹配。
3. 比较动作前后可见状态。
4. 关联最终胜负和魔方收益。
5. 保存结论和原始证据。

组合状态：

- `confirmed`：观察到符合规则的效果触发。
- `unconfirmed`：发生共现，但没有足够结果证据。
- `failed`：条件满足但预期效果未发生。
- `insufficient_evidence`：随机、延迟或信息不足。

### 聚合

对每个组合维度保存：

- 出现次数。
- 成功触发次数。
- 失败次数。
- 平均可见战力影响。
- 对局胜率。
- 魔方收益。
- 最近观察时间。
- 效果文本版本。

统计使用平滑处理，避免一两局偶然结果被当成稳定经验。

### 版本失效

卡牌费用、战力或效果文本哈希变化时：

- 旧经验保留用于审计。
- 组合标记为 `stale_after_patch`。
- 旧统计不再作为当前强度的首要证据。
- 新对局积累后重新建立统计。

### 检索

Agent 通过 `get_combo_memory` 按当前局面召回相关经验，不直接读取历史表。默认只返回：

- 当前手牌参与的组合。
- 当前场上卡牌参与的组合。
- 当前候选动作可以触发的组合。
- 最多两跳的相关关系。

## 持久化

SQLite 数据库保存：

- `catalog_snapshots`
- `ability_records`
- `ladder_runs`
- `matches`
- `turns`
- `decisions`
- `tool_calls`
- `actions`
- `combo_observations`
- `combo_stats`

原始目录快照、截图和结构化对局数据可以分目录保存，并在数据库中记录路径和哈希。

数据库只保存运行需要的字段，不保存认证 token、cookie、API key 或无关账号信息。

## 错误处理与恢复

### 局部可恢复

- 快照过期：重新观察。
- 模型选择了非法动作：返回错误并要求重新选择。
- 网络或模型临时失败：指数退避，有限次数重试。
- 动作验证暂时失败：重新观察，不重放旧动作。
- 卡牌目录同步失败：继续使用最近健康快照并记录告警。

### 必须暂停

- 客户端窗口消失。
- 结构化状态为空或持续不变。
- 未知界面。
- 固定卡组缺失或卡牌不可确认。
- 卡牌目录过期超过 24 小时。
- 连续动作被拒绝。
- 同一对局超过时间上限。
- 同一界面连续重试超过上限。

进入 `PAUSED` 时保存：

- 最近一次可见状态。
- 当前状态机阶段。
- 最近工具调用。
- 截图。
- 错误原因。
- 建议的人工处理步骤。

### 停止条件

- F12。
- `runs/STOP` 文件。
- 最大连续局数。
- 最大运行时长。
- 最大连续故障次数。
- 单局最大时长。

### 并发

Supervisor 启动时获取独占文件锁。已有一个实例运行时，第二个实例必须直接退出，不能争用输入。

## 测试

### 卡牌目录

- 中英文 `defId` 完全一致。
- 所有条目字段完整。
- 重复 `defId` 被拒绝。
- ETag 未变化时不重新下载和解析。
- 损坏、缺字段或异常缩小的快照不会替换当前版本。
- 新卡和改版卡能够被增量索引。
- 过期快照阻止新局。

### MCP 与动作

- 工具 schema 接受合法参数并拒绝非法参数。
- 非法动作、过期快照、重复动作和错误回合被拒绝。
- 动作执行后必须重新观察。
- 执行超时和客户端退出能返回结构化错误。
- 模型无法访问坐标操作和隐藏信息。

### 状态机

使用模拟客户端和假时钟覆盖至少 100 次状态转换：

- 正常开局、结算和续局。
- 固定卡组缺失。
- 卡牌目录过期。
- 动作失败和连续点击失败。
- 模型调用超时。
- 断线和窗口消失。
- 未知界面。
- F12 和 `runs/STOP`。
- 第二个 supervisor 启动。

### Combo Memory

- 只记录可见卡牌和可见动作。
- 正常、失败、随机和证据不足的连锁归因正确。
- 改版后旧经验被标记过期。
- 聚合统计可由固定测试对局复现。
- 检索只返回与当前局面相关的组合。

### 验收

1. 所有单元和集成测试通过。
2. 模拟客户端连续运行 20 局，无重复动作、无限重试或状态机失控。
3. 使用固定卡组在真实客户端连续完成 5 局。
4. 每局都能正确识别开始和结算。
5. 任一故障注入都能进入可人工恢复的 `PAUSED`。
6. 数据库能完整重建每局决策链和 combo 归因。

## 实施顺序

1. 目录同步、校验和版本化缓存。
2. 卡牌能力索引和配合边查询。
3. MCP 只读工具和本地 stdio 接入。
4. GameAdapter 的可见状态规范化与合法动作生成。
5. 动作事务、执行后验证和停止机制。
6. 单局 Agents SDK Agent loop。
7. 固定卡组与连续天梯 Supervisor。
8. Combo Memory 归因、聚合和检索。
9. 模拟状态机测试、真实客户端校准和 5 局验收。

## 安全边界

- 向模型输出的局面必须经过玩家可见性过滤。
- MCP server 首版只监听本地 stdio。
- 不把 API key、账号标识或认证材料放入模型上下文。
- 不向模型提供任意鼠标、键盘或坐标工具。
- 所有动作由本地 schema、快照版本和合法动作集合共同校验。
- 每局有最大工具调用数和最大运行时间。
