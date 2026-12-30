# 游戏卡组分享码

当前桌面客户端的紧凑卡组分享码不需要查询账号收藏，也不包含卡牌等级、边框、皮肤或
自定义效果。它只由按顺序排列的 12 个 `CardDefId` 决定，因此同样的 12 张牌输入
相同的顺序会得到相同的代码。

## 编码规则

1. 对每个 `CardDefId`，删除所有小写元音 `a e i o u y`。大写元音和数字保留。
2. 在这个短名后追加原始 `CardDefId` 长度的**无前导零大写十六进制**文本。
   例如 10 写成 `A`，16 写成 `10`。
3. 按卡组顺序用英文逗号连接 12 个短名。
4. 对整段 ASCII 文本做标准 Base64 编码，保留末尾填充。

例如 `StrongGuy` 长 9 个字符，删除小写 `u`、`y` 后得到 `StrngG`，再追加 `9`，
最终短名是 `StrngG9`。`AntiPolarMagneto` 长 16 个字符，短名是
`AntPlrMgnt10`。

卡组顺序会影响代码字节，但游戏导入后得到同一组 12 张牌。编码器不会排序输入。

## 命令

从项目现有的活动卡牌目录解析卡牌 ID 或英文显示名，并输出一个卡组代码：

```powershell
.\.venv\Scripts\python.exe -m tools.deck_code `
  CaptainBritain CalibanHorseman Jubilee ArthurPendragon `
  EnSabahNur CaptainMarvel IronLad DragonLord Gorr `
  AntiPolarMagneto DrDoomDoomsday SirPercyBlackKnight
```

也可以直接读取卡组 JSON 的 `card_def_ids`：

```powershell
.\.venv\Scripts\python.exe -m tools.deck_code `
  --deck-json runs\new-sabah-dump.deck.json
```

工具要求恰好 12 张不重复、不是衍生令牌且存在于活动卡牌目录的牌。遇到刚发布但本地
目录尚未收录的牌时，先运行 `catalog-sync --source snapcomplete`。

## New Sabah Dump

模型原牌表按现有顺序得到的当前客户端分享码：

```text
Q3B0bkJydG5FLENsYm5IcnNtbkYsSmJsNyxBcnRoclBuZHJnbkYsRW5TYmhOckEsQ3B0bk1ydmxELElybkxkNyxEcmduTHJkQSxHcnI0LEFudFBsck1nbnQxMCxEckRtRG1zZEUsU3JQcmNCbGNrS25naHQxMw==
```

## 客户端证据

- 客户端 `GameAssembly.dll` SHA-256：
  `25CFC489A60CF8F680CD11BA3D464BA66FFB2E08A3EED99D8C0538288D065A24`
- `global-metadata.dat` SHA-256：
  `049F27396D3A220DC2DECA25EFA84D9557CC3B9E7888C9FD6C8AE1CB642C7A40`
- `ShortDeckSharingConverter.Encode` 调用 `ShareableDeck.ToString`，后者以
  `includeVariant=false` 调用 `BuildDeckString`，再对每个
  `ShareableCard.GetCardCode` 的结果做 Base64。
- `ShareableCard.GetCardCode` 调用 `ToShortCode(CardDefId.ToString())`。
  `ToShortCode` 的过滤委托使用客户端字符串 `aeiouy`，随后调用
  `Int32.ToString("X")` 追加原 ID 长度。
- `CubeUtil.Base64Encode` 使用 UTF-8 取得字节并调用
  `Convert.ToBase64String`，因此输出是带标准 `=` 填充的普通 Base64。
- 仓库保留的原生伪代码在
  `data/client/deck-sharing-25CFC489/` 和
  `data/client/deck-sharing-companions-25CFC489/`，可用
  `tools/ghidra/deck-sharing.regex` 重新导出。
- 用同一个编码器按分享码中保存的顺序编码 Strong Guy 的 12 张牌，所得结果与项目
  已保存的真实代码逐字节一致；`tests/test_deck_code.py` 保留了这个已知向量。
