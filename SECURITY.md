# 安全说明

## 不要公开的数据

请不要在 Issue、Discussion 或演示视频中公开：

- `runs` 目录；
- `GameState.json`；
- `AccountState.json`；
- Cookie、令牌或授权头；
- 带账号名的截图；
- BepInEx 完整诊断日志；
- 私有训练集和模型 checkpoint。

## 本地桥接

桥接只监听 `127.0.0.1:51888`，没有网络认证。不要把端口映射到公网，也不要
添加允许外部访问的防火墙规则。

## 漏洞报告

请优先使用 GitHub 的 Private Security Advisory 私密报告漏洞。提交时给出：

- 受影响版本；
- 复现步骤；
- 最小日志；
- 已脱敏的堆栈信息。

不要在公开 Issue 中附上账号状态文件或可识别个人信息。
