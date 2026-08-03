# Replay 版本玩法与数据边界审计

当前结论：**标准、无特殊能力的 v15/v16/v18/v19 已共同授权为 `modern-standard-1v1-v3` 教师时代。** 官方历史公告的精确生效日期仍缺失，因此 v15/v16/v18 的地图时代标记为 `unknown_map_epoch`，可用于 BC 训练但不用于当前地图强度评测；v19 继续作为独立验证与当前强度评测集。地图公平性变化只影响 `map_generation_epoch`，不否定核心规则训练价值。

## 证据标准

`Game.js` 对拍只证明一份文件能被正确重放；它不单独证明该文件使用了今天的玩法。正式放行标准 replay 必须同时具备：

1. 逐回合 JAX/原始 `Game.js` 状态对拍；
2. 官方客户端资源 URL、完整资源 SHA-256、摘录 SHA-256，以及独立的 resolved-order 状态证据；
3. 对回合顺序、将军捕获、增长周期、split、标准 1v1 地块/胜负五项规则给出明确结论；历史生效日期缺失时，只限制地图时代和当前地图强度评测，不自动否定核心规则训练资格。

2026-07-31 的官方首页快照显示客户端 `v31.4.2`，并记录城市/出生公平性、Tunnel、Chess Clock、UI 和匹配更新。当前包还内嵌了 `30.6.10`、`30.6.14`、`30.6.15`、`30.9.0`、`31.2.6` 和 `31.4.0` 的历史公告原文。机器可校验的客户端包、原文摘录及哈希保存在 [`replay-version-audit.example.json`](replay-version-audit.example.json) 和 [`replay-version-official-history.json`](replay-version-official-history.json)。

这组公告没有提供完整的历史生效日期，但官方 bundle 已明确区分 v11–v14 的 legacy alternating 与 v15+ 的 V3 priority 分支；新版 clean-room oracle 在固定七版本 140 局、118,358 帧上逐帧零分歧。两类证据共同确认标准 v15+ 的核心规则时代；`30.6.14`、`30.9.0`、`31.2.6` 的出生/城市公平性变化仍只记录为地图时代，不替代核心规则结论。

## 本地 replay 时间分布

以下是本地 API 缓存覆盖到的 decoded replay 分布（UTC），不是服务器完整历史，也不能单独证明玩法兼容：

| replay 格式 | 最早 | 最晚 | 本地文件数 | 当前门控 |
|---:|---|---|---:|---|
| 15 | 2025-04-01 | 2025-12-20 | 774 | `modern-standard-1v1-v3`，地图时代未知 |
| 16 | 2026-02-28 | 2026-04-23 | 979 | `modern-standard-1v1-v3`，地图时代未知 |
| 18 | 2026-04-27 | 2026-06-18 | 1,391 | `modern-standard-1v1-v3`，地图时代未知 |
| 19 | 2026-06-19 | 2026-07-18 | 197 | `current_teacher_format` |

七版本新版语义回归清单为 v11/v13/v14/v15/v16/v18/v19 各 20 局，共 140 局、118,358 决策帧，JAX/clean-room JS oracle 状态分歧为 0；旧 116,726 帧结果仅保留为历史记录。

## 核心边界与仍待补齐的时间信息

对 v15→v16、v16→v18、v18→v19，必须从官方历史公告逐项核对：

| 项目 | 当前结论 | 放行要求 |
|---|---|---|
| 双方回合与同回合动作顺序 | v15+ 使用 V3 priority；v11-v14 使用 legacy alternating | 继续保存公告与 bundle 证据；历史生效日期用于地图时代分层 |
| 将军捕获、领土转移、兵力折半 | 标准字段与 oracle 语义兼容 | 对 general trade 等特殊事件逐局能力检查 |
| 城市、将军、土地增长周期 | 标准 1v1 兼容 | 历史日期缺失时不进入当前地图强度结论 |
| split 语义 | 标准动作编码与结算兼容 | 特殊 modifier 或未知字段稳定隔离 |
| 标准 1v1 地块与胜负 | 标准、无队伍、无 AFK 子集 | 排除 custom modifier、特殊地块和队伍规则 |

用户指出的旧式“每个 turn 分成双方交替步骤”属于核心玩法差异；若边界证据确认存在，必须建立新的 `ruleset_epoch`，边界前 replay 不得混入现代 BC。反之，只有出生点、城市公平性或地图生成变化时，规则时代可以保持不变，只增加 `map_generation_epoch`。

## 当前官方快照中已识别的非核心变化

当前公告可见城市/出生公平性重做、Tunnel、Chess Clock、Torus、UI、聊天和匹配功能。它们不能被直接回溯为 v15/v16/v18 的历史结论；在取得生效时间后，应写入地图时代或 custom-mode 隔离，而不是修改标准 1v1 核心规则。历史公告中 `30.6.15` 的同回合优先级则必须按核心规则风险处理。

## 本轮审计结果

| 边界 | 官方原文 | 生效日期 | replay 格式映射 | 决策 |
|---|---|---|---|---|
| v15 -> v16 | 有（`30.6.14`、`30.6.15`） | 缺失 | bundle 能力映射已确认 | 同一 `modern-standard-1v1-v3` |
| v16 -> v18 | 有（`30.9.0`、`31.2.6`） | 缺失 | bundle 能力映射已确认 | 同一 `modern-standard-1v1-v3` |
| v18 -> v19 | 有（`31.2.6`、`31.4.0`） | 缺失 | bundle 能力映射已确认 | 同一 `modern-standard-1v1-v3` |

因此资格采用“核心规则时代”和“地图时代”分离的结果：标准 v15/v16/v18/v19 可重导 schema v3，v15/v16/v18 仍不进入当前地图强度结论。

## 当前数据治理验收

- 扩展教师集正在从标准 v15/v16/v18/v19 replay 重建；v15/v16/v18 进入训练，v19/latest-map
  进入验证和当前地图强度评测。最终局数、帧数与确认/匿名赛事视角以 schema v3 manifest 为准。
- schema v3 已严格绑定审计 SHA、导出器指纹、教师注册表 SHA 和逐局
  `teacher_provenance_sha256`。旧字段缺失的 manifest、sidecar 或帧记录会失败关闭。
- 旧的 43 局/28,196 帧 v19 manifest 只作为历史基线；扩展导出使用新审计、decoder 和教师视角
  指纹，必须在完整分片完成后进行两次字节级校验。
- `build_replay_provenance.py` 对所有队列按 `replay.id` 全局去重，当前覆盖 5,900 个唯一 ID；
  5,899 个可解码，1 个以 `replay_id_mismatch` 稳定隔离。provenance catalog SHA 为
  `b27f67a59cb78942e0cff60f0e0cfb5512c29b164afbf9910392d390f6923df5`。
- `audit_replay_behavior.py` 生成描述性行为事实，并对同回合动作执行可审计反事实比较：
  `legacy_alternating`（起始玩家为显式假设）、`modern_largest` 和 `modern_smallest`。
  只有预测顺序与观测顺序不同且最终状态哈希也不同的帧才计为可判别冲突；
  唯一匹配旧/新假设的帧才计入已解析证据。工具不输出完整棋盘，不单独放行任何旧版本。

## 已废止的 v16 时间假设扫描

固定 catalog `b27f67a59cb78942e0cff60f0e0cfb5512c29b164afbf9910392d390f6923df5`，
使用 `legacy_start_player=0`，扫描窗口为：

| 窗口 | replay | 可判别冲突帧 | 唯一匹配假设 | selection SHA | 决策 |
|---|---:|---:|---:|---|---|
| 2026-03-14 至 2026-03-23 | 70 | 78 | 4 | `3c1d2aa87b2ab0d7b243b24037d8f41a5807e98fab724ccc27cd4059ad5af3b7` | `boundary_evidence_insufficient` |
| 2026-04-06 至 2026-04-10 | 253 | 301 | 0 | `68c59d243b736d215779f48630d37be2452015e8f7ae33659ccc118f8df12ec1` | `boundary_evidence_insufficient` |

该扫描把 2026 年 v16 空档误当作核心规则切换位置，且旧实现以序列化顺序构造观测状态，
因此已标记为 `superseded_wrong_year_and_circular_observation`，不参与资格判断。两份完整 JSON 报告位于被 Git 忽略的
`wrmbot/runs/boundary-v16-old-v2.json` 和 `wrmbot/runs/boundary-v16-new-v2.json`；
仅保留作过程审计记录。

边界报告也提供 `merge_boundary_reports`：只有两侧各至少 10 局、20 个已解析冲突帧，
且没有未匹配证据时才返回 `boundary_candidate`；否则返回
`boundary_evidence_insufficient` 或 `boundary_evidence_conflicting`，并建议隔离两窗口之间
的半开时间区间。

## 门控策略

- `current_teacher_format`：标准 v15/v16/v18/v19，允许现代教师和 BC；v19 另作当前地图验证。
- `version_audit_pending`：仅适用于未来未确认的现代格式或时间窗口，当前标准 v15/v16/v18 不再使用该门控。
- `unaudited_legacy_version_not_teacher` / `historical_serialized_action_order`：v11/v13/v14，仅历史语义回归和策略研究。

代码中的 `VERSION_AUDIT` 是唯一执行门控。验证器要求获准的标准 replay 具备完整能力字段、明确兼容状态和哈希一致的一手证据；特殊能力或未知字段缺失时失败关闭。旧 schema v2 标签也会被拒绝，必须从原始 replay 重新导出 schema v3。

锦标赛 replay 保留赛事 URL、精确 ID 和证据等级；近期标准 1v1 赛事即使只有 discovery 证据，也可正式进入教师集。已知选手导出 `champion_human`，身份未知或有歧义时双方视角导出 `championship_anonymous`。
