# WrmBot

这是 **WrmBot** 的第一方工程。WrmBot 是一个面向 Generals.io 的规则引导型
混合 Bot。当前 `0.3.0` 版本完成 R1 的第一版：schema v3 契约、确定性候选
生成、固定基线选择和单步滚动执行。核心包不包含 JAX、NumPy 或训练代码。

> 这是 Research Preview。第一方代码采用仓库根目录的 [MIT License](../LICENSE)；
> 训练输出、replay 和 checkpoint 不随代码发布。

规则层根据一个不可变的观测快照重新生成 `PASS`、`FREE_ACTION`、`EXPAND`、
`GATHER`、`CAPTURE_CITY`、`DEFEND_GENERAL` 和 `INTERCEPT` 候选。R1 固定选择器使用
`DEFEND_GENERAL > INTERCEPT > CAPTURE_CITY > EXPAND > GATHER > PASS`，暂时跳过
`FREE_ACTION`；未来的 ML 战略层将替换固定选择器。

## R0 状态

- R0A：已完成
- R0B：已完成 100 场模拟器闭环、确定性验证与 JSONL 决策日志
- R0C：代码与现有数据基线已完成；历史七版本 140 场回归已建立，标准 v15/v16/v18/v19
  已进入同一现代核心规则时代，v11/v13/v14 仍隔离
- R1：已完成可见城市占领、可见威胁守家与独立截击候选；三者只读取当前观测

R0B 的 JAX 转换与 `GeneralsEnv` 集成位于 `wrmbot.simulator`，不会被核心
`wrmbot` 包隐式导入。决策日志只保存可见观测摘要，不保存完整地图。

R0C 当前支持 version 11、13、14、15、16、18、19 的标准双人、无队伍、无 AFK replay，
并可从已完成的来源队列中按 SHA-256 固定抽取每版本 20 场的语义集（共 140 场、118,358 帧）。
文件中的 `serialized_order` 只作为证据保留；状态恢复、标签和语义回归使用基于当时状态解析出的
`resolved_order`。v11/v13/v14 固定为历史规则时代；标准 v15/v16/v18/v19 已授权为
`modern-standard-1v1-v3`，其中 v15/v16/v18 的地图时代未知，只用于训练和分层报告，v19 作为当前地图验证集。
特殊 general trade、modifier、stronghold、tunnel、teams、AFK 或未知字段继续稳定隔离。

代码中的 `VERSION_AUDIT` 是版本门控的唯一注册表：v15/v16/v18/v19 为 `current_teacher_format`，v14 为历史序列化动作时序，v11/v13 为历史规则时代但不具备教师资格。详见 [`../docs/replay-version-audit.md`](../docs/replay-version-audit.md)。

线上 `CandidatePipeline` 最多输出 47 个候选（五类各 9 个，加 `PASS/FREE_ACTION`）；各生成器保留每类 16 个的离线探索上限。这样在线候选数严格低于 48，同时不丢失离线分析的候选广度。

可用 `tools/run_versioned_replay_semantics.py` 对每个支持版本固定抽取并逐回合对拍，例如：

```powershell
python tools/run_versioned_replay_semantics.py ../数据集/decoded ../数据集/meta --node node --oracle tools/replay_oracle.js --game-js ../replay工具/Game.js --output runs/versioned-semantics.json
```

该命令对每一版本配额不足、oracle 错误或状态分歧均 fail-closed；输出只包含聚合诊断，
并仅按 `数据集/meta/queue_*.json` 权威清单逐 ID 枚举。所有版本都保留 replay
文件中的序列化动作顺序；JAX 只负责状态恢复，不能替换记录顺序。选择器会对不支持或缺失的 replay 输出稳定隔离原因，
并在配额不足时失败关闭。

官方玩法证据记录在 [`../docs/replay-version-audit.md`](../docs/replay-version-audit.md)。
`tools/validate_version_audit.py` 会校验公告来源、摘录 SHA-256 与五项规则字段，但不会
自动提升任何旧版本为教师格式；教师资格仍唯一由 `VERSION_AUDIT` 显式控制。

## 当前验收基线

- 当前工作区最新完整验证为 **223 项测试通过**（含数据锁、分层采样、可注入策略、BC-v0
  训练恢复、策略适配器和无效帧排除诊断）；提交前仍会在干净提交上复核同一数字。
- 标准模拟器 100 场回归：可见非法动作、掩码差异与确定性分歧均为 0。
- 跨版本七版本语义集：新口径已完整验证 140 场、118,358 决策帧，
  JAX/`Game.js` 状态分歧为 0；selection SHA-256 为
  `76f3fabe852ef986a6bf61832f45067f60ca42d90f95630465d17f4d3b009624`。
- 性能报告将观测适配、五个生成器、候选组装和选择/执行分开记录，并在每局前
  32 个决策帧预热。核心生成验收为 P95 `<15ms`、P99 `<30ms`、超过 100ms 帧率
  `<0.1%`；稳定慢帧会在关闭 GC 的相同观测上重复五次，任一重复 `>=100ms` 即失败，原始最大值仍单独报告。
  当前 140 局、116,726 帧基线的核心 P95/P99 达标，JAX/`Game.js` 分歧为 0；真实
  慢帧率略高于门槛，稳定慢帧为 0，因此性能尚未完全绿色。
- `wrmbot.ml` 是可选离线 BC 接口：使用固定 24×24 张量、可变候选掩码、
  `FREE_ACTION` 原始动作头和 Value 头；当前已具备可恢复 BC-v0 诊断训练入口、确定性 holdout 评测器和 `BCPolicy` 适配器。holdout 评测会显式报告超出 24×24 或动作掩码不一致的帧；正式多 epoch 训练需先完成训练切片预检。
  完整 v19 标签中稳定选择 32 帧的 10,000 步 smoke：loss 降幅 99.9994%、候选
  Top-1 100%、FREE_ACTION 原始动作精确率 100%、保存/加载最大差异 0；同 seed
  重跑的样本键、指标和 checkpoint SHA-256 完全一致。

## 动作协议

`PrimitiveAction` 与现有模拟器使用相同的五整数协议：

```text
[pass, row, col, direction, split]
```

- `pass`、`split` 为 `0` 或 `1`
- 方向为 `0=UP, 1=DOWN, 2=LEFT, 3=RIGHT`
- pass 使用唯一规范形式 `[1, 0, 0, 0, 0]`

外部适配器应把模拟器产生的任意 pass 表示规范化后再传入本包。

## 本地测试

需要 Python 3.11 或更高版本。以下命令从公开仓库根目录运行：

```powershell
cd C:\path\to\wrmbot-public
python -m pip install -e ".\wrmbot[test]"
python -m pytest .\wrmbot\tests\test_contracts.py .\wrmbot\tests\test_hard_guard.py .\wrmbot\tests\test_human_semantic_fixtures.py
```

ML 测试可以额外安装 `python -m pip install -e ".\wrmbot[test,ml]"`。模拟器、replay
语义回归和完整标签测试还需要外部 `generals-bots`、Node oracle 以及私有研究数据；这些
内容不随公开仓库提供，也不能把它们缺失时的测试结果宣称为完整全绿。

## 教师标签导出

`wrmbot.labels` 是离线工具，不会由核心包导入。它只枚举权威队列清单、全局按
`replay.id` 去重，并将同一局的全部 `source_tags` 保存在 manifest 中。教师身份
按来源规则解析：AverageJoe 只标 AJ，反 AJ 只标白名单赢家，S40 只标 im srry..；
锦标赛中已确认选手标 `champion_human`，身份未知或有歧义时双方分别标
`championship_anonymous`。身份和 replay 能力无法解析者继续稳定隔离，不猜测放行。

导出写入 `wrmbot/runs/`（已忽略），产生确定性的 `jsonl.gz` 分片和
  `manifest.json`。标签中的旧 `split` 字段保持兼容；正式 BC 将使用独立版本化数据锁，
按未见 replay、未见人类玩家和 v19 格式/时期建立互斥切片。相同输入的 gzip 与 manifest
字节级一致。每帧保存当时观测、候选、教师动作、
全部命中候选 ID、`FREE_ACTION` 回退标签和终局胜负值。

标签同时保存当时玩家视角的 `observable_actions`。BC 张量化只使用这一动作掩码，
不从 replay 的完整状态反推线上合法动作。玩家列表只由队列构建器的显式 `--refresh`
刷新（可用 `--list-timeout`、`--list-retries` 控制有界网络等待）；下载器只消费已有队列，
队列和解码结果采用原子写入并记录稳定失败原因。刷新过程写入被忽略的
`数据集/meta/refresh_status.json`，支持 `running`、`completed`、`interrupted` 状态，赛事
日期窗口先写 discovery pool；符合标准 1v1 和规则时代能力的近期锦标赛 replay 可以进入教师队列，
官方精确 ID 只作为 provenance 证据等级。未知或歧义身份使用双方匿名视角，而不是猜测选手身份。

标签 schema v3 的离线导出使用每类最多 16 条候选，而线上仍严格限制为 47 条；每条记录带有规则时代、地图时代、审计 SHA 和导出器指纹。
每个 replay 写入稳定 SHA-256 gzip 分片和 sidecar，输入/内容哈希通过后可恢复；最终
manifest 只在全部选中 replay 完成后生成。扩展教师集由标准 v15/v16/v18/v19 replay 构成；
当前全量结果为 1,743 个成功视角、716,666 帧。v15/v16/v18 进入训练候选，全部 v19
永久作为格式/时期留出；因为地图时代仍未知，不宣称 current-map 泛化。
分源覆盖报告分别统计 AJ、反 AJ 与锦标赛教师：动作类型、候选/命中数、`FREE_ACTION`，
以及高置信直接攻城和近端可见防线/截击的 Top-16 覆盖与 Wilson 95% 区间。资格只由
教师动作和当时可见观测决定；候选命中只计入分子，防止把“候选已经命中”循环定义为
“高置信片段”。

`wrmbot.rules.semantics` 提供无第三方依赖的局部对照原语：可见城市的严格可占领性和
安全首步、可见敌军到将军的路径距离、以及即时防守缺口。其夹具只借鉴 human.exe 的
测试意图，不导入 human 的运行时、依赖、评分常量或战略优先级。

## 迷雾边界

`RuleInput.observable_actions` 只表示“依据玩家当前可见信息可以尝试”的动作。
迷雾结构可能是可攻击的城市，也可能是不可通过的山；线上策略不能读取完整地图
来消除这种不确定性。模拟器可在测试报告中统计隐藏山导致的 no-op，但不得把
完整状态产生的绝对合法掩码提供给模型。
