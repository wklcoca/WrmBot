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

R0C 当前支持 version 11、13、14、15、16、18、19 的标准双人、无队伍、无 AFK replay
语义工具。公开仓库只提供 decoder、oracle、审计器和最小夹具；完整 replay 清单、语义运行
结果和标签仍属于私有研究仓库。文件中的 `serialized_order` 只作为证据保留；状态恢复、标签
和语义回归使用基于当时状态解析出的 `resolved_order`。v11/v13/v14 固定为历史规则时代；
标准 v15/v16/v18/v19 的时代授权由私有审计注册表控制，不在公开仓库复制数据结论。
特殊 general trade、modifier、stronghold、tunnel、teams、AFK 或未知字段继续稳定隔离。

## BC-v0 开局与接敌控制变量评测

`tools/run_contact_relay_eval.py` 将开局与接敌后的控制策略拆开。`relay` 子命令固定同一
地图、seed 和出生位置，交换被测侧出生位，运行“专家/BC-v0 开局”与“专家/BC-v0 继续”
的四组组合；对手整局保持同一专家策略。默认独立运行两次，并为每局保存完整模拟器状态、
双方迷雾观测、动作、切换事件、censoring 标记和不含耗时字段的 trajectory SHA-256。

```powershell
python tools/run_contact_relay_eval.py relay <checkpoint> wrmbot/runs/contact-t25 `
  --manifest <checkpoint-manifest> --expert fixed-rule --switch-mode fixed_turn --switch-turn 25
python tools/run_contact_relay_eval.py smoke wrmbot/runs/contact-smoke
```

`first_contact` 在敌军首次进入被测侧视野的同一决策帧切换；`post_contact_window` 在该回合
后保留固定窗口。整局未见敌军时写入 `contact.censored=true`。`extract` 可从这些轨迹选择
领地/兵力接近且敌军刚进入视野的状态，`snapshot` 再让 BC-v0 与可执行教师从完全相同的
状态 SHA 分叉继续。公开 C 可执行路径支持 BC-v0、FixedRule、Hunter 和 Expander。BC-v1
continuation 的机械接口、turn-0 history 与 relay contract 已实现并通过合成验证；真实正式
checkpoint relay 仍需 epoch 0 产物通过 qualification，不能从合成测试推断强度。BC-v1 从 turn 0 连续
消费玩家可见观测，在 inactive 阶段只更新 belief/hidden，并在每次环境 step 后记录 Executor
实际执行动作；历史断裂或模型异常均失败关闭。有状态 snapshot 只接受通过 round-trip 校验的
`clone_state`/`restore_state` token，不用完整模拟器状态或可见历史重放伪造策略记忆。逐局契约见
[`schemas/contact-relay-game-v1.schema.json`](schemas/contact-relay-game-v1.schema.json)，
实验口径与验收建议见 [`docs/bcv0-contact-evaluation-protocol.md`](docs/bcv0-contact-evaluation-protocol.md)。

`bc-v1-relay` 是 epoch 0 checkpoint 产生后的只读诊断入口。它严格绑定 model config、candidate
contract、generation、trainer/code fingerprint 和 public commit SHA，支持 T25、首次接敌和
接敌后窗口三种切换口径，并将 requested PASS、executed move、model error 与 Executor fallback
分开报告。入口只写独立诊断目录，不读取 test/player/v19 holdout，也不改变 checkpoint 选择；在
冻结公开提交 SHA 且 epoch 0 完成前不得运行真实 checkpoint smoke。

## BC-v2 synthetic preparation

BC-v2 的 G0/G1/G2 契约、因果 materialization、循环/流式等价性、masked auxiliary heads
以及 update-boundary recovery 已在 synthetic fixtures 上实现。恢复接口会保存完整的训练
累加器、模型、优化器状态和 global step，并在断点处严格校验；它不读取 replay、标签、
checkpoint 或 holdout。真实 BC-v2 generation、训练和线上适配仍需单独的数据锁、切分/泄漏
审计与候选覆盖验收，不能由这些 smoke 结果推断实战强度。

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

- 公开仓库当前集成分支代码测试基线为 **476 项**；这是第一方单元/夹具测试数量，不代表私有
  replay 或训练数据评测。
- 数据锁、分层采样、可注入策略、BC-v0 训练恢复和审计帧排除契约均有公开测试；
  真实 replay 语义、标签完整性、性能和配对胜率只在私有研究仓库按锁定数据运行。
- `wrmbot.ml` 是可选离线 BC 接口：使用固定 24×24 张量、可变候选掩码、
  `FREE_ACTION` 原始动作头和 Value 头；`train_bc_v0.py --frame-audit` 会校验
  数据锁与标签 manifest 的 SHA，并只采样审计标记为有效的物理帧。全帧无效视角会显式
  记录并跳过；若某来源没有任何有效视角则失败关闭。
- 公开仓库不发布 checkpoint、训练输出、完整标签或私有运行报告；任何泛化/强度结论
  必须在研究仓库中记录代码 commit、数据锁、seed、切片和已知限制。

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
完整 replay 清单、教师视角和帧统计只保留在私有研究仓库；公开代码不携带这些数据。
训练/验证切片、地图时代和教师角色必须由私有数据锁明确给出，不能从公开仓库的代码版本
推断，也不宣称 current-map 泛化。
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
