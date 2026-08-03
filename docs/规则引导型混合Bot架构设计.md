# WrmBot：规则引导型混合 Bot 架构设计

> 状态：架构约束文档；实现进度与滚动优先级不在此维护，统一见
> [`../ROADMAP.md`](../ROADMAP.md)
> 日期：2026-07-30
> 适用范围：第一阶段 1v1、本地模拟器、replay 离线训练与 bot 服受控测试

## 1. 一句话方案

让规则层负责合法性、寻路、集结、扩张、攻城和防守等“如何执行”，让机器学习模型负责“当前应该做什么、哪个计划最值得做”，再用胜负驱动的 self-play 提高战略上限。

现有源码给出的依据：

- `zzdbot` 的主循环先重建局面和迷雾信息，再按防守、攻城、集结、扩张等固定顺序行动，细节完整，但战略优先级写死。
- `human.exe` 已有威胁分析、拦截、集结、城市、扩张、路径延续等大量成熟子模块，也有候选路径和限时搜索概念，但主决策仍是很长的顺序判断链。
- `AverageJoe` 已有带历史信息的 Transformer、策略头、价值头、合法动作掩码和 PPO self-play；`expander_magnet()` 还证明了“规则先验通过 KL 引导策略”这一接入方式可行。

本项目不复刻三者之一，而是拆出可替换的规则执行层，把固定优先级替换成可训练的战略选择器。

## 2. 目标与非目标

### 2.1 目标

1. 保留 `zzdbot`、`human.exe` 在微操和局部规划上的长处。
2. 用 ML 学习扩张、集结、攻城、防守、侦察、突袭之间的战略取舍。
3. 所有决策只使用玩家当时可观察的信息，禁止从完整 replay 或模拟器内部状态偷看迷雾。
4. 候选计划、模型选择、最终动作和拒绝原因均可记录、复现和评测。
5. 规则、模型和执行器可独立替换，支持固定规则脑、行为克隆脑和 PPO 脑公平对照。
6. 保留原始动作出口，使模型不被规则候选的能力上限锁死。

### 2.2 首阶段非目标

- 不完整移植 `human.exe` 或 `zzdbot`。
- 不直接用它们的最终动作作为战略真理；它们主要是执行层教师。
- 不在第一阶段支持 FFA、2v2 和所有自定义 modifier。
- 不把规则分数写进最终胜负奖励。
- 不做逐原子动作的大规模 MCTS。
- 不在环境未跑通前进行昂贵的大模型训练。
- 不允许任何依赖真实隐藏敌军位置的规则、标签或指标。

## 3. 总体架构

```text
服务器 / replay / generals-bots
              │
              ▼
      ObservationAdapter
              │
              ▼
 RuleInput（可见局面 + 历史 + 信念状态）
              │
       ┌──────┴────────┐
       ▼               ▼
 HardGuard         PlanGenerators
 合法动作掩码       扩张/集结/攻城/防守/侦察/突袭
       │               │
       └──────┬────────┘
              ▼
 RuleOutput（候选计划 + 特征 + 诊断）
              │
              ▼
 StrategyPolicy + Value
 候选排序 / 原始动作出口 / 胜率估计
              │
              ▼
     PlanSelector（可选短推演）
              │
              ▼
 Executor：只执行计划第一步
              │
              ▼
         PrimitiveAction
              │
        下一回合重新规划
```

关键原则是滚动规划：候选计划可以描述未来 5～25 回合，但每回合只执行第一步；观察更新后重新生成和选择计划，避免迷雾变化使整条旧路线失效。

## 4. 分层职责

| 层 | 职责 | 初期实现 |
|---|---|---|
| L0 适配层 | 把模拟器、replay、服务器状态转换为统一输入 | 先接 `generals-bots` 和 decoded replay |
| L1 信念层 | 保存已见地形、城市、将军、敌军最后位置及兵力区间 | 借鉴 zzd 的状态重建和 AverageJoe 的历史通道 |
| L2 硬规则层 | 生成环境合法动作掩码；拒绝结构损坏的计划 | 自己重写并和模拟器结果交叉验证 |
| L3 候选层 | 生成可执行的宏观计划及其收益、风险、时间特征 | 借鉴 human.exe/zzdbot 的局部算法 |
| L4 战略层 | 给候选打分、选择计划、估计当前及计划后的胜率 | 固定基线 → BC → PPO |
| L5 执行层 | 校验计划并输出第一条原子动作 | 每回合重规划，绝不盲走整条路径 |
| L6 评测层 | replay 影子运行、配对对战、消融实验和日志 | 同一执行层下比较不同战略脑 |

## 5. 概念接口

以下是语言无关的概念接口；首版用 Python `dataclass`/`Protocol` 实现。所有需要落盘或跨进程传输的顶层记录必须带 `schema_version`，内部值对象沿用其父记录版本；所有坐标统一为 `(row, col)`。

### 5.1 `RuleInput`

```python
@dataclass(frozen=True)
class RuleInput:
    schema_version: int
    game_id: str
    turn: int
    player_id: int
    rows: int
    cols: int
    modifiers: ModifierState

    # 当前可见信息
    terrain: Array          # UNKNOWN / LAND / MOUNTAIN / CITY / GENERAL
    visible_owner: Array    # UNKNOWN / NEUTRAL / SELF / OPPONENT
    visible_army: Array     # 不可见格为 UNKNOWN，不得填真实值
    visibility_mask: Array

    # 只由历史可见信息更新的信念状态
    belief: BeliefState
    player_stats: PlayerStats
    history_features: HistoryFeatures

    # 环境定义的原子动作空间
    observable_action_mask: Array
    previous_plan: Optional[PlanContinuation]
    compute_budget_ms: float
```

约束：

- 从完整 replay 构造输入时，必须按回合逐帧恢复玩家视角，不能直接读取未来信息。
- `belief` 需要区分“已知”“推断”“未知”，并给出置信度或上下界。
- 线上和离线必须调用同一个适配器和同一套规则生成器。
- `observable_action_mask` 只能依据玩家观测生成。迷雾结构可能是城市或山，不能读取完整模拟器状态提前区分；因此它表示“当前可尝试”，不保证隐藏山不会让动作 no-op。
- `RuleInput` 在一次决策内不可变，方便缓存、回放和并行。

### 5.2 `PrimitiveAction`

```python
@dataclass(frozen=True)
class PrimitiveAction:
    is_pass: bool
    source: Optional[Coord]
    direction: Optional[Direction]
    is_half: bool
```

它与 AverageJoe 当前 `[is_pass, row, col, direction, is_half]` 表示一一对应。规则层不得发明第二套底层动作协议；pass 统一规范为 `[1, 0, 0, 0, 0]`，避免同义 pass 在策略分布中被重复计数。

### 5.3 `CandidatePlan`

```python
class PlanType(Enum):
    EXPAND = "expand"
    GATHER = "gather"
    CAPTURE_CITY = "capture_city"
    DEFEND_GENERAL = "defend_general"
    INTERCEPT = "intercept"
    SCOUT = "scout"
    RUSH_GENERAL = "rush_general"
    CONTINUE = "continue"
    FREE_ACTION = "free_action"
    PASS = "pass"

@dataclass(frozen=True)
class CandidatePlan:
    candidate_id: str
    plan_type: PlanType
    generator: str
    target: Optional[Coord]
    route: tuple[Coord, ...]
    first_action: Optional[PrimitiveAction]
    horizon_turns: int
    valid_until_turn: int
    preconditions: tuple[Precondition, ...]

    # 固定名称、固定顺序，随后张量化
    expected_land_gain: float
    expected_army_delta: float
    expected_city_gain: float
    economy_value: float
    general_safety_margin: float
    tactical_risk: float
    worst_case_loss: float
    information_gain: float
    confidence: float
    commitment_cost: float
    rule_prior_logit: float

    provenance: PlanProvenance
```

设计要求：

- `candidate_id` 由输入回合、类型、目标、路线和第一动作稳定哈希生成，便于复现。
- `first_action` 必须通过 `observable_action_mask`；否则候选直接被拒绝并记录原因。
- 启发式分数只是模型特征和可退火先验，不是最终价值。
- 候选经 `(plan_type, target, first_action)` 去重，固定排序后截断/填充为 `K × F` 张量。
- `FREE_ACTION` 是哨兵候选。选中后由 AverageJoe 式原始动作头在完整合法动作空间中选动作，因此规则层漏掉好计划时仍有出口。
- `PASS` 永远存在，但仍由环境规则决定它是否可用。

### 5.4 `RuleOutput`

```python
@dataclass(frozen=True)
class RuleOutput:
    schema_version: int
    observable_action_mask: Array
    candidates: tuple[CandidatePlan, ...]
    rejected: tuple[RejectedCandidate, ...]
    diagnostics: RuleDiagnostics
```

`RuleDiagnostics` 至少包含各生成器耗时、候选数、去重数、截断数、拒绝原因、信念置信度摘要和是否超时。日志不得依赖对象内存地址或随机 UUID。

### 5.5 生成、选择与执行协议

```python
class PlanGenerator(Protocol):
    def generate(self, state: RuleInput) -> Sequence[CandidatePlan]: ...

class StrategyPolicy(Protocol):
    def score(
        self, state_tensor, candidate_tensor, candidate_mask
    ) -> tuple[Array, float, float]:
        # candidate_logits, state_value, free_action_gate
        ...

class PlanExecutor(Protocol):
    def first_action(
        self, state: RuleInput, plan: CandidatePlan
    ) -> ExecutionResult: ...
```

执行器必须再次校验前置条件和合法性。校验失败时回到本回合剩余候选，不得继续旧路线，也不得静默发出任意动作。

## 6. 硬规则与软规则边界

### 6.1 可硬屏蔽

- 依据当前观测即可确定为非法的动作。
- 起点越界、非己方格、方向越界、穿山等确定性错误。
- 候选第一动作与计划前置条件自相矛盾。
- 使用已过期状态或失效路线的候选。
- 能由当前可见事实给出证明的“一步确定失败”；证明和原因必须写入日志。

迷雾结构导致的失败不是规则层可提前排除的非法动作。测试环境可以使用完整状态统计这类 no-op，但完整状态及其掩码不得进入模型、候选生成器或线上决策日志的输入字段。

### 6.2 只能作为软特征或风险

- 敌军可能接近主城。
- 攻城是否划算、应该留多少兵。
- 何时停止扩张并集结。
- 是否抢经济、换家、追击、侦察或 all-in。
- 迷雾中的敌军位置与兵力。
- `human.exe`/`zzdbot` 的阈值、优先级和经验评分。

原则：无法给出确定性证明的危险不能硬屏蔽。训练实验中默认只使用环境合法动作掩码；部署安全策略若额外拦截，必须单独开关并做消融，避免把规则偏见伪装成模型能力。

## 7. 在线快速层与离线教师层

### 7.1 在线快速层

用途：每回合实际决策和大规模并行 self-play。

- 纯函数、确定性、可批量化。
- 首版生成 `EXPAND`、`GATHER`、`CAPTURE_CITY`、`DEFEND_GENERAL`，随后加入 `INTERCEPT`、`SCOUT`、`RUSH_GENERAL`。
- 使用限深 BFS、距离图、局部兵力汇总和固定上限候选数。
- 快速路径尽量改为 JAX 数组运算；Python 只保留调试版和参考实现。
- 目标候选数：中位数不超过 24，P95 不超过 48。
- 单局单回合 CPU 生成耗时首版 P95 不超过 15 ms，稳定版目标不超过 5 ms。

### 7.2 离线教师层

用途：replay 标注、反事实候选补充和模型蒸馏，不进入并行环境关键路径。

- 可运行 human.exe 式重型集结、拦截、路径搜索和多方案比较。
- 可对候选短推演 10～25 回合，输出预期、乐观、最坏结果。
- 可生成弱标签：计划类型、目标、路线、所需兵力、计划切换点。
- 必须使用对应玩家视角；模拟未来时只能采样信念状态，不能使用 replay 的真实隐藏状态当输入。
- 离线结果存入版本化缓存，并记录教师版本、参数和随机种子。

离线教师负责“给在线层提供更好的训练材料”，不能成为无法复现的线上依赖。

## 8. ML 战略层

### 8.1 网络输出

复用 AverageJoe 的地图 Transformer 和时间序列编码器，新增候选编码器：

```text
地图/历史编码 ─┬─> State Value
               ├─> Candidate Cross-Attention ─> K 个候选 logits
               └─> FREE_ACTION gate ─> 原始动作策略头
```

候选编码包括计划类型 embedding、目标位置 embedding、路线摘要和固定数值特征。模型只看到候选张量，不读取生成器内部对象。

### 8.2 规则先验

AverageJoe 当前的 `expander_magnet()` 是原子动作层启发式。首版保留兼容性，随后增加候选级先验：

```text
loss = policy_loss
     + value_coef * value_loss
     + beta(t) * KL(policy_plan || rule_prior)
```

`beta(t)` 在 BC/早期 PPO 较高，随后退火。胜负奖励始终是最终优化目标；规则评分不直接加进终局奖励。

### 8.3 可选短推演

只对策略 Top-N 候选做有限推演，再由 Value 网络评估。首版不阻塞主线；先证明“无搜索的候选排序器”已经优于固定规则脑，再加入搜索。

## 9. 训练阶段

### T0：接口与规则基线

- 跑通模拟器。
- 实现统一适配器、可观测动作交叉校验、候选生成、执行器和固定规则选择器。
- 建立合成局面单元测试和决策日志。

### T1：replay 影子运行

- 按玩家当时视角逐回合重放。
- 规则层只生成候选，不控制 replay。
- 统计高手真实第一动作是否被非 `FREE_ACTION` 候选覆盖。
- 通过连续动作和离线教师将 replay 切成扩张、集结、攻城、防守等战略片段。

候选实现进度、覆盖数字和当前优先级不在架构文档维护，统一见根目录的
[`ROADMAP.md`](../ROADMAP.md)。所有实现仍必须遵守本节的可见信息和 clean-room 边界。

### T2：分层行为克隆

- 顶级真人和 AverageJoe replay 教战略选择。
- `human.exe`、`zzdbot` 及离线规划器主要教局部执行和候选特征。
- 训练候选排序、原始动作头和 Value 头。
- 对不同教师来源加权，防止复制单一 bot 的战略缺陷。

### T3：闭环对战

- 固定执行层，只替换战略脑：
  1. 固定优先级规则脑；
  2. ML 候选排序脑；
  3. ML + `FREE_ACTION`；
  4. ML + 可选短推演。
- 每张地图交换出生位置，固定随机种子，报告置信区间。

### T4：PPO/self-play

- 用 BC checkpoint 热启动。
- 混合随机 bot、旧 checkpoint、固定规则脑和当前策略，避免只针对单一对手。
- 逐步降低规则 KL 权重。
- 以胜负和 Elo 选择 checkpoint，不以规则相似度选择。

### T5：课程与扩展

- 小图稳定后逐步扩大地图、回合长度和迷雾难度。
- 最后才扩展到 FFA、2v2 和特殊 modifier。

## 10. 指标与验收门槛

### 10.1 正确性

| 指标 | 首版门槛 |
|---|---:|
| 当前观测即可判定无效的动作被输出 | 0 |
| 可观测合法动作被硬规则误杀 | 0（部署附加安全开关另报） |
| 执行器输出与候选第一动作不一致 | 0 |
| replay 视角未来信息泄漏测试 | 0 |
| 相同输入、版本和种子决策不一致 | 0 |

隐藏山导致的 no-op 单独统计，不计入“可见信息可判定无效”，也不得通过完整状态掩码把它提前消除。

### 10.2 候选质量

为防止 `FREE_ACTION` 使覆盖率虚高，候选覆盖指标必须排除它。

- R1（扩张/集结/攻城/防守）在相应可判定片段上 Top-16 第一动作覆盖率不低于 80%。
- R2 加入侦察、拦截和突袭后，在验收教师集上 Top-16 覆盖率目标不低于 95%。
- 各 `PlanType` 单独报告覆盖率、精确率和候选数，不能只报总体平均。
- 候选生成 P95 耗时不超过 15 ms，超时回合比例低于 0.1%。

### 10.3 ML 战略收益

第一阶段核心验收：

- 在同一规则执行层下，ML 战略脑对固定规则脑原始胜率不低于 55%。
- 至少 500 组“同地图、交换出生位置”的配对测试。
- 95% 置信区间下界高于 50%。
- 非法动作率为 0，平均决策耗时不超过对照的 2 倍。
- 在未参与训练的地图尺寸和 replay 玩家集合上仍成立。

PPO 版本只有在对 BC、固定规则脑和历史 checkpoint 的综合 Elo 均有提升，且没有明显策略坍塌时才晋级。

### 10.4 必做消融

- 无规则的 AverageJoe 式原始策略。
- 只有硬合法性规则。
- 固定规则候选选择。
- ML 候选选择但无规则先验。
- ML 候选选择加规则先验。
- 有/无 `FREE_ACTION`。
- 有/无短推演。

## 11. 风险与控制

| 风险 | 控制措施 |
|---|---|
| 候选层漏掉真正好动作 | `FREE_ACTION` 出口；按类型监控覆盖率；从失败 replay 补生成器 |
| ML 只学会复述规则评分 | 规则分只作输入和退火先验；做去掉规则分的消融 |
| 模仿复制教师的大局观缺陷 | 战略标签以顶级真人/AverageJoe 为主；规则 bot 只教执行；最终用胜负 self-play |
| replay 偷看迷雾 | 逐帧玩家视角适配器；自动未来信息泄漏测试 |
| 离线教师过重 | 蒸馏进在线特征/模型；线上候选有严格时间和数量预算 |
| Python 规则无法进入 JAX 并行 | 先做参考实现与黄金测试，再逐个移植为数组化快速版本 |
| 候选标签噪声 | 保存来源和置信度；软标签；不确定样本降权 |
| 对固定对手过拟合 | 对手池、地图课程、交换出生点、隐藏测试集 |
| 规则变化导致训练不可复现 | 接口、生成器、数据和 checkpoint 全部版本化 |
| 计划频繁切换 | `commitment_cost`、继续计划候选和切换率指标；仍保持每回合可中止 |

## 12. 建议代码布局

```text
wrmbot/
  pyproject.toml
  src/wrmbot/
    rules/
      contracts.py
      hard_guard.py
      candidate_pipeline.py
      expand.py
      gather.py
      city.py
      defend.py
    adapters/
      generals_bots.py
      replay.py
    belief/
      state_tracker.py
    strategy/
      fixed_baseline.py
      candidate_policy.py
    executor/
      receding_horizon.py
    logging/
      decision_record.py
  tests/
    fixtures/
    test_contracts.py
    test_hard_guard.py
    test_candidate_generators.py
    test_no_fog_leakage.py
  tools/
    replay_shadow_eval.py
    paired_tournament.py
```

这是拟议布局；开始编码前先确认不会与 `AverageJoe源码` 的包名和训练入口冲突。

## 13. 首个迭代任务（R0）

目标不是立刻训练，而是建立“同一局面能够生成、选择、执行并评测候选”的最小闭环。

1. 跑通 `generals-bots` 的测试和一场示例对局，冻结底层动作协议。
2. 创建 `RuleInput`、`CandidatePlan`、`RuleOutput` 和 JSON 决策日志 schema。
3. 实现 `generals-bots` 适配器与可观测动作交叉校验；隐藏结构 no-op 只用于报告，不能反向泄露完整地图。
4. 实现 `PASS`、`FREE_ACTION`、`EXPAND`、`GATHER` 四类最小候选。
5. 实现固定基线选择器和只走第一步的执行器。
6. 建立至少 20 个合成局面测试：边界、山脉、半兵、空过、迷雾、主城受威胁、路线失效。
7. 对 100 场 replay 做影子运行，输出候选覆盖率、每类数量、拒绝原因和耗时报告。
8. 用固定规则脑在模拟器完成至少 100 场无崩溃对局，非法动作数必须为 0。

R0 完成定义：

- 接口与日志可序列化、可复现。
- 单元测试全部通过。
- 100 场 replay 影子报告可生成。
- 100 场模拟对局无“按可见信息即可判定无效”的动作、无失控旧路线；隐藏结构 no-op 单独报告。
- 结果提交 GitHub 后，才进入攻城和防守候选的 R1。

## 14. 当前决策记录

1. 规则层是执行工具，不是最终战略裁判。
2. 顶级 replay 教战略，`zzdbot`/`human.exe` 主要教细节执行。
3. 模型每回合重选计划，不一次性承诺整条路线。
4. 所有合法原始动作保留学习出口。
5. 先完成模拟器与规则闭环，再训练；先 BC，再 PPO；先小规模证明，再投入 GPU。

## 15. 第三方源码边界

- `human.exe` 快照附带 MIT License，可在保留许可声明的前提下参考和复用；首版仍优先抽象接口并重写最小子集，避免把其可变状态和历史补丁耦合进新工程。
- `zzdbot` 快照未发现明确许可证。只参考其公开行为、模块划分和算法思想，不复制实现、常量或代码片段；新规则层采用独立接口、独立测试和 clean-room 实现。
- `AverageJoe` 与 `generals-bots` 作为独立上游工程保留原目录和来源信息；新代码不混入其目录，集成通过适配器完成。
