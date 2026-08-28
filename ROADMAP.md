# WrmBot 公开路线图

[English](ROADMAP.en.md) | 中文

这是公开代码仓库的简版路线图。详细实验记录和数据口径保留在私有研究仓库。

## 已完成

- 规则输入/动作契约和不可见信息边界。
- `PASS`、`FREE_ACTION`、`EXPAND`、`GATHER`、`CAPTURE_CITY`、
  `DEFEND_GENERAL`、`INTERCEPT` 候选。
- 固定选择器、滚动执行器和本地模拟器闭环。
- 七个 replay 版本的语义审计与确定性验证。
- BC-v0 张量接口、可恢复训练入口、确定性离线评测和 `BCPolicy` 适配器。
- 数据锁与 `--frame-audit` 绑定、物理帧排除和全帧无效视角的失败关闭/显式跳过契约。
- 公开仓库的许可证、第三方边界、贡献和双仓库维护文档。
- BC-v2 的 G0/G1/G2 契约、因果张量桥、循环模型、流式等价性和 synthetic
  update-boundary 恢复接口；这些接口目前不读取真实数据。

## 进行中

- 私有研究数据上的真实标签 sanity/resume、审计清单和未见 replay/player/v19 留出评测。
- 正式多 epoch 训练和 checkpoint 晋级。
- BCPolicy 与固定规则脑的正式配对胜率和置信区间。
- `GATHER` 转运覆盖、历史记忆/信念层和端到端性能验收。
- BC-v2 真实 G0/G1 generation 的数据锁、切分审计和候选覆盖验收。

## 尚未开始

- PPO/self-play 训练入口。
- 对手池、课程学习、Elo 晋级和 bot 服部署。
- 竞技级强度结论。
- BC-v2 真实数据训练与线上适配；在 generation 和泄漏审计通过前不会启动。

## 解释强度结论

32 帧过拟合或单次 smoke 只能说明接口工作，不能说明泛化或实战强度。所有公开结果
必须标明代码 commit、数据切片、seed、对局数、胜率区间和已知限制。
