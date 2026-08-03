# WrmBot 来源与致谢

本公开仓库的代码提交范围是 WrmBot 第一方代码、测试、工具和文档。当前公开提交不内置
任何第三方源码快照、完整 replay、训练 checkpoint 或官方前端资源。

## 研究参考

以下项目影响了研究方向、接口设计或语义审计，但不等于它们的代码被重新授权：

- **generals-bots** — [strakam/generals-bots](https://github.com/strakam/generals-bots)，MIT。
  WrmBot 有面向其观测结构的独立适配器；公开仓库不复制其源码。若未来直接分发其代码，
  必须随附其原始许可证和版权声明。
- **human.exe / generals-bot** — [EklipZgit/generals-bot](https://github.com/EklipZgit/generals-bot)，
  MIT。WrmBot 参考其公开规则行为和测试意图，规则语义采用独立 clean-room 实现。
- **Replay Utils** — [vzhou842/generals.io-Replay-Utils](https://github.com/vzhou842/generals.io-Replay-Utils)，
  MIT。仅作为 replay 工具链的研究参考；公开仓库不内置其源码快照。
- **AverageJoe** — [strakam/AverageJoe](https://github.com/strakam/AverageJoe)。当前未发现明确
  许可证，只参考公开架构和训练思路，不复制其实现。
- **zzd_bot** — [zzd233/Generals.io-zzd_bot-3](https://github.com/zzd233/Generals.io-zzd_bot-3)。
  当前未发现明确许可证，只参考公开行为和算法思想，不复制其实现、常量或代码片段。

## 后续变更

如果未来直接复制、修改或打包任何上游代码，必须在同一提交中：

1. 记录精确的上游仓库和 commit/tag；
2. 保留原版权和许可证文件；
3. 在 `THIRD_PARTY.md` 中标明进入了哪些文件；
4. 确认与 WrmBot 第一方许可证兼容。

如来源、许可证或数据再分发边界不清楚，默认不提交到公开仓库。

