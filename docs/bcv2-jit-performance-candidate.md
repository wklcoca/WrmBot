# BC-v2 JIT 性能候选

这是一个合成数据性能实验，不是正式训练实现，也不改变 BC-v2 的默认
`bcv2_train_step` 或任何 BC-v1 资产。`wrmbot.ml.bcv2_jit_candidate` 在进入
JAX 编译函数前复用 `BCV2SequenceBatch` 的完整构造器校验，然后把同一组字段
交给 `eqx.filter_jit` 的单次更新核心。它保留梯度、更新、optimizer state、参数和 loss 的
有限性门禁；遇到失败时在 Python 边界抛出与参考路径相同的稳定错误。

同一模块还提供 opt-in 的固定大小 block candidate。它在一个
`jax.lax.scan` 中顺序执行 8/16（或调用者指定的）个 update，但每个 update
仍消费自己的 batch、按原顺序更新 optimizer state；block 结束就是恢复边界。
所有 batch 只在 Python 边界补到同一个固定时间桶，短尾 block 不被静默填充，
应由 reference/单 update 路径处理。这样可以减少 Python/JAX 往返，同时不把
它接入默认 trainer。

## 运行

在公开仓库根目录执行（输出必须位于 `.codex-tmp`）：

```powershell
$env:PYTHONPATH = (Resolve-Path 'wrmbot/src').Path
python wrmbot/tools/benchmark_bcv2_jit.py `
  --output .codex-tmp/bcv2-jit-benchmark.json `
  --updates 8 `
  --hidden 8 `
  --time-steps 4 `
  --chunk-size 2
```

要测量多 update block（例如 4 个 update 一个恢复边界），要求
`--updates` 能被 `--block-size` 整除：

```powershell
python wrmbot/tools/benchmark_bcv2_jit.py `
  --output .codex-tmp/bcv2-jit-block-benchmark.json `
  --updates 8 --block-size 4 --hidden 8 --time-steps 4 --chunk-size 2
```

要检查不同序列长度的固定桶命中和首次编译成本，可加
`--bucketed`；该模式使用合成长度 3、33、65、4，故会跨越 32/64/128
桶边界：

```powershell
python wrmbot/tools/benchmark_bcv2_jit.py `
  --output .codex-tmp/bcv2-jit-bucketed.json `
  --updates 8 --bucketed
```

要在 GPU 上评估 JAX buffer donation，可在上述命令追加 `--donate-buffers`。
该选项只对候选路径生效，使用 `all-except-first`（保留第一个 model 参数，
复用 optimizer state buffer，并为 batch leaves 创建可安全捐赠的临时副本），报告会在
`config.donate_buffers` 中记录；默认关闭，避免改变调用者继续读取旧 batch/state 的语义。

ROCm/JAX 环境可在同一命令前设置
`JAX_PLATFORMS=rocm` 和
`JAX_DEFAULT_MATMUL_PRECISION=highest`。报告分别记录首次编译加一次更新的
时间、热态每更新时间、参考 Python 路径、batch/特征维度、数据准备时间、
设备/可用内存统计、finite 状态、代码指纹和固定形状的预期 executable 数量。
“预期只编译一次”是 callable/shape 复用的观测记录，不替代后端 profiler。

## ROCm gfx942 结果

在独立云端临时目录中用 JAX `0.11.1` 系列（含 ROCm plugin/PJRT）实测
AMD `gfx942`。8 次、hidden=8、4 time steps、chunk=2 的合成 baseline 中，
Python reference 为约 `3.0–3.4 s/update`，单 update JIT 热态为
`0.014–0.015 s/update`，观测加速约 `213–228x`；block size=4 的 warm
成本约 `0.049–0.053 s/update`。长度 3/33/65/4 的 bucketed 路径只编译
32/64/128 三个桶，warm 成本约 `0.072–0.076 s/update`。所有报告均记录
`real_assets_opened=0`、finite gates 通过，模型差异低于现有 `2e-3`
审阅容差。较早的 JAX `0.11.0` 隔离环境只用于兼容性探查，不纳入主结论。

`rocprofv3` 的 kernel/memory-copy trace 已成功采集；profile summary 看到
真实 `KERNEL_DISPATCH` 记录。由于该 workload 很小，不能据此推导生产规模
occupancy 或最终吞吐。可选 donation 只作为内存/调度实验，不接入默认 trainer。

## 解释结果

首次调用包含 tracing、XLA 编译和一次更新，不能与热态吞吐混比。不同后端的
浮点归约顺序可能让参数数组出现小幅差异；报告中的等价性字段应结合记录的
容差审阅，不能要求字节一致。只有在多形状、长序列、断点恢复和端到端内存
监控都通过后，才考虑把候选接入另一个实验分支；本候选不会自动接入正式
trainer。

当前合成回归还覆盖了 JIT 路径的 update-boundary 恢复：8 次固定形状更新在第
4 次写入并重新加载模型、优化器和完整 accumulator 后继续运行，结果在 CPU
精度范围内与不中断路径一致；单步和 block candidate 都会拒绝非有限 optimizer
state，新增 block candidate 也在每 4 次 update 的
边界上与 reference 顺序对照，当前允许的浮点容差为 `2e-3`（scan 的归约
顺序可能改变 float32 舍入）。ROCm 上已按 gfx942/JAX 0.11.1 实测重新确认；生产形状
仍需单独复核容差。

## 安全边界

- 只构造固定的合成 `BCV2SequenceBatch`；不读取 replay、labels、checkpoint
  或 holdout。
- 不写 generation，不修改 dataset lock、候选 contract 或训练配置。
- 输出路径不在 `.codex-tmp` 时立即失败。
- 参考实现仍保留，性能数字不能当作模型强度或正式训练资格。
- block candidate 只保证块内顺序和块末恢复；gfx942 synthetic benchmark/profile 已完成，
  但在真实训练接入前仍须补充生产形状的显存/编译重复统计和中断恢复实测。

机器可读报告结构见
`wrmbot/schemas/bcv2-jit-candidate-benchmark-v1.json`。
