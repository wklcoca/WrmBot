# BC-v2 JIT 性能候选

这是一个合成数据性能实验，不是正式训练实现，也不改变 BC-v2 的默认
`bcv2_train_step` 或任何 BC-v1 资产。`wrmbot.ml.bcv2_jit_candidate` 在进入
JAX 编译函数前复用 `BCV2SequenceBatch` 的完整构造器校验，然后把同一组字段
交给 `eqx.filter_jit` 的单次更新核心。它保留梯度、更新、参数和 loss 的
有限性门禁；遇到失败时在 Python 边界抛出与参考路径相同的稳定错误。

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

要检查不同序列长度的固定桶命中和首次编译成本，可加
`--bucketed`；该模式使用合成长度 3、33、65、4，故会跨越 32/64/128
桶边界：

```powershell
python wrmbot/tools/benchmark_bcv2_jit.py `
  --output .codex-tmp/bcv2-jit-bucketed.json `
  --updates 8 --bucketed
```

ROCm/JAX 环境可在同一命令前设置
`JAX_PLATFORMS=rocm` 和
`JAX_DEFAULT_MATMUL_PRECISION=highest`。报告分别记录首次编译加一次更新的
时间、热态每更新时间、参考 Python 路径、设备、版本和代码指纹。

## 解释结果

首次调用包含 tracing、XLA 编译和一次更新，不能与热态吞吐混比。不同后端的
浮点归约顺序可能让参数数组出现小幅差异；报告中的等价性字段应结合记录的
容差审阅，不能要求字节一致。只有在多形状、长序列、断点恢复和端到端内存
监控都通过后，才考虑把候选接入另一个实验分支；本候选不会自动接入正式
trainer。

## 安全边界

- 只构造固定的合成 `BCV2SequenceBatch`；不读取 replay、labels、checkpoint
  或 holdout。
- 不写 generation，不修改 dataset lock、候选 contract 或训练配置。
- 输出路径不在 `.codex-tmp` 时立即失败。
- 参考实现仍保留，性能数字不能当作模型强度或正式训练资格。

机器可读报告结构见
`wrmbot/schemas/bcv2-jit-candidate-benchmark-v1.json`。
