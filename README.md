# WrmBot — Generals.io 自学习 Bot

[English](README.en.md) | 中文

WrmBot 是一个面向 Generals.io 的规则引导型混合 Bot。当前仓库是 **Research
Preview**：公开第一方代码、测试、规则审计和评测方法；正式多 epoch 泛化、PPO/self-play
和竞技强度仍未完成。

> 规则层保证合法动作和可解释的局部下限；BC-v0 用 replay 教师动作验证学习链；PPO/self-play
> 是后续提升战略上限的阶段。

## 项目背景与开发方式

WrmBot 是一个从零开始的个人公开研究项目。作者本人并非 Generals.io、机器学习或软件工程
领域的专业开发者，项目使用 AI agent 辅助代码实现、文档整理、测试和实验自动化。研究方向、
数据边界、实验设计、结果审查和最终合并由作者负责；AI 输出需要经过测试和人工复核。欢迎社区
依据公开代码、测试和实验记录提出问题、补充证据和改进实现。

## 当前状态

- R0A/R0B/R0C 和 R1 第一版规则候选已落地。
- 支持确定性候选生成、动作执行器、标准模拟器适配和跨版本 replay 语义审计。
- BC-v0 已具备数据接口、可恢复训练入口、离线评测器和 `BCPolicy` 在线适配器。
- BC-v2 已完成 synthetic-only 的 G0/G1/G2 契约、因果 materialization、循环/流式
  等价性和更新边界恢复接口；真实 BC-v2 generation 尚未开始。
- 真实多 epoch 泛化、未见 replay/player/v19 评测和正式配对胜率仍在进行。
- 当前目标是可复现的研究闭环，不是已经达到竞技水平的 bot。

## 快速开始

需要 Python 3.11 或更高版本：

```powershell
cd C:\path\to\wrmbot-public
python -m pip install -e ".\wrmbot[test]"
python -m pytest .\wrmbot\tests\test_contracts.py .\wrmbot\tests\test_hard_guard.py .\wrmbot\tests\test_human_semantic_fixtures.py
```

ML 和模拟器测试需要额外依赖：

```powershell
python -m pip install -e ".\wrmbot[test,ml]"
```

完整数据 replay、训练 checkpoint、上游模拟器和原始下载队列不随本仓库提供。需要这些
材料的实验属于私有研究仓库流程，不能把公开仓库的核心测试和私有数据评测混为一谈。

## 目录

| 路径 | 内容 |
|---|---|
| `wrmbot/` | 第一方 Python 包、测试、ML 接口和工具 |
| `数据集/` | 公开下载/解码脚本，不含原始或解码 replay |
| `docs/` | 规则版本审计、架构和上游来源说明 |
| `ROADMAP.md` | 面向公开读者的当前路线图 |
| `总体计划.md` / `总体计划.en.md` | 中英文总体计划入口 |
| `PUBLIC_REPO_MAINTENANCE.md` | 双仓库维护、提交和发布规则 |

## 从哪里开始读

1. [ROADMAP.md](ROADMAP.md)：项目现在做到哪一步、下一步做什么。
2. [总体计划.md](总体计划.md)：中英文总体计划入口。
3. [wrmbot/README.md](wrmbot/README.md)：第一方包的规则层、ML 接口和测试说明。
4. [规则引导型混合 Bot 架构设计](docs/规则引导型混合Bot架构设计.md)：设计边界。
5. [双仓库维护手册](PUBLIC_REPO_MAINTENANCE.md)：后续如何提交代码和维护私有研究仓库。
6. [贡献指南](CONTRIBUTING.md)：如何推荐公开玩家或提交代码。

## 许可和数据边界

第一方代码和文档采用 [MIT License](LICENSE)。第三方源码、replay、数据集、官方资源
和外部模型不由该许可证自动授权；请阅读 [THIRD_PARTY.md](THIRD_PARTY.md) 和
[NOTICE.md](NOTICE.md) 以及 [docs/上游仓库与许可证.md](docs/上游仓库与许可证.md)。

不要提交账号凭据、私人房间链接、完整 replay、checkpoint、本机路径或训练输出。公开
玩家推荐只需要公开 ID/链接、时间范围和简短打法说明。
