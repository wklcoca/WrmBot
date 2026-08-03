# WrmBot 双仓库开源与维护手册

本文给人和 AI 使用。它规定当前研究仓库与公开代码仓库的边界、同步方式、提交规则和
发布检查，不替代具体代码文档。

## 1. 结论先行

项目采用两个仓库：

| 仓库 | 当前本地位置 | 主要内容 | 是否公开 |
|---|---|---|---|
| 研究仓库 | \`generals/\` | replay、数据集、checkpoint、实验输出、第三方快照和研究记录 | 否 |
| 公开仓库 | \`generals/wrmbot-public/\` | WrmBot 第一方代码、测试、工具、公开文档和最小示例 | 是 |

公开仓库是第一方代码的长期事实来源。研究仓库只负责保存不能或不应公开的实验资产，
不要在两个目录里长期并行修改同一份代码。

## 2. 为什么不直接公开当前仓库

当前研究仓库的工作树和历史中已经有大量 replay、解码文件、运行输出以及许可证边界
不同的第三方源码。删除当前分支上的文件并不能自动删除 Git 历史，因此不能只创建一个
公开分支就假设这些内容已经不可见。

公开仓库只保留：

- \`wrmbot/\` 第一方包、测试、工具和配置；
- 数据下载/解码脚本，但不包含 \`raw/\`、\`decoded/\`、账号列表或 replay 文件；
- 架构、规则审计、评测协议、路线图和维护文档；
- 根目录许可证、贡献指南和第三方来源说明；
- 确认可以再分发的最小测试夹具。

默认不进入公开仓库：

- 原始/解码 replay、标签分片和完整数据清单；
- checkpoint、W&B、\`runs/\`、本地缓存和大型日志；
- \`AverageJoe源码/\`、\`zzdbot源码/\` 等许可证不明确的快照；
- API 凭据、私人账号信息、未公开房间链接和机器路径。

## 3. 初始迁移规则

\`wrmbot-public/\` 是独立 Git 仓库，不是当前研究仓库的子目录副本。初始迁移可以复制当前
工作树中已经完成的第一方代码，包括尚未提交但确实属于当前任务的 BCPolicy/配对评测改动；
迁移前要逐项检查 \`git diff\`，不能覆盖用户改动。

初始公开提交必须满足：

1. \`git -C wrmbot-public status\` 干净；
2. \`git -C wrmbot-public ls-files\` 不出现 \`raw\`、\`decoded\`、\`checkpoint\`、\`runs\`、\`.env\`；
3. 不出现未审计的第三方源码目录；
4. README 明确写 Research Preview，不能宣称正式泛化或竞技强度；
5. 记录当前来源研究仓库的 commit SHA，但不要把私有路径、账号或数据文件复制进去。

初始提交建议使用：

\`\`\`powershell
git -C .\wrmbot-public init -b main
git -C .\wrmbot-public add .
git -C .\wrmbot-public commit -m "chore: initialize public research preview"
\`\`\`

远程 GitHub 地址确定后再执行：

\`\`\`powershell
git -C .\wrmbot-public remote add origin <公开仓库地址>
git -C .\wrmbot-public push -u origin main
\`\`\`

没有明确要求时，不要自动创建 GitHub 远程仓库、不要推送，也不要 force-push。

## 4. 日常代码提交流程

### 4.1 修改代码

第一方代码变更在公开仓库目录进行：

\`\`\`powershell
cd C:\path\to\generals\wrmbot-public
git pull --ff-only origin main
git switch -c feat/short-description
# 修改代码和测试
python -m pytest tests\test_contracts.py tests\test_hard_guard.py
git diff --check
git status --short
\`\`\`

测试范围应与变更匹配；涉及 ML、模拟器、数据协议或 replay 语义时，按照 README 和路线图
补跑对应的集成测试。不要因为完整数据不在公开仓库，就把数据相关测试结果伪装成全绿。

### 4.2 提交代码

只添加明确属于本次变更的文件，不使用无审查的 \`git add .\`：

\`\`\`powershell
git add src tests tools pyproject.toml README.md
git commit -m "feat: describe the behavior change"
git push -u origin feat/short-description
\`\`\`

提交前检查：

- 没有 replay、checkpoint、\`.env\`、token、运行日志或本机绝对路径；
- 测试和文档与代码一起更新；
- commit message 能说明目的，而不是只写“update”；
- PR 描述包含测试命令、数据切片/seed（若适用）和已知限制。

推荐提交前缀：

| 前缀 | 用途 |
|---|---|
| \`feat:\` | 新功能或新策略接口 |
| \`fix:\` | 行为错误或边界修复 |
| \`test:\` | 只增加/调整测试 |
| \`docs:\` | 文档、路线图和公开说明 |
| \`refactor:\` | 不改变预期行为的重构 |
| \`chore:\` | 依赖、工具链和仓库维护 |

实验结果不要以 \`exp:\` 形式塞进公开代码仓库；实验记录留在研究仓库，并引用公开代码
commit SHA。

## 5. 研究实验与两个仓库的同步

研究实验开始前，在公开仓库记录基线：

\`\`\`powershell
$publicSha = git -C .\wrmbot-public rev-parse HEAD
git -C .\wrmbot-public status --short
\`\`\`

然后在研究仓库运行训练、标签导出和评测，把 \`$publicSha\`、数据 manifest SHA、seed、
checkpoint provenance 和命令写进研究记录。数据和 checkpoint 只进入研究仓库的忽略目录。

如果实验发现代码问题：

1. 回到 \`wrmbot-public/\` 修改代码并添加回归测试；
2. 提交并取得新的 public commit；
3. 研究仓库重新基于这个 SHA 运行实验；
4. 在研究记录中同时保存旧 SHA、新 SHA 和结果差异。

不要先在私有 \`generals/wrmbot/\` 里改一份，再手动复制到公开仓库并猜测差异。当前私有
目录里的 \`wrmbot/\` 是迁移前工作副本；初始公开提交完成后，后续新代码应以
\`wrmbot-public/\` 为主。

短期内如果研究脚本仍必须从 \`generals/wrmbot/\` 运行，允许把公开仓库的已提交版本同步
过去，但同步必须是有记录的整批操作；长期应将研究仓库改为引用公开代码的固定 commit，
而不是维护第二份代码。

## 6. 版本和发布

公开仓库使用轻量、可读的研究预览标签，例如：

\`\`\`powershell
git -C .\wrmbot-public tag -a v0.1.0-research-preview -m "first public research preview"
git -C .\wrmbot-public push origin v0.1.0-research-preview
\`\`\`

只有在以下条件满足后才打稳定预览标签：

- 当前提交的完整测试已在正常可写环境通过；
- 真实标签 sanity/resume、20-seed 配对和对应评测报告已完成；
- 公开仓库不含 raw/decoded replay、checkpoint、凭据或未审计第三方快照；
- README、路线图、许可证和第三方声明与该提交一致；
- 结果明确区分“接口烟测”“离线泛化”和“实际强度”。

## 7. 给 AI 维护者的硬规则

每次接手先执行：

\`\`\`powershell
git status --short
git log -5 --oneline
git diff --stat
\`\`\`

然后遵守：

- 先读相关 README、路线图和本手册，再改代码；
- 保留用户已有的未提交改动，不使用 \`git reset --hard\`、\`git clean -fd\` 或无确认的删除；
- 不把私有数据复制进公开目录；
- 不把旧测试数字写成当前提交的验证结果；
- 不连接真人服，不上传账号信息，不把隐藏地图或未来信息交给在线策略；
- 需要改写历史、删除大量文件、设置远程或推送时，先向用户说明目标和影响。

## 8. 当前下一步

1. 审阅 \`wrmbot-public/\` 初始文件清单；
2. 在公开仓库完成一次本地核心测试；
3. 用户确认 GitHub 仓库名和可见性后，再添加 \`origin\` 并推送；
4. 研究仓库后续只记录实验资产和 commit provenance。

