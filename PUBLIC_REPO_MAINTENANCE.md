# WrmBot 双仓库开源与维护手册

本文给人和 AI 使用，规定研究仓库与公开仓库的边界、同步方式、提交规则和发布检查。

## 1. 仓库职责

| 仓库 | 本地位置 | 保存内容 | 可见性 |
|---|---|---|---|
| 研究仓库 | `generals/` | replay、数据集、checkpoint、实验输出、第三方快照和研究记录 | 私有 |
| 公开仓库 | `generals/wrmbot-public/` | WrmBot 第一方代码、测试、工具、公开文档和最小示例 | 计划公开 |

公开仓库是第一方代码的唯一事实来源。研究仓库只保存不能或不应公开的实验资产，不要
在两个目录中长期并行修改同一份代码。

## 2. 公开范围

公开仓库保留：

- `wrmbot/` 第一方包、测试、工具和配置；
- 数据下载/解码脚本，但不包含 `raw/`、`decoded/`、账号列表或 replay；
- 架构、规则审计、评测协议、路线图和维护文档；
- 许可证、贡献指南、第三方来源说明和最小测试夹具。

默认不公开：

- 原始/解码 replay、标签分片、完整数据清单和 checkpoint；
- W&B、`runs/`、本地缓存、大型日志和私有路径；
- 许可证不明确的第三方源码快照；
- API 凭据、私人账号信息和未公开房间链接。

## 3. 为什么要新建公开仓库

当前研究仓库的历史已经包含大量数据和第三方快照。即使在现有仓库新建分支并删除文件，
旧提交仍可能可见。新仓库以干净的初始提交开始，既保留研究历史，也避免把研究资产
误发布。

## 4. 初始迁移和本地提交

`wrmbot-public/` 是独立 Git 仓库。初始迁移可以包含当前工作树中已经完成的 BCPolicy
和配对评测改动，但迁移前必须审阅私有仓库的 `git diff`。

初始公开提交检查：

1. `git -C wrmbot-public status` 干净；
2. `git -C wrmbot-public ls-files` 不出现 `raw`、`decoded`、`checkpoint`、`runs`、`.env`；
3. 不出现未审计的第三方源码；
4. README 标明 Research Preview；
5. 记录来源研究仓库 commit SHA，但不复制私有路径、账号或数据。

初始提交命令：

```powershell
git -C .\wrmbot-public init -b main
git -C .\wrmbot-public add .
git -C .\wrmbot-public commit -m "chore: initialize public research preview"
```

目前已完成本地初始提交：`6c5e48a`；本次工作开始时公开远端基线为 `437797a`，并已配置
`https://github.com/wklcoca/WrmBot.git` 的 `origin`。本地后续提交必须先通过测试，再由用户
明确决定是否推送；没有明确要求时不自动推送。

## 5. 日常代码提交流程

第一方代码以后在公开仓库修改：

```powershell
cd C:\path\to\generals\wrmbot-public
git pull --ff-only origin main
git switch -c feat/short-description
# 修改代码和测试
python -m pytest .\wrmbot\tests\test_contracts.py .\wrmbot\tests\test_hard_guard.py
git diff --check
git status --short
```

只提交明确属于本次变更的文件：

```powershell
git add wrmbot docs README.md ROADMAP.md
git commit -m "feat: describe the behavior change"
git push -u origin feat/short-description
```

推荐提交前缀：

| 前缀 | 用途 |
|---|---|
| `feat:` | 新功能或策略接口 |
| `fix:` | 错误或边界修复 |
| `test:` | 测试变更 |
| `docs:` | 文档和路线图 |
| `refactor:` | 不改变预期行为的重构 |
| `chore:` | 依赖和仓库维护 |

提交前确认没有 replay、checkpoint、`.env`、token、运行日志或本机绝对路径。实验结果不
塞进公开代码仓库，而是放在研究仓库并引用公开代码 SHA。

## 6. 研究实验如何和公开代码对应

每次实验开始前记录公开基线：

```powershell
$publicSha = git -C .\wrmbot-public rev-parse HEAD
git -C .\wrmbot-public status --short
```

研究仓库的报告同时记录：

- `publicSha`；
- 数据 manifest/data lock SHA；
- seed、checkpoint provenance 和运行命令；
- 评测切片、样本数和已知限制。

如果实验发现代码问题，先回到公开仓库加回归测试并提交，再用新的 public SHA 重跑实验。
不要先在私有 `generals/wrmbot/` 改一份，再手动复制并猜测差异。当前私有 `wrmbot/` 是
迁移前工作副本；初始公开提交后，后续新代码以 `wrmbot-public/` 为主。

## 7. 发布规则

用户确认 GitHub 仓库名和可见性后才添加或使用远程；远程已存在时仍需明确要求才推送：

```powershell
git -C .\wrmbot-public remote -v
git -C .\wrmbot-public push -u origin main
```

稳定 Research Preview 标签需要：

- 当前提交的测试在正常可写环境通过；
- 真实标签 sanity/resume、20-seed 配对和报告完成；
- 无 raw/decoded replay、checkpoint、凭据或未审计第三方快照；
- README、路线图、许可证和第三方声明与提交一致；
- 明确区分接口烟测、离线泛化和实际强度。

没有明确要求时，不自动创建远程、不推送、不 force-push、不改写历史。

## 8. 给 AI 维护者的规则

每次接手先执行：

```powershell
git status --short
git log -5 --oneline
git diff --stat
```

然后：

- 先读 README、路线图和本手册；
- 保留用户未提交改动；
- 不使用 `git reset --hard`、`git clean -fd` 或无确认删除；
- 不把私有数据复制进公开目录；
- 不把旧测试数字写成当前提交结论；
- 不连接真人服、不上传账号信息、不泄漏隐藏地图或未来信息；
- 改写历史、删除大量文件、设置远程或推送前先说明影响。

## 9. 后续顺序

1. 用户审阅 `wrmbot-public/` 的初始文件清单；
2. 确认 GitHub 仓库名和可见性；
3. 再添加 `origin` 并推送；
4. 研究仓库只保存实验资产和 provenance；
5. 逐步停止直接修改迁移前的私有 `generals/wrmbot/`。

## 10. 当前本地基线

- 公开仓库初始提交：`6c5e48a`；本次工作开始时远端基线：`437797a`，本地提交与远端差异
  以 `git log`/`git status` 为准，不能把未推送提交写成公开发布结论。
- 本轮审计绑定迁移在公开工作树通过 225 项第一方测试；提交前仍须复核 `git diff --check`
  和公开文件清单。
- 私有研究仓库的 replay、标签、checkpoint、运行报告和未提交差异不自动同步到公开仓库；
  研究报告只记录对应的 public SHA、数据锁和运行限制。
- 公开发布前，必须逐项审阅 `git status --short` 列出的差异，并决定哪些进入公开提交。
