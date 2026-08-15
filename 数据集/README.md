# 公开数据接口说明

公开仓库只保留下载、队列和解码脚本，不提交原始或解码 replay、账号列表、训练标签和
checkpoint。完整数据锁、manifest 和实际 replay 只存在私有研究仓库。

## 脚本

- `下载器.py`：从公开 Generals.io replay 接口构建下载队列并支持断点续传。
- `构建队列.py`：按玩家和赛事窗口筛选队列。真实玩家身份从被 Git 忽略的
  `meta/teacher_sources_private.json` 注入，公开源码不内置账号表。文件 schema 为：

  ```json
  {
    "schema_version": 1,
    "primary_teacher_accounts": ["synthetic-primary"],
    "mentor": {"player": "synthetic-mentor", "seasons": ["S40"]},
    "championship_archive": {"player": "synthetic-archive", "seasons": ["S30"]},
    "champions": {"synthetic-champion": ["S44"]}
  }
  ```
- `批量解码.py`：把本地 `.gior` 解码为 `.gioreplay`，输出目录应放在私有研究仓库或
  被明确忽略的工作区。

公开提交只允许增加：

- 不含真实账号数据的 schema/manifest 示例；
- 可复核的哈希、版本和来源说明；
- 最小、确认可再分发的测试夹具。

不要把官网可见误解为可以把完整 replay 再打包上传。任何新增数据都必须先检查来源、
隐私和再分发边界。
