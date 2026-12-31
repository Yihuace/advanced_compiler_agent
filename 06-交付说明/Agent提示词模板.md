# Agent 提示词模板

将下面内容复制给 AI Agent，并替换 `<算子名>`：

---

请在 `advanced_compiler_agent` 仓库中迁移并验证 `<算子名>`。

开始前依次阅读：

1. 根目录 `README.md`
2. `06-交付说明/快速上手.md`
3. `06-交付说明/提交规范.md`
4. `03-算子交付/_TEMPLATE/README.md`

约束：

- 使用 `feat/op-<算子名>` 分支，不直接修改 `main`；
- 只修改 `03-算子交付/<算子名>/`、该算子的实验目录和
  `TileOPs-ascend950/src/` 中对应落点；
- 不修改其他算子的目录；
- 不手改 `01-验收总览/` 下的生成文件；
- 性能数据至少采集 3 次并取中位数，保留原始值；MBU 必填；
- 提交前运行：

  ```bash
  python 04-一键验收/check_manifest.py <算子名>
  python 04-一键验收/generate_report.py
  ```

- 在 PR 描述中粘贴 `check_manifest.py` 的 PASS 输出。
