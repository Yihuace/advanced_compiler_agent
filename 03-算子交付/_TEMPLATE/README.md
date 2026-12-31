# 算子交付模板说明

复制整个目录为 `03-算子交付/<算子名>/`，然后：

## 1. 目录内容

| 文件/目录 | 怎么填 |
|---|---|
| `MANIFEST.yaml` | 照注释填；等权 MFU 或 MBU 任一过线：`other>90%` / `cv>80%` / `sparse_cv>50%` |
| `验收报告.md` | 三维度结论 + 证据链接；两个等权指标均未过线时判 failed 并写原因分析 |
| `kernel/` | 950PR kernel 源码 snapshot + `kernel/SOURCE.md`（写明取自 TileOPs-ascend950 的哪个 commit） |
| `tests/` | 正确性 pytest 用例（从 TileOPs-ascend950/tests/ops 拷贝本次验收版本） |
| `precision/` | 精度比对脚本 + 结果 JSON（GPU vs NPU，同输入同 dtype） |
| `perf/` | 逐用例 MFU/MBU 原始数据及等权均值，3 次取中位数 |

## 2. 提交前校验

```bash
python 04-一键验收/check_manifest.py <算子名>     # 字段/文件齐全校验
python 04-一键验收/generate_report.py            # 重建总表
```

## 3. 提交流程（5 步）

```bash
git checkout -b feat/op-<算子名>
# 填目录内容
python 04-一键验收/check_manifest.py <算子名>
python 04-一键验收/generate_report.py
git push && 提 PR        # 提交审核，规则见 06-交付说明/提交规范.md
```

## 4. 硬规矩

- `01-验收总览/` 下两个 md 是脚本生成的，**不要手改**；
- 结果留痕写 `05-结果留痕/<日期>/<算子名>/`；
- 正确性/精度不过线，一律不得提交 verdict=direct；
- 未过线的 `reason` 必须一句话写清，报告必须带五段分析。
