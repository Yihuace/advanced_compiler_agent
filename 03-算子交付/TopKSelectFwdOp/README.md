# TopKSelectFwdOp

> 口径：kernel-only（ffts 原始 kernel duration 均值并集，host gap 排除）+ read-flush；
> 分母 = 当卡 `peak_cal` 现场标定（371.4 TFLOPS / 1563.0 GB/s）。
> 本目录按 `advanced_compiler_agent` 的交付规范组织。

## 1. 结论

当前只有跨用例汇总值，缺少 4 个正式用例的逐用例 MFU/MBU，不能计算新口径要求的等权均值。

- **判定**：`failed`（等权证据缺失）
- **历史汇总**：MFU 0.06% / MBU 61.96%，不能替代等权均值
- 下一步：补齐 4 个正式用例的逐用例性能结果后再按 `sparse_cv > 50%` 判定

## 2. 做了什么

- `SLAB` 2048 → **8192**（DMA 块 8 KB → 32 KB），减少 MTE2 起停次数 4×
- 采样改成 **128 行 × 4096** + 分位点居中 + 回退改用 `sort`，回退幅度 **±100 → ±17**
- 合计：11.1033 → **9.0747 ms**，历史汇总 MBU **50.52% → 61.96%**

## 3. 目录

| 路径 | 内容 |
|---|---|
| `MANIFEST.yaml` | 交付清单 |
| `验收报告.md` | 三维度结语 + 证据链接 |
| `kernel/SOURCE.md` | kernel 来源与 commit |
| `perf/` | MFU/MBU 数据与优化日志 |
| `precision/` | 精度对比结果 |
| `tests/` | 正确性用例与 bench |
