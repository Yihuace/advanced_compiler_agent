# MLAKVCacheWriteFwdOp

> 口径：v3 净冷（512 MiB fp16 读扫描冲刷、5 warmup + 15 launch kernel-only 中位、逐 case 等权算术平均）；
> 分母：HBM 1.6 TB/s，Vector BF16/FP16 47.31 TFLOPS（Cube 378.47 TFLOPS）。
> 本目录按 `advanced_compiler_agent` 的交付规范组织。

## 1. 结论

- **判定**：`failed`（6-case 算术平均 MBU **71.233%** < 90% 达标线；加权 MBU 131.280% / 2100.49 GB/s）
- **MFU** 0.285% / **MBU** 71.233%（6-case 等权算术平均）
- 一句话原因：2 个 prefill case 写被 L2 吸收达 ~171% MBU、已贴读墙；4 个小尺寸/FP8 case 受固定 launch/scalar/尾波地板与 Case3 向量量化链限制，算术平均被拉低。

## 2. 做了什么（v9 生产版，2026-12-21..24）

- **16-bit prefill / small path**：L2 load/store hint、small fixed-token 特化、Grid 收缩与尾波优化；prefill 从 Step0 16.74 µs 降至 13.8 µs。
- **FP8 + RoPE path**：`SimdVF` 64-lane 量化、快速除法 + 边界 exact fallback、2D RoPE gather、`fast/special SimdVF` 拆分、`tokens==4096` 静态特化。
- **v9 Case3 专项**：极端 scale（0/NaN/±inf）特化并去除 cold `vdiv_0ulp`（2→0）、`T.assume` 消除全部边界 guard（scalar 3.273→2.907 µs）。
- **版本轨迹**：ΣT 60.070 µs（Step0）→ 51.901（v1）→ 47.553（v2）→ 44.800（v3）→ 41.748（v4）→ 41.040（v5）→ 40.011（v6）→ 39.870（v7）→ 39.842（v8）→ **39.819 µs（v9，-33.71% vs Step0）**。
- **6-case 算术平均 MBU**：53.08%（Step0）→ 60.67 → 62.574 → 65.083 → 69.869 → 70.530 → 71.250 → 71.394 → 71.309 → **71.233%**（v9）。

## 3. 目录

| 路径 | 内容 |
|---|---|
| `MANIFEST.yaml` | 交付清单 |
| `验收报告.md` | 三维度结语 + 五段评估分析 + 证据链接 |
| `kernel/SOURCE.md` | kernel 来源、sha256、门控与默认路由 |
| `perf/` | MFU/MBU 数据、逐 case JSON、优化日志、逐次记录 |
| `precision/` | 精度对比结果 |
| `tests/` | 正确性用例说明与 benchmark |
