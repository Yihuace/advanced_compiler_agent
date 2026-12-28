# MLAKVCacheWriteFwdOp 优化日志

> 口径：v3 净冷（512 MiB fp16 读扫描、kernel-only 中位、HBM 1.6 TB/s、Vector 47.31 TFLOPS），6-case 逐 case 等权算术平均。

## 基线历史（2026-12-10 单代表 case 口径）

1. **`T.copy(store_l2_cache_ctrl=8)`**（`WBH_FV`：写留 L2、回写 HBM），编译器默认 `4 = NOTALLOC` 直接穿透
2. body 换 **`SimdVF`**（真 64-lane），每指令从 SimtVF 的 7.4 拍降到 0.5 拍量级
3. 合计：0.0274 → **0.0213 ms**，单代表 case MBU **87.67% → 112.83%**（旧口径，已被逐 case 等权算术平均取代）

## 2026-12-21 ~ 12-24 优化续（v1 → v9 生产版）

| 版本 | ΣT (µs) | 6-case 等权算术平均 MBU | 关键变更 |
|---|---:|---:|---|
| Step0 | 60.070 | 53.08% | 基线（逐 case 汇总） |
| v1 | 51.901 | 60.67% | L2 hints / small 优化 / FP8 重构 |
| v2 | 47.553 | 62.574% | 向量与流水优化 |
| v3 | 44.800 | 65.083% | FP8 + RoPE 路径 |
| v4 | 41.748 | 69.869% | 2D RoPE / small 特化 |
| v5 | 41.040 | 70.530% | 边界与尾波修复 |
| v6 | 40.011 | 71.250% | 低 Grid / 小 case 专项 |
| v7 | 39.870 | 71.394% | Case0 fixed_tokens=64 / blocks=16 |
| v8 | 39.842 | 71.309% | Case4 fixed_tokens=128；Case5 去 `vdiv_0ulp` |
| **v9** | **39.819** | **71.233%** | **Case3 极端 scale 特化 + `tokens==4096` 静态化 + fast/special SimdVF 拆分 + `T.assume` 消 guard** |

### v9 变更（生产快照 4 文件）

- **极端 scale 特化**：`scale_mode` 0/1/2/3（0、有限正常、NaN、±inf）；fused/nonfused 均去除 cold `vdiv_0ulp`（全 6 例 `vdiv_0ulp=0`），保留有限极值 fast residual reciprocal。
- **`tokens==4096` 静态特化**：balanced 73/74 行；配合 `T.assume` 消除生成 `.asc` 全部 min/max 与边界 guard（Case3 `.asc` 533→508 行，Pipe scalar 3.273→2.907 µs）。
- **SimdVF setup 拆分**：fused fast 与 special 各自独立 `__simd_vf__`，fast VF 去掉 cold 常量与 branch 参数。
- **向量精确化简**：positive-scale latent 用 `enc | (raw_high_byte & 0x80)` 替代 `vabs/vcmp/vsel`，对 bf16 ±0/NaN 符号码逐位一致（quant gate 全 0 diff）。
- **被拒候选**：single-mul qadd（非门禁 scale=0.3 fused_adv 26 B 差异，舍入不等价）；prologue full-range UB scan + prechecked gather/store（慢 0.4–1.3 µs）；rows 消融保留 rows=16；Case5 可选 P1 未保留。
- **Case3**：7.120→**6.959 µs**（-2.261% vs v8）；Pipe Dur 7.281 / vec 3.647 / mte2 4.048 / mte3 2.588 / scalar 2.907 µs；UB 64,704 B；Case3 5× SHA256 前缀 `898c459143396591`。
- **正确性**：manifest 6/6 bit-exact、adv 38/38、fused 32/32、Slim 40/40、Grid 45/45、largeN 4/4、v7 adv 324/324、v8 adv 48/48、v9 Case3 36/36、stress 600/600、ascend pytest 9 passed、base pytest 20 passed/10 known failed、ruff clean、quant gate Case3+Case5 0 byte diff。
- **C2 同窗对照**（Step0 / v8 / v9，`arm<3.0%`）：相对 v8 [-0.115%, +0.233%, +0.051%, -0.983%, -2.284%, +1.846%]；24/24 校准 PASS。
