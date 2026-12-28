# Kernel 来源

- 算子：`SSDChunkCouplingFwdOp`
- 生效实现（生产报告实际导入）：`tilelang-mlir-ascend-950/examples/TileOPs/tileops/kernels/mamba/ssd_chunk_coupling`

## 快照文件

| 文件 | 来源 | sha256 |
|---|---|---|
| `kernel/mamba/ssd_chunk_coupling/ssd_chunk_coupling.py` | `TileOPs/tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling.py` | `3c84e4a26120995e3faaf096e47a0acff005b758a24683a842c69338fdab79e7` |
| `kernel/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel/__init__.py` | `TileOPs/tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel/__init__.py` | `7887110516961ae554e5a6d1b07f20138b199fe08216e580a85af00c93758e43` |
| `kernel/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel/perf_opt/__init__.py` | `TileOPs/tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel/perf_opt/__init__.py` | `6aedcd2c5e67d385b9597bc8e8d5386e43578665ed0c182e1b21fadfbaf0d6ec` |
| `kernel/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel/perf_opt/_ssd_chunk_coupling_kernel.py` | `TileOPs/tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel/perf_opt/_ssd_chunk_coupling_kernel.py` | `11050f01863516c7a6eb92be63f601ba2105980b896710c35050c063979279bf` |

> **当前采纳：perf17 L2 缓存提示（2026-12-28）**。在 perf13 部署件（`256677b3…`）基础上，仅给三条调优路径的 C/B GM→L1 `T.copy` 增加 `l2_cache_ctrl`（row_panel / persistent：C、B 均 `NOTALLOC_KEEP`；half_panel：C `NOTALLOC_KEEP`、B `NORMAL_PREF`），不改计算、掩码、零填充、输出写回与网格；生成码除 `asc_load_l2_cache_mode` 外与基线逐字节相同。精度门 `--level all`：L0 9/9、L1 8/8、L2 4/4、boundary 10/10，`max_diff=0.125`。旧部署件 `256677b3…` 备份于 `tilelang-mlir-ascend-950/examples/TileOPs/tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel/history_version/_ssd_chunk_coupling_kernel_pre_perf17_256677b3.py`。
>
> perf17 数据来自 `tilelang-mlir-ascend-950/examples/ssd_chunk_coupling_perf17/perf_opt/` 的 msopprof 同窗口交错 A/B（780m/2p7b 9 轮中位；grouped 5 轮中位）：三 case 等权算术平均 MBU **84.86% → 97.16%**、加权 MBU **114.53% → 135.69%**、平均耗时 16.022 → 13.524 µs（−15.6%）。此前的 perf10/11/12/13 仍为已采纳的基础组合优化（row-panel 组合双缓冲 + persistent 组合双缓冲/角块 SimdVF/局部 zh=16 + half-panel 重块静态展开/L1 staging/MTE2 预取/局部 zh=16）；旧版 `fbe122d4…` 备份在 `history_version/_ssd_chunk_coupling_kernel_pre_perf13.py`。

## TileOPs-ascend950 落点

> 本 PR 只交付 `examples/TileOPs` 的生效件快照与验收数据；`TileOPs-ascend950` 中的落点如果是旧实现/独立实现，**未在本 PR 中替换为 perf_opt 版**。

- 状态：**已注册**
- 落点：`TileOPs-ascend950/src/tileops/kernels/ascend/mamba/chunks.py`（sha256 `26f35d40c1da23f7…`）
- 说明：已注册：register_kernel_type("SSDChunkCouplingFwdOp", "ascend", AscendSSDChunkCouplingKernel)。

- 历史生产报告（perf13，3 次中位）：`20261217_070307_284283` / `070413_567020` / `070519_914427`（均 `_SSDChunkCouplingFwdOp`）；perf17 对应正式 3 次生产 msprof 复测与锁频 Verify 待补。
