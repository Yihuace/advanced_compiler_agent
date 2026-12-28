# Kernel 来源

- 算子：`MLAKVCacheWriteFwdOp`
- 来源仓：`yyttt6/TileOPs`，分支 `ascend950`（guoyihua 工作树）
- 基线 commit：`7431a58`；基线 kernel commit：`2362d1e`
- **2026-12-21 ~ 12-24 v9 优化增量**：更新 4 个 Ascend kernel 快照；`ops/attention/mla_cache_write.py`、`workloads/attention/mla_cache_write.py`、`manifest/spec/attention.yaml`、`perf/formulas.py` 及测试文件为只读未改动。

## 快照文件

| 文件 | 来源路径 | md5 | sha256 |
|---|---|---|---|
| `kernel/attention/mla_kv_cache_write.py` | `src/tileops/kernels/ascend/attention/mla_kv_cache_write.py` | `9dd2463c1d92597d9444cddd83891cef` | `a570b8dfe98c255488473f3d7694a1042c2eb43301403db74bb73d3e0a012688` |
| `kernel/attention/mla_kv_cache_write_fp8_fastdiv.py` | `src/tileops/kernels/ascend/attention/mla_kv_cache_write_fp8_fastdiv.py` | `ad575bc1184d95b7b3609b09f7686bbd` | `7cc0aa916510f75a3e8a46f50bd335c2db9022b8fffe4504a27a469d35055522` |
| `kernel/attention/mla_kv_cache_write_fp8_rope2d.py` | `src/tileops/kernels/ascend/attention/mla_kv_cache_write_fp8_rope2d.py` | `7488a48d93a99c9422eea4ace3420a3a` | `09a0188dd9598484840e32dbc687f1d8b43c064e48f9e900e3e96db99d3ef257` |
| `kernel/attention/mla_kv_cache_write_fp8_simd.py` | `src/tileops/kernels/ascend/attention/mla_kv_cache_write_fp8_simd.py` | `c6ce1da57f66e521573b7c041a56be48` | `151c98e5b87c525313adb933bfab0b45ed2094144632d93e169a7b53126c9af3` |

## 默认实现与路由

- **基础路径**：`mla_kv_cache_write.py` 注册 `ascend`（`AscendMLAKVCacheWriteKernel`），覆盖 16-bit 与 FP8 通用/小尺寸/非对齐路径。
- **FP8 SimdVF**：`mla_kv_cache_write_fp8_simd.py` 注册 `ascend-mla-fp8-simd`（`TILEOPS_MLA_FP8_SIMD`，默认开），64-lane SimdVF 完成量化/饱和/NaN 编码；`preferred_over={"ascend"}`。
- **FP8 fastdiv**：`mla_kv_cache_write_fp8_fastdiv.py` 注册 `ascend-mla-fp8-fastdiv`（`TILEOPS_MLA_FP8_FASTDIV`，默认开，依赖 SIMD），硬件 vdiv + 位边界 exact fallback；`preferred_over={"ascend", "ascend-mla-fp8-simd"}`；模块末尾导入 `rope2d`。
- **FP8 + RoPE rope2d**：`mla_kv_cache_write_fp8_rope2d.py` 注册 `ascend-mla-fp8-rope2d`（`TILEOPS_MLA_FP8_ROPE2D`，默认开，`=0` 可关闭；依赖 FASTDIV/SIMD），`preferred_over={"ascend", "ascend-mla-fp8-simd", "ascend-mla-fp8-fastdiv"}`，对齐的 fused-RoPE FP8 调用默认路由至此；含 `tokens==4096` 静态特化、fast/special SimdVF 拆分与极端 scale 特化（无 `vdiv_0ulp`）。
- **门控落点**：`src/tileops/kernels/ascend/__init__.py` 末尾的 `TILEOPS_MLA_FP8_SIMD/_FASTDIV/_ROPE2D` env 段；`src/tileops/kernels/ascend/attention/__init__.py` 导入 `AscendMLAKVCacheWriteKernel`。

## TileOPs-ascend950 落点

- 状态：**待合并到 `TileOPs-ascend950`（验收仓 vendored 快照为旧版，尚无 ascend/attention/mla_kv_cache_write*.py 与 env 门控）**。
- 本次交付为 `TileOPs`（开发仓）v9 生产快照；合并时需把上表 4 文件放入 `TileOPs-ascend950/src/tileops/kernels/ascend/attention/` 并同步上述 `__init__.py` 门控。
