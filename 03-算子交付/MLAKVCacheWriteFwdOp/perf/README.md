# perf

MFU/MBU 采用 **v3 净冷**口径（512 MiB fp16 读扫描冲刷、5 warmup + 15 launch、kernel-only 中位、逐 case 等权算术平均）。
分母：HBM **1.6 TB/s**、Vector BF16/FP16 **47.31 TFLOPS**、Cube **378.47 TFLOPS**（按单元/dtype 取分母）。

- `perf.json`：本算子的最终指标（v9 生产版：MFU 0.285% / MBU 71.233%，加权 MBU 131.280%）
- `per_case.json`：6 个 manifest case 逐 case 净冷中位 / MBU / MFU
- `opt_log.md`：优化日志（版本轨迹 + v9 内容与消融）
- `perf_records.jsonl`：逐次测量记录
