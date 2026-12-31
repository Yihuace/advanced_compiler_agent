# MFU / MBU 与等权统计口径

> 本文件是性能验收的统一计算口径。直接达标看等权 MFU 或等权 MBU；不再只看 MFU，也不使用时间、FLOPs 或字节数加权值替代等权均值。

## 1. 性能达标

| 算子类型 | 类别值 | 达标线 |
|---|---|---:|
| 纯 Vector / 非 CV 类 | `other` | 等权 MFU 或 MBU **> 90%** |
| 稀疏 CV 融合型 | `sparse_cv` | 等权 MFU 或 MBU **> 50%** |
| 其他 CV 融合型 | `cv` | 等权 MFU 或 MBU **> 80%** |

```text
性能过线 = mfu_equal_weight > target 或 mbu_equal_weight > target
```

正确性、精度和性能三项都通过，才可填写 `verdict: direct`。

## 2. 等权 MFU

```text
MFU_i = FLOPs_i / t_i / P_peak
mfu_equal_weight = sum(MFU_i) / N
```

- `i` 为正式用例；
- `N` 为正式用例总数；
- `t_i` 为该用例净执行时间；
- `P_peak` 使用 Ascend 950PR 峰值；
- 每个用例权重均为 `1/N`。

## 3. 等权 MBU

```text
MBU_i = bytes_i / t_i / BW_peak
mbu_equal_weight = sum(MBU_i) / N
```

- `bytes_i` 必须注明是实测 HBM 字节还是模型/接口字节；
- `BW_peak` 使用 Ascend 950PR 带宽口径；
- 每个用例权重均为 `1/N`。

## 4. 不应使用的汇总方式

以下结果只能作为诊断信息，不能直接用于达标判定：

- 用时延加权；
- 用 FLOPs 或读写字节加权；
- 只取一个主用例、代表用例或最快用例；
- 用总时间与总 FLOPs/字节相除得到的加权利用率；
- 只统计部分用例。

## 5. 豁免路径

等权 MFU 和 MBU 均未严格超过阈值，但正确性和精度通过时，可按以下路径申请豁免：

1. 出具五段评估分析报告；
2. 同 shape、同 dtype、同输入下，950PR 耗时不超过 TileOPs GPU 调优参考实现，即加速比 ≥ 1.0×；
3. 至少采样 3 次取中位数；
4. 标注 GPU、950PR 的硬件规格、软件版本、时钟与占用条件。

正确性、精度不适用豁免。

## 6. 采样与留痕

- 每个数据点至少采样 3 次并取中位数；
- 保留原始值、波动范围和环境快照；
- 结果写入 `03-算子交付/<算子>/perf/`；
- `MANIFEST.yaml` 必须同时记录 `mfu_equal_weight`、`mbu_equal_weight` 及来源说明。
