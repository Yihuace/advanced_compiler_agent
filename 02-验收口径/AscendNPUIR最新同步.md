# AscendNPU-IR 最新数据同步

## 数据源

- 仓库：`Teeeio/advanced_compiler_agent`
- 路线：仅 `AscendNPU-IR`
- `team` 提交：`f87f808a7d928251d14cd0c62350db6c15e24a10`
- `stage-reports` 提交：`d8c9c2f5b16e79144ef2dfc38ea54ea5b4b2c54f`
- 同步时间：2026-12-31

`OpenTileIR`、其他路线以及尚未按新流程提交的算子不计入本轮统计。

## 路线统计

| 状态 | 数量 |
|---|---:|
| 开发实测过线、S4 验收候选 | 19 |
| 已实测未过线、S3 | 5 |
| S1 迁移、待复测 | 20 |
| 合计 | 44 |

“S4 验收候选”表示当前路线提交材料审核通过、开发实测过线；正式验收仍需复测确认。

## 数据优先级

当 `MANIFEST.yaml` 存在 `route: AscendNPU-IR` 和 `route_acceptance` 时：

1. 以 `route_acceptance` 为当前路线状态；
2. 仓库内原有 `perf` 数据保留作历史追溯；
3. `verdict` 与 `route_acceptance.state` 保持一致：
   - `meets` → `direct`
   - `below` → `failed`
   - `pending` → `pending`

待复测不等于未达标，只表示当前路线尚无同版全量实测结果。
