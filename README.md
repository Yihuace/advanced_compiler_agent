# advanced_compiler_agent — 950PR 算子迁移与优化仓

把 TileOPs 的 LLM 算子从 GPU 迁移到华为昇腾 **Ascend 950PR**，并在 950PR 上做正确性验证与性能优化。

本仓保存算子实现、测试、精度与性能证据，以及可复现的迁移和优化文档。

- 硬件：Ascend950PR（`npu-smi` 报 `NPU Name: 9579`，28 cube / 56 vector）
- 软件：CANN 9.2.x / python 3.12 / torch 2.13.0+cpu / torch-npu 2.13.0rc1 / tilelang 0.1.15
- 环境指纹：`env/versions.txt`、`env/env-manifest.json`、`env/requirements-freeze.txt`

---

## 快速使用

### 1. 新机器就位

```bash
git clone git@github.com:your-org/advanced_compiler_agent.git
cd advanced_compiler_agent
bash restore.sh            # 装依赖 + 生成本机工具链锁 + 无卡编译冒烟
```

### 2. 启动迁移框架（Agent 流水线）

```bash
cd tilelang-mlir-ascend-950
source .agents/platforms/toolchains/ascend/env-950pr.sh
check_950pr                 # 四项自检
opencode                    # 选 tilelang-op-conductor
```

### 3. 提交算子（一个算子一个目录）

> 首次使用先读 [06-交付说明/快速上手.md](06-交付说明/快速上手.md)。

```bash
git checkout -b feat/op-<算子名>                 # 1. 开分支
# 2. 拷贝 03-算子交付/_TEMPLATE → 03-算子交付/<算子名>/，填 MANIFEST.yaml 与验收报告
python 04-一键验收/check_manifest.py <算子名>    # 3. 本地校验
python 04-一键验收/generate_report.py            # 4. 重建总表
git push && 提 PR                                # 5. 提交审核
```

详细规范见 [06-交付说明/提交规范.md](06-交付说明/提交规范.md)。

## 仓库规则

| 规则 | 内容 |
|---|---|
| 一算子一目录 | 修改 `03-算子交付/<算子名>/`，避免与无关算子混合 |
| 分支 + PR | 使用 `feat/op-*` 分支并通过 PR 审核，不直接 push `main` |
| 总表不手改 | `01-验收总览/` 下的表由 `generate_report.py` 生成 |
| 结果留痕 | 结果写 `05-结果留痕/<日期>/<算子名>/` |
| 资料归位 | 算子代码 → `TileOPs-ascend950/`；优化经验 → `算子优化经验-总汇.md`；瓶颈报告 → 算子目录的 `perf_opt/`、`evidence/` |
| 设备使用 | 用卡前先 `npu-smi info` 确认空闲；性能测试避免并发干扰 |
| 接入方式 | 使用 fork + PR；启用分支保护时禁止直接写入 `main` |

## 目录速览

| 路径 | 作用 |
|---|---|
| `tilelang-mlir-ascend-950/` | 框架执行环境（conductor + 子代理 + 知识库 + 算子实验） |
| `TileOPs-ascend950/` | 交付目标仓（kernel 落点 + tests + benchmarks） |
| `TileOPs/` | GPU 上游算子库，迁移源（`$GPU_REPO`，只读） |
| `03-算子交付/` | 每算子一个目录：MANIFEST + kernel + tests + precision + perf |
| `04-一键验收/` | 自测脚本：环境自检 / 一键跑 / 报告生成 |
| `01-验收总览/`、`02-验收口径/`、`05-结果留痕/`、`06-交付说明/` | 验收总表、口径、留痕与交付说明 |
| `gpu_mirror_950pr/` | 950PR 镜像/工作负载对照 |
| `ascend950-eval/` | 可行性/迁移流程文档 |
| `env/` | 环境指纹、依赖锁、版本记录 |
| `算子优化经验-总汇.md` | 迁移踩坑与优化经验 |
| `wheels/` | torch-npu 等 PyPI 拿不到时的本地 wheel |

## 哪些东西不在仓库里

仓库刻意**不存**大件，按需重建或单独同步：

| 内容 | 体积 | 处理方式 |
|---|---|---|
| `venv-ascend950/` | 1.4G | 不入库，`restore.sh` / `setup.sh` 现场创建 |
| `/usr/local/Ascend`（CANN） | 13G | 随驱动盘安装，不入库 |
| `shared_assets/`（模型 + 数据集） | ~6.3T | 不入库，见 [ASSETS.md](ASSETS.md) |
| `**/reports/`、msprof 产物、`kernel_meta/` | 数百 MB | 不入库（生成物，跑一次就有） |
| `.deepseek.key` / `.env` | 几十字节 | 不入库（密钥）；本机自行放置 |

## 真的要用卡

```bash
export ASCEND_RT_VISIBLE_DEVICES=0          # 先 npu-smi info 选一张空卡
export PYTHONPATH=$PWD/tilelang-mlir-ascend-950/examples/TileOPs:$PYTHONPATH
python -m pytest tilelang-mlir-ascend-950/examples/TileOPs/tests/ops/<你的算子测试> -q
```

编译和设计阶段不占卡（`ASCEND_RT_VISIBLE_DEVICES=` 置空即可），只有精度与调优阶段需要独占卡。

## 常见问题

| 现象 | 处理 |
|---|---|
| `fingerprint differs from ...` | 锁不是本机生成的，重跑 `bash setup-framework.sh` |
| `torch-npu` 装不上 | 确认 `wheels/` 下有 cp312 的 wheel，且用 `--no-index --find-links wheels` |
| `unrecognized device model` | `npu-smi info -t board -i 0` 看 `NPU Name` 是否为 9579 |
| `aclrtGetSocName` 失败 | 该驱动特性，型号统一用 `npu-smi info -t board` 取 |
| `Agent not found: "tilelang-op-conductor"` | 必须在 `tilelang-mlir-ascend-950/` 内启动 opencode，中途别换目录 |
| `CXX: None` 告警 | 编译走 `bishengir`，不经宿主编译器；涉及 host 编译时再设 `CXX` |

## 验收区说明

01-06 编号区保存验收总表、口径、算子交付包、一键检查脚本和结果留痕；汇总表统一由
`generate_report.py` 生成。

仓库结构与开发资料关系见 [06-交付说明/与开发仓关系.md](06-交付说明/与开发仓关系.md)。
