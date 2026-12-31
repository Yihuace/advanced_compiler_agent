#!/usr/bin/env python
"""MANIFEST 校验器：提交算子前必跑，字段/文件齐全才允许提 PR。

用法：
    python 04-一键验收/check_manifest.py <算子名>

退出码：0 = 通过；1 = 有错误（含字段缺失、文件缺失、结论矛盾）。
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

try:
    import yaml
except ImportError:
    print("[ERROR] 缺少 PyYAML：pip install pyyaml")
    sys.exit(1)

CATEGORIES = {"sparse_cv", "cv", "other"}
VERDICTS = {"direct", "failed", "pending"}
CATEGORY_TARGET = {"sparse_cv": 0.50, "cv": 0.80, "other": 0.90}

REQUIRED_TOP = ["op", "category", "source_commit", "kernel_commit",
                "correctness", "precision", "perf", "verdict", "reason", "report"]
REQUIRED_DIRS = ["kernel", "tests", "precision", "perf"]


def main():
    if len(sys.argv) != 2:
        print("用法: python 04-一键验收/check_manifest.py <算子名>")
        sys.exit(1)

    op = sys.argv[1]
    op_dir = os.path.join(ROOT, "03-算子交付", op)
    errors = []

    mf_path = os.path.join(op_dir, "MANIFEST.yaml")
    if not os.path.isfile(mf_path):
        print(f"[FAIL] {op}: 缺少 MANIFEST.yaml")
        sys.exit(1)

    with open(mf_path, encoding="utf-8") as f:
        m = yaml.safe_load(f) or {}

    for key in REQUIRED_TOP:
        if key not in m:
            errors.append(f"MANIFEST 缺字段: {key}")

    if m.get("category") not in CATEGORIES:
        errors.append(f"category 非法: {m.get('category')}（应为 sparse_cv/cv/other）")
    if m.get("verdict") not in VERDICTS:
        errors.append(f"verdict 非法: {m.get('verdict')}（应为 direct/failed/pending）")

    corr = m.get("correctness", {}) or {}
    prec = m.get("precision", {}) or {}
    perf = m.get("perf", {}) or {}
    target = CATEGORY_TARGET.get(m.get("category"))

    if not isinstance(corr.get("pass"), bool):
        errors.append("correctness.pass 必须是 true/false")
    if not isinstance(prec.get("pass"), bool):
        errors.append("precision.pass 必须是 true/false")
    if prec.get("metric") not in {"cos_sim", "rel_err"}:
        errors.append(f"precision.metric 非法: {prec.get('metric')}（应为 cos_sim/rel_err）")
    for k in ("mfu", "mbu", "target"):
        if not isinstance(perf.get(k), (int, float)):
            errors.append(f"perf.{k} 缺失或非数字")
    if not isinstance(perf.get("met"), bool):
        errors.append("perf.met 必须是 true/false")

    route_acc = m.get("route_acceptance")

    # Teeeio 最新 AscendNPU-IR 路线数据优先于仓库内历史 perf 快照。
    if isinstance(route_acc, dict):
        state = route_acc.get("state")
        state_to_verdict = {"meets": "direct", "below": "failed", "pending": "pending"}
        if m.get("route") != "AscendNPU-IR":
            errors.append("route_acceptance 仅可用于 route: AscendNPU-IR")
        if state not in state_to_verdict:
            errors.append("route_acceptance.state 必须为 meets/below/pending")
        elif m.get("verdict") != state_to_verdict[state]:
            errors.append("verdict 与 route_acceptance.state 不一致")
        if state == "meets":
            if corr.get("pass") is not True or prec.get("pass") is not True:
                errors.append("AscendNPU-IR meets 要求正确性与精度均通过")
            mean = route_acc.get("equal_weight_mean")
            route_target = route_acc.get("target")
            if not isinstance(mean, (int, float)) or not isinstance(route_target, (int, float)):
                errors.append("AscendNPU-IR meets 缺少数值型 equal_weight_mean/target")
            elif not mean > route_target:
                errors.append("AscendNPU-IR meets 的等权均值未严格超过目标")
        return_after_route = True
    else:
        return_after_route = False

    # 仓库内历史验收口径：逐用例等权 MFU 或 MBU 任一严格超过类别阈值即为性能过线。
    mfu_eq = perf.get("mfu_equal_weight")
    mbu_eq = perf.get("mbu_equal_weight")
    has_mfu_eq = isinstance(mfu_eq, (int, float))
    has_mbu_eq = isinstance(mbu_eq, (int, float))
    if not return_after_route and m.get("verdict") == "direct":
        if not (has_mfu_eq and has_mbu_eq):
            errors.append(
                "direct 必须同时提供 perf.mfu_equal_weight 与 perf.mbu_equal_weight"
            )
        elif target is not None:
            if not (mfu_eq > target or mbu_eq > target):
                errors.append(
                    "direct 的等权 MFU/MBU 均未严格超过类别阈值"
                )
            expected_met = mfu_eq > target or mbu_eq > target
            if perf.get("met") != expected_met:
                errors.append("perf.met 与等权 MFU/MBU 过线结果不一致")

    if not return_after_route and m.get("verdict") != "direct" and target is not None:
        equal_values = [v for v in (mfu_eq, mbu_eq) if isinstance(v, (int, float))]
        if (
            corr.get("pass") is True
            and prec.get("pass") is True
            and equal_values
            and any(v > target for v in equal_values)
        ):
            errors.append("正确性/精度通过且等权 MFU/MBU 过线，verdict 应为 direct")
        if (
            len(equal_values) == 2
            and perf.get("met") != any(v > target for v in equal_values)
        ):
            errors.append("perf.met 与等权 MFU/MBU 过线结果不一致")

    # 结论一致性
    if corr.get("pass") is False or prec.get("pass") is False:
        if m.get("verdict") == "direct":
            errors.append("正确性/精度不过线，verdict 不得为 direct")
    if m.get("verdict") != "direct" and not str(m.get("reason", "")).strip():
        errors.append("verdict 非 direct 时 reason 必填")

    # 文件齐全
    for d in REQUIRED_DIRS:
        if not os.path.isdir(os.path.join(op_dir, d)):
            errors.append(f"缺目录: {d}/")
    report = os.path.join(op_dir, m.get("report", "验收报告.md"))
    if not os.path.isfile(report):
        errors.append(f"缺验收报告: {m.get('report')}")

    if errors:
        print(f"[FAIL] {op} 校验未通过，共 {len(errors)} 项：")
        for e in errors:
            print(f"  - {e}")
        sys.exit(1)

    print(f"[PASS] {op} MANIFEST 与文件齐全，可提 PR。")


if __name__ == "__main__":
    main()
