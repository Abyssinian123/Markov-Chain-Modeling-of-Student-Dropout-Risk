"""Generate an input-specific report, without copying third-party prose or figures."""

import pandas as pd
from .common import markdown_table


def write_reports(root, cfg, st, models, metrics, comparison, qc, weekly, samples, transitions):
    report = root / "outputs/reports"
    report.mkdir(parents=True, exist_ok=True)
    compared = "NOT_RUN: optional private author HTML is absent. See references/README.md."
    if not comparison.empty:
        summary = (
            comparison.groupby("source")
            .agg(checks=("match", "size"), matches=("match", "sum"))
            .reset_index()
        )
        compared = markdown_table(summary)
    counts = (
        weekly[["id_student", "split"]]
        .drop_duplicates()
        .groupby("split")
        .size()
        .rename("n_students")
        .reset_index()
    )
    times = pd.DataFrame(
        [
            {"model": name, "state": state, "expected_weeks": time}
            for name, m in models.items()
            for state, time in zip(m["p"].index[:-1], m["t"])
        ]
    )
    text = f"""# Reproduction and held-out baseline / 原论文复现与留出学生基线

This report is generated from this run. Method attribution and limitations:
[methodology](../../docs/methodology.md), [source list](../../references/README.md).
本报告由本次计算生成；原论文与本项目扩展的贡献边界见上述说明。

## Population / 样本

Course: {cfg["code_module"]}/{cfg["code_presentation"]}. Reconstructed
{st["students_before_rare_filter"]} students and {st["weekly_rows_before_rare_filter"]} student-weeks.
Strict reconstruction excludes {st["students_excluded_rare"]} students ever in rare E0/A0 states.
Prediction merges E0/EE and A0/AE, retaining eligible students regardless of future activity.

{markdown_table(counts)}

## Predictive baseline / 预测基线

Retrospective student holdout; training students contribute their full 29-week trajectories.
At week t, predict formal withdrawal in (7t, 7(t+{cfg["horizon_weeks"]})].
This design does not estimate prospective calendar-time deployment performance.
同一学生的多个起点相关；正式退课与不活跃是不同事件。

{markdown_table(metrics)}

## Infinite-horizon calculations / 无限期吸收计算

{markdown_table(times)}

These extrapolate a fixed chain indefinitely; absorption probability one does not mean
all real students will withdraw. 本结果不能解释为现实课程的最终退课比例。

## Optional source comparison / 可选来源数值核验

{compared}

Detailed numeric differences: `../reproduction/numeric_comparison.csv`.
Source figures and text are not redistributed. The accepted manuscript and the author
notes contain different displayed probabilities; do not fit to rounded reference matrices.
A small P3 fundamental-matrix last-digit discrepancy is retained (about 5.06e-8).
See [reproduction notes](../../docs/reproduction.md) for source locators and tolerances.

## Checks / 检查

{int(qc.passed.sum())}/{len(qc)} data, matrix and information-boundary checks passed.
See `../run/quality_checks.csv`, unit test log, and manifest for input/config/code hashes.
Test coverage is evidence for checked invariants, not proof of absence of all bias.
"""
    (report / "reproduction.md").write_text(text, encoding="utf-8")
