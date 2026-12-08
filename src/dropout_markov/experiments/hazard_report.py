"""Render the optimization comparison as a Chinese report and figures."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import ticker
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


MODELS = ("A_BASE", "B_DEADLINE", "B_TIME", "B_TIME_DEADLINE")
EVALUATIONS = ("2014J_train_cv", "2013J_transfer")
MODEL_NAMES = {
    "A_BASE": "A 齐次链",
    "B_DEADLINE": "B 截止分段",
    "B_TIME": "B 周次",
    "B_TIME_DEADLINE": "B 周次与截止",
}
MODEL_COLORS = {
    "A_BASE": "#607388",
    "B_DEADLINE": "#AD4D23",
    "B_TIME": "#007B79",
    "B_TIME_DEADLINE": "#663B88",
}
INK = "#203244"
GRID = "#D9E2E9"


from ..plotting import chinese_font as _chart_font


def _axes_style(ax, grid_axis):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color(GRID)
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)


def _save(fig, out, name):
    fig.savefig(out / name, dpi=190, facecolor="white")
    plt.close(fig)


def _comparison_plot(out, summary):
    fig, axes = plt.subplots(
        1, 2, sharex=True, sharey=True, figsize=(11.3, 4.0), layout="constrained"
    )
    titles = ("2014J 训练期分组交叉验证", "2013J 跨期留出评估（误差线为 95% 区间）")
    for ax, evaluation, title in zip(axes, EVALUATIONS, titles):
        data = summary.loc[evaluation]
        for y, model in enumerate(MODELS):
            row = data.loc[model]
            delta = row.delta_brier * 1000
            color = MODEL_COLORS[model]
            if evaluation == "2013J_transfer" and model != "A_BASE":
                interval = row[["ci_low", "ci_high"]].to_numpy(dtype=float, na_value=np.nan) * 1000
                if np.isfinite(interval).all():
                    ax.hlines(y, interval[0], interval[1], color=color, linewidth=2)
                    ax.vlines(interval, y - 0.065, y + 0.065, color=color, linewidth=1.4)
            ax.scatter(delta, y, s=46, color=color, zorder=3)
        ax.axvline(0, color="#8091A0", linestyle="--", linewidth=1.1, zorder=1)
        ax.set_title(title, fontsize=12, weight="bold", pad=9)
        ax.set_yticks(range(len(MODELS)), [MODEL_NAMES[model] for model in MODELS])
        ax.set_ylim(len(MODELS) - 0.5, -0.5)
        ax.xaxis.set_major_locator(ticker.MaxNLocator(6))
        ax.tick_params(axis="y", length=0)
        ax.margins(x=0.14)
        _axes_style(ax, "x")
    fig.suptitle("四个模型的预测误差对比", fontsize=16, weight="bold")
    fig.supxlabel("相对 A 的 Brier 差值（以 0.001 为单位，越低越好）", fontsize=10.5)
    _save(fig, out, "model_comparison.png")


def _transfer_plot(out, weekly, audit, horizon):
    frame = weekly.loc[weekly.evaluation.eq("2013J_transfer")].sort_values("prediction_week")
    observed = frame.loc[frame.model_id.eq("A_BASE")]
    weeks = observed.prediction_week
    fig, ax = plt.subplots(figsize=(11.2, 4.85), layout="constrained")
    ax.plot(
        weeks,
        observed.observed_rate,
        color=INK,
        linewidth=2.2,
        marker="o",
        markersize=3.8,
        label="实际退课比例",
        zorder=3,
    )
    line_styles = ("--", "-.", "-", ":")
    for model, style in zip(MODELS, line_styles):
        rows = frame.loc[frame.model_id.eq(model)]
        ax.plot(
            rows.prediction_week,
            rows.mean_predicted_risk,
            color=MODEL_COLORS[model],
            linewidth=1.9,
            linestyle=style,
            label=MODEL_NAMES[model],
            zorder=4,
        )
    handles, _ = ax.get_legend_handles_labels()
    visible_deadlines = [
        int(week) for week in audit["deadline_weeks"] if weeks.min() <= int(week) <= weeks.max()
    ]
    gray = "#8A96A0"
    for week in visible_deadlines:
        ax.axvline(week, color=gray, linestyle=":", linewidth=1.1, zorder=1)
    if visible_deadlines:
        handles.append(Line2D([], [], color=gray, linestyle=":", label="2013J TMA 截止周"))
    ax.set_xlim(weeks.min() - 0.35, weeks.max() + 0.35)
    ax.set_xticks(weeks)
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_locator(ticker.MaxNLocator(6))
    ax.yaxis.set_major_formatter(ticker.PercentFormatter(1))
    ax.set_xlabel("预测起始周")
    ax.set_ylabel(f"未来 {horizon} 周内退课比例")
    _axes_style(ax, "y")
    ax.legend(
        handles=handles,
        loc="upper right",
        ncols=2,
        frameon=True,
        framealpha=1,
        edgecolor=GRID,
        fontsize=9.5,
    )
    fig.suptitle("2013J 跨期留出集的逐周风险", fontsize=16, weight="bold")
    _save(fig, out, "weekly_transfer_risk.png")


def _interval_text(row):
    if pd.isna(row.ci_low) or pd.isna(row.ci_high):
        return "—"
    return f"[{row.ci_low:+.8f}, {row.ci_high:+.8f}]"


def _winning_models(rows):
    lowest = rows.brier_score.min()
    winners = rows.index[rows.brier_score.eq(lowest)]
    return "、".join(MODEL_NAMES[model] for model in winners)


def _deadline_comparison(rows):
    difference = rows.loc["B_TIME_DEADLINE", "brier_score"] - rows.loc["B_TIME", "brier_score"]
    direction = "更低" if difference < 0 else "更高" if difference > 0 else "相同"
    return f"加入截止信息后，Brier 点估计{direction}（周次与截止减周次为 {difference:+.8f}）"


def _external_baseline_result(rows):
    statements = []
    for model in MODELS[1:]:
        row = rows.loc[model]
        if pd.isna(row.ci_low) or pd.isna(row.ci_high):
            detail = f"差值点估计为 {row.delta_brier:+.8f}"
        elif row.ci_high < 0:
            detail = "差值区间完全低于 0，支持在该留出样本上误差更低"
        elif row.ci_low > 0:
            detail = "差值区间完全高于 0，支持在该留出样本上误差更高"
        else:
            detail = "差值区间包含 0，这次评估无法确认误差有差异"
        statements.append(f"- {MODEL_NAMES[model]}相对 A，{detail}。")
    return "\n".join(statements)


def _direct_transfer_contrast(out):
    path = out / "paired_comparisons_2013J.csv"
    if not path.is_file():
        return ""
    comparisons = pd.read_csv(path)
    row = comparisons.loc[
        comparisons.model_id.eq("B_TIME_DEADLINE") & comparisons.reference_model.eq("B_TIME")
    ].iloc[0]
    if row.ci_low > 0:
        interpretation = "控制周次后，加入截止信息使这期样本的误差增加。"
    elif row.ci_high < 0:
        interpretation = "控制周次后，加入截止信息使这期样本的误差降低。"
    else:
        interpretation = "比较区间包含 0，截止信息的增量价值仍不明确。"
    return (
        f"次要对比中，周次与截止模型减周次模型的 Brier 差为 **{row.delta_brier:+.8f}**，"
        f"95% 区间 **{_interval_text(row)}**。{interpretation}完整比较见 `paired_comparisons_2013J.csv`。"
    )


def _early_week_comparison(weekly, early_week, horizon):
    origin = early_week - 1
    at_origin = weekly.loc[weekly.prediction_week.eq(origin)].set_index(["evaluation", "model_id"])
    source_observed = at_origin.loc[("2014J_train_cv", "A_BASE"), "observed_rate"]
    external = at_origin.loc["2013J_transfer"]
    actual = external.loc["A_BASE", "observed_rate"]
    pooled = external.loc["A_BASE", "mean_predicted_risk"]
    week_model = external.loc["B_TIME", "mean_predicted_risk"]
    return (
        f"第 {origin} 周末起算，`2014J` 训练期在未来 {horizon} 周的实际退课比例为 "
        f"**{source_observed:.2%}**，`2013J` 为 **{actual:.2%}**。"
        f"同一批 `2013J` 起点上，A 的平均预测为 **{pooled:.2%}**，"
        f"周次模型为 **{week_model:.2%}**。这组结果直接显示出早期风险在两期开课之间的差异。"
    )


def _format_coefficient_rows(coefficients):
    fitted = coefficients.loc[coefficients.model_id.isin(MODELS[2:])]
    rows = [
        f"| `{row.model_id}` | `{row.term}` | {row.coefficient:+.5f} |"
        for row in fitted.itertuples(index=False)
    ]
    return "\n".join(rows)


def _write_report(out, summary, weekly, fold_metrics, audit, coefficients, protocol):
    cv, transfer = (summary.loc[evaluation] for evaluation in EVALUATIONS)
    cv_base, transfer_base = cv.loc["A_BASE"], transfer.loc["A_BASE"]
    horizon = protocol["horizon_weeks"]
    early_week = protocol["early_destination_week"]
    primary = transfer.loc["B_TIME"]
    week_center = protocol.get("week_center", 15)
    week_scale = protocol.get("week_scale", 8)
    logistic_c = protocol.get("logistic_C", 1)
    phase_radius = protocol.get("deadline_window_weeks", 1)
    transfer_days = "、".join(map(str, audit["deadline_days"]))
    transfer_weeks = "、".join(map(str, audit["deadline_weeks"]))
    tables = {}
    for evaluation, rows in (("cv", cv), ("transfer", transfer)):
        lines = []
        for model in MODELS:
            row = rows.loc[model]
            cv_wins = fold_metrics.loc[fold_metrics.model_id.eq(model), "delta_brier"].lt(0).sum()
            extra = (
                _interval_text(row)
                if evaluation == "transfer"
                else f"{cv_wins}/{protocol['cv_n_splits']}"
            )
            lines.append(
                f"| `{model}` | {row.mean_predicted_risk:.4%} | {row.brier_score:.8f} | "
                f"{row.student_weighted_brier:.8f} | {row.delta_brier:+.8f} | {extra} |"
            )
        tables[evaluation] = "\n".join(lines)
    report = f"""# B 优化　退课风险的周次效应与作业截止信息

## 四个模型如何比较

这次优化检验两个问题。加入课程周次能否改善未来 {horizon} 周内正式退课的预测？控制周次后，作业截止日历还能否继续改善预测？

| 模型 | 单步转移如何估计 |
|---|---|
| `A_BASE` | 用一套训练转移矩阵，所有目标周共用。 |
| `B_DEADLINE` | 分别用截止附近、普通周训练转移矩阵，每步按目标周选矩阵。 |
| `B_TIME` | 对正式退课的单步概率拟合 L2 正则化逻辑回归（C={logistic_c}），使用当前状态、目标第 {early_week} 周指标和课程周次项 `(目标周 − {week_center}) / {week_scale}`。 |
| `B_TIME_DEADLINE` | 在 `B_TIME` 的退课概率中加入目标周是否在截止附近。 |

两个周次模型的当前状态以 `00` 为参照，并共用按起始状态汇总的未退课条件转移概率。令 `h_i(w)` 为逻辑回归估计的目标周 `w` 单步退课风险，`M_ij` 为尚未退课时的条件转移概率。进入退课态的概率为 `h_i(w)`，留在课程内并转入状态 `j` 的概率为 `(1 − h_i(w)) M_ij`。四个模型都按时间顺序相乘得到累计退课概率，截止附近包含每期 TMA 截止周及前后各 {phase_radius} 周。第 {early_week} 目标周由 `FFF/2014J` 的探索性诊断选定。

## 评估数据

训练期评估只使用 `FFF/2014J` 的原训练学生。按学生分 {protocol["cv_n_splits"]} 折，每折重新拟合、用同一批折外预测起点比较四个模型，随机种子为 {protocol["cv_seed"]}。原 `2014J` 固定测试基准保留为既有结果，本轮拟合和评估使用训练期交叉验证以及另一期数据。

跨期评估先使用完整的原训练集合拟合模型，再预测 `FFF/2013J`。该期原始注册记录 {audit["n_registered"]:,} 条，剔除与 `FFF/2014J` 全部注册名单重叠的 {audit["n_overlap_excluded"]:,} 人及日期信息不满足筛选的 {audit["n_invalid_dates_excluded"]:,} 人，剩 {audit["n_eligible"]:,} 人通过资格筛选。`2013J` 按自己的 TMA 日历分类，截止日为开课相对日 {transfer_days}，对应第 {transfer_weeks} 周。跨期模型及设定在用 `2013J` 作评价前固定。

训练期交叉验证合计 {int(cv_base.n_students):,} 名有预测起点的学生、{int(cv_base.n_samples):,} 个起点，实际退课标签比例 {cv_base.observed_rate:.4%}。跨期留出包含 {int(transfer_base.n_students):,} 名有预测起点的学生、{int(transfer_base.n_samples):,} 个起点，其中 {int(transfer_base.n_positive):,} 个起点的预测窗口内发生正式退课，实际比例 {transfer_base.observed_rate:.4%}。同一学生的多个窗口可以重叠。

## 结果

Brier 分数为概率预测的均方误差，越低越好。主指标按预测起点计。学生等权版本先对每位学生的起点取平均，再对学生取平均。

### 2014J 训练期分组交叉验证

| 模型 | 平均预测风险 | Brier | 学生等权 Brier | 相对 A 差值 | 各折低于 A |
|---|---:|---:|---:|---:|---:|
{tables["cv"]}

按合并折外起点计，Brier 点估计最低的是 **{_winning_models(cv)}**。{_deadline_comparison(cv)}。第 {early_week} 周指标来自这期的早期探索，因此此处交叉验证也反映这项已选模型设定在原训练学生中的表现。

### 2013J 跨期留出评估

| 模型 | 平均预测风险 | Brier | 学生等权 Brier | 相对 A 差值 | 差值 95% 区间 |
|---|---:|---:|---:|---:|---:|
{tables["transfer"]}

跨期留出 Brier 点估计最低的是 **{_winning_models(transfer)}**。预先指定的主要对比为周次模型减 A，Brier 差为 **{primary.delta_brier:+.8f}**，95% 区间 **{_interval_text(primary)}**。

{_direct_transfer_contrast(out)}

{_external_baseline_result(transfer)}

区间只为跨期留出样本计算。两个已拟合模型保持固定，按留出学生配对重抽样 {protocol["bootstrap_reps"]:,} 次，保留同一学生的全部预测窗口。区间对应这次留出样本的预测差异。

![四个模型相对 A 的 Brier 差值](model_comparison.png)

{_early_week_comparison(weekly, early_week, horizon)}

![2013J 留出集的逐周实际与预测退课风险](weekly_transfer_risk.png)

## 跨期拟合使用的退课方程系数

以下系数来自拟合在 `2014J` 原训练集合上的模型，尺度为单步正式退课的对数优势。

| 模型 | 项 | 估计系数 |
|---|---|---:|
{_format_coefficient_rows(coefficients)}

## 解释范围

用较晚的 `2014J` 训练数据评估较早的 `2013J`，这里衡量的是同一模块不同开课期之间的回顾性迁移。两期各自使用其课程日历。课程周次、平台使用与正式退课的关系均按预测关联理解。固定模型的重抽样区间覆盖本次跨期留出学生的抽样波动，其他开课期的效果仍需单独检验。
"""
    (out / "B_优化报告.md").write_text(report, encoding="utf-8")


def make_report(out, metrics, weekly, fold_metrics, audit, coefficients, protocol):
    """Save the report and render figures from the evaluated results."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    summary = metrics.set_index(["evaluation", "model_id"])
    _write_report(out, summary, weekly, fold_metrics, audit, coefficients, protocol)
    with plt.rc_context(
        {
            "font.family": _chart_font(),
            "font.size": 10.5,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.unicode_minus": False,
        }
    ):
        _comparison_plot(out, summary)
        _transfer_plot(out, weekly, audit, protocol["horizon_weeks"])
