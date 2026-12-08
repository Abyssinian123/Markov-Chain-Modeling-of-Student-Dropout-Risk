"""Render the locked cross-presentation comparison for a course report."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import ticker
import numpy as np


MODELS = (
    "A_SINGLE",
    "B_DEADLINE_SINGLE",
    "B_TIME_SINGLE",
    "TIME_LINEAR_SINGLE",
    "A_POOL",
    "TIME_POOL_SPIKE",
    "TIME_POOL",
    "TIME_PHASE_POOL",
    "A_ACCESS_POOL",
    "TIME_ACCESS_POOL",
)
MAIN_CONTRAST = ("TIME_POOL", "A_POOL")
ACCESS_CONTRAST = ("TIME_ACCESS_POOL", "A_ACCESS_POOL")
CONTRAST_LABELS = {
    MAIN_CONTRAST: "主对比（共同训练数据）",
    ("TIME_LINEAR_SINGLE", "B_TIME_SINGLE"): "去第 2 周项（单期训练）",
    ("TIME_POOL", "TIME_POOL_SPIKE"): "去第 2 周项（合并训练）",
    ("TIME_POOL_SPIKE", "B_TIME_SINGLE"): "合并训练（含第 2 周项）",
    ("TIME_POOL", "TIME_LINEAR_SINGLE"): "合并训练（无第 2 周项）",
    ("TIME_POOL", "B_TIME_SINGLE"): "两项调整合计",
    ("TIME_PHASE_POOL", "TIME_POOL"): "加截止周指标",
    ACCESS_CONTRAST: "仅用访问状态的敏感性分析",
}
PLOTTED_CONTRASTS = tuple(CONTRAST_LABELS)
INK = "#213548"
BLUE = "#296486"
DEEP_TEAL = "#087A74"
ORANGE = "#B74F25"
PURPLE = "#684282"
GRID = "#DDE5EB"


from ..plotting import chinese_font as _font


def _save(fig, output, name):
    fig.savefig(output / name, dpi=190, facecolor="white")
    plt.close(fig)


def _style(ax, axis):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color(GRID)
    ax.set_axisbelow(True)
    ax.grid(axis=axis, linewidth=0.8, color=GRID)


def _draw_contrasts(output, paired, periods):
    fig, axes = plt.subplots(
        1, 2, figsize=(11.6, 5.25), sharex=True, sharey=True, layout="constrained"
    )
    for ax, period, label in zip(axes, periods, ["主检验", "辅助检验"]):
        ax.axvline(0, color="#83929E", linestyle="--", linewidth=1.05, zorder=1)
        for index, key in enumerate(PLOTTED_CONTRASTS):
            row = paired.loc[(period, *key)]
            point, lo, hi = 1000 * np.array([row.delta_brier, row.ci_low, row.ci_high])
            color = (
                DEEP_TEAL if key == MAIN_CONTRAST else PURPLE if key == ACCESS_CONTRAST else BLUE
            )
            ax.hlines(index, lo, hi, color=color, linewidth=1.8, zorder=2)
            ax.vlines([lo, hi], index - 0.065, index + 0.065, color=color, linewidth=1.1)
            ax.scatter(point, index, s=35, color=color, zorder=3)
        ax.set_title(f"FFF/{period} · {label}", fontsize=13, weight="bold")
        ax.set_yticks(
            range(len(PLOTTED_CONTRASTS)), [CONTRAST_LABELS[key] for key in PLOTTED_CONTRASTS]
        )
        ax.set_ylim(len(PLOTTED_CONTRASTS) - 0.5, -0.5)
        ax.tick_params(axis="y", length=0)
        ax.xaxis.set_major_locator(ticker.MaxNLocator(6))
        _style(ax, "x")
    fig.suptitle("跨批次预测误差的配对比较", fontsize=16, weight="bold")
    fig.supxlabel(
        "Brier 差值（以 0.001 为单位）。负值对应误差下降，误差线为 95% 区间。", fontsize=10
    )
    _save(fig, output, "跨批次_Brier对比.png")


def _draw_weekly(output, weekly, periods, horizon):
    fig, axes = plt.subplots(
        1, 2, figsize=(11.6, 4.5), sharex=True, sharey=True, layout="constrained"
    )
    traces = [
        ("B_TIME_SINGLE", "旧周次模型", ORANGE, ":"),
        ("A_POOL", "同数据齐次基线", BLUE, "--"),
        ("TIME_POOL", "合并训练周次模型", DEEP_TEAL, "-"),
    ]
    for ax, period in zip(axes, periods):
        rows = weekly.loc[weekly.presentation.eq(period)].sort_values("prediction_week")
        observed = rows.loc[rows.model_id.eq("TIME_POOL")]
        ax.plot(
            observed.prediction_week,
            observed.observed_rate,
            color=INK,
            label="实际退课",
            marker="o",
            markersize=3.3,
            linewidth=1.7,
        )
        for model, label, color, style in traces:
            series = rows.loc[rows.model_id.eq(model)]
            ax.plot(
                series.prediction_week,
                series.mean_predicted_risk,
                color=color,
                linestyle=style,
                label=label,
                linewidth=1.9,
            )
        weeks = observed.prediction_week.to_numpy()
        ax.set_xticks(weeks[::4])
        ax.set_xlim(weeks.min() - 0.35, weeks.max() + 0.35)
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(ticker.PercentFormatter(1))
        ax.yaxis.set_major_locator(ticker.MaxNLocator(6))
        ax.set_title(f"FFF/{period}", fontsize=12, weight="bold")
        _style(ax, "y")
    axes[0].set_ylabel(f"未来 {horizon} 周内退课比例")
    axes[1].legend(loc="upper right", ncols=2, frameon=True, edgecolor=GRID, fontsize=8.5)
    fig.suptitle("从每周周末出发的实际与预测退课风险", fontsize=16, weight="bold")
    fig.supxlabel("预测起始周", fontsize=10)
    _save(fig, output, "跨批次_逐周风险.png")


def _estimate(row):
    return f"{row.delta_brier:+.8f}，95% 区间 [{row.ci_low:+.8f}, {row.ci_high:+.8f}]"


def _direction(row):
    if row.ci_high < 0:
        return "区间低于 0，支持在该批次降低预测误差"
    if row.ci_low > 0:
        return "区间高于 0，支持在该批次增加预测误差"
    if row.delta_brier < 0:
        estimate = "点估计较低"
    elif row.delta_brier > 0:
        estimate = "点估计较高"
    else:
        estimate = "点估计相同"
    return f"{estimate}，区间包含 0，这次数据对误差差异的证据不足"


def _headline(paired, primary, secondary):
    primary_delta = paired.loc[(primary, *MAIN_CONTRAST)]
    secondary_delta = paired.loc[(secondary, *MAIN_CONTRAST)]
    sensitivity = paired.loc[(secondary, *ACCESS_CONTRAST)]
    phase_delta = paired.loc[(primary, "TIME_PHASE_POOL", "TIME_POOL")]
    phase_secondary = paired.loc[(secondary, "TIME_PHASE_POOL", "TIME_POOL")]
    drop_delta = paired.loc[(primary, "TIME_POOL", "TIME_POOL_SPIKE")]
    pool_delta = paired.loc[(primary, "TIME_POOL", "TIME_LINEAR_SINGLE")]
    old_primary = paired.loc[(primary, "TIME_POOL", "B_TIME_SINGLE")]
    old_secondary = paired.loc[(secondary, "TIME_POOL", "B_TIME_SINGLE")]
    return "\n\n".join(
        [
            f"主要比较是 `FFF/{primary}` 上 `TIME_POOL` 减同训练数据的 `A_POOL`。"
            f"Brier 差为 **{_estimate(primary_delta)}**。{_direction(primary_delta)}。",
            f"辅助批次 `FFF/{secondary}` 的同一比较为 **{_estimate(secondary_delta)}**。"
            f"{_direction(secondary_delta)}。改用三状态访问口径时，"
            f"`TIME_ACCESS_POOL` 减 `A_ACCESS_POOL` 为 **{_estimate(sensitivity)}**。"
            f"{_direction(sensitivity)}。",
            f"与旧的单期周次模型 `B_TIME_SINGLE` 比较，合并并移除第 2 周项后，"
            f"`{primary}` 的 Brier 差为 **{_estimate(old_primary)}**，"
            f"`{secondary}` 为 **{_estimate(old_secondary)}**。两项比较刻画整项改动的效果，"
            "同训练数据比较用于判断周次效应的增量。",
            f"在 `{primary}`，仅去掉合并模型的第 2 周指标时，差值为 "
            f"**{_estimate(drop_delta)}**。在两者都已去掉该指标的条件下，"
            f"合并训练相对单期训练的差值为 **{_estimate(pool_delta)}**。"
            f"给合并周次模型补上已知的作业截止信息后，`{primary}` 的差值为 **{_estimate(phase_delta)}**，"
            f"`{secondary}` 的差值为 **{_estimate(phase_secondary)}**。",
        ]
    )


def _cohort_table(metrics, audits, periods):
    lines = [
        "| 批次 | 登记 | 排除重叠 | 排除日期异常 | 合格 | 有预测起点 | 起点数 | 实际退课比例 | 最后计划周 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for period in periods:
        audit = audits[period]
        row = metrics.loc[(period, "TIME_POOL")]
        lines.append(
            f"| {period} | {audit['n_registered']:,} | {audit['n_overlap_excluded']:,} | "
            f"{audit['n_bad_dates_excluded']:,} | {audit['n_eligible']:,} | {int(row.n_students):,} | "
            f"{int(row.n_samples):,} | {row.observed_rate:.3%} | {audit['last_planned_week']} |"
        )
    return "\n".join(lines)


def _metrics_table(metrics, periods):
    lines = [
        "| 模型 | 主批次 Brier | 主批次学生等权 | 辅助批次 Brier | 辅助批次学生等权 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in MODELS:
        main, extra = (metrics.loc[(period, name)] for period in periods)
        lines.append(
            f"| `{name}` | {main.brier_score:.8f} | {main.student_weighted_brier:.8f} | "
            f"{extra.brier_score:.8f} | {extra.student_weighted_brier:.8f} |"
        )
    return "\n".join(lines)


def _early_table(weekly, periods):
    lines = [
        "| 批次 | 第 1 周末起点数 | 实际 | 旧周次模型 | 同数据齐次基线 | 合并周次模型 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for period in periods:
        rows = weekly.loc[weekly.presentation.eq(period) & weekly.prediction_week.eq(1)].set_index(
            "model_id"
        )
        current = rows.loc["TIME_POOL"]
        lines.append(
            f"| {period} | {int(current.n_samples):,} | {current.observed_rate:.2%} | "
            f"{rows.loc['B_TIME_SINGLE', 'mean_predicted_risk']:.2%} | "
            f"{rows.loc['A_POOL', 'mean_predicted_risk']:.2%} | {current.mean_predicted_risk:.2%} |"
        )
    return "\n".join(lines)


def write_report(output, metrics, comparisons, weekly, audits, protocol):
    """Summarize the computed contrasts without changing any fitted model."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    main, extra = protocol["primary_holdout"], protocol["secondary_holdout"]
    periods = (main, extra)
    metrics = metrics.set_index(["presentation", "model_id"])
    paired = comparisons.set_index(["presentation", "model_id", "reference_model"])
    horizon = protocol["horizon_weeks"]
    short_plan = audits[extra]["last_planned_week"]
    days = {period: "、".join(map(str, audits[period]["deadline_weeks"])) for period in periods}
    source = protocol["source_presentation"]
    added = protocol["pooled_additional_presentation"]
    source_count = audits[source].get("n_training_students")
    count_text = f"（{source_count:,} 名训练学生）" if source_count is not None else ""
    report = f"""# 学生退课风险的跨批次检验

## 同数据比较的结论

{_headline(paired, main, extra)}

## 如何检验

本次预测以第 {protocol["prediction_week_min"]} 至 {protocol["prediction_week_max"]} 周末中已注册且尚未退课的学生为起点，预测随后 {horizon} 周内的正式退课。训练使用 `{source}` 的原 A 训练集合{count_text}，合并方案再加入与 `{source}` 注册名单无重叠的 `{added}` 合格转移。合并后每条转移权重相同。模型及对比于留出批次评分前锁定。模型应用到新批次时没有重新拟合、调参或校准。

| 训练范围 | 保留第 2 目标周指标 | 去掉第 2 目标周指标 |
|---|---|---|
| `{source}` 单期 | `B_TIME_SINGLE` | `TIME_LINEAR_SINGLE` |
| `{source}` 与 `{added}` 合并 | `TIME_POOL_SPIKE` | `TIME_POOL` |

第 2 周指标来自 `{source}` 以往出现的集中退课。去掉它只移除这个特征，仍保留第 2 周的合法训练转移和第 1 周末预测起点。两个轴分别检查取消单周指标和加入另一批训练数据。合并的比较也包含数据量和批次构成的变化。新周次模型用当前状态和连续周次估计单步退课概率，按训练合并数据中未退课的条件转移比例分配剩余概率，再用各目标周矩阵的乘积得到累计风险。

`A_SINGLE` 和 `B_DEADLINE_SINGLE` 为原单期齐次及作业截止分段模型。`A_POOL` 和 `TIME_POOL` 使用同一批训练转移。`TIME_PHASE_POOL` 在合并周次模型中再加入目标周是否接近作业截止。访问敏感性分析把 `0E/EE/AE` 合并为 `Active`，在 `00`、`Active`、`Withdrawn` 三状态下分别拟合齐次与周次模型。

## 留出批次与状态口径

{_cohort_table(metrics, audits, periods)}

两个留出批次都排除了两期训练来源的完整注册名单。辅助批次另排除主批次完整注册名单中的学生，使两次留出同时与训练和彼此隔离。`{main}` 的 TMA 截止周为 {days[main]}，`{extra}` 为 {days[extra]}，各模型按对应批次事先可知的日历确定截止阶段。

`{extra}` 资源计划只排到第 {short_plan} 周。此后 VLE 访问只能按非计划活动计入，五状态的 `EE/AE` 因此无法与其他批次作同等解释。三状态结果用作这一测量差异的敏感性分析。

## 误差与早期预测

{_metrics_table(metrics, periods)}

Brier 是预测概率的均方误差，越低越好。主比较对每个学生周起点等权。学生等权版本先在学生内部平均。同一学生的预测窗口会重叠，因此差值区间按学生成组配对重抽样 {protocol["bootstrap_reps"]:,} 次，所有模型保持固定。区间描述各留出批次中的学生抽样波动。

![跨批次配对 Brier 差值](跨批次_Brier对比.png)

第 1 周末预测可诊断旧模型的硬编码第 2 周指标是否在新批次重现其原有作用。

{_early_table(weekly, periods)}

![留出批次逐周实际与预测退课风险](跨批次_逐周风险.png)

这是同课程不同开课批次上的回顾性迁移检验。训练和留出并非严格按开课时间先后排列。结果支持在这两个已观察批次上的比较，实际部署效果仍需按时间顺序在新批次验证。
"""
    (output / "跨批次检验报告.md").write_text(report, encoding="utf-8")
    with plt.rc_context(
        {
            "font.family": _font(),
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.unicode_minus": False,
        }
    ):
        _draw_contrasts(output, paired, periods)
        _draw_weekly(output, weekly, periods, horizon)
