"""Summarize the chronological multi-presentation experiment."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import ticker
import numpy as np


MODELS = ("A_MULTI", "TIME_MULTI", "A_FFF_HIST", "TIME_FFF_HIST")
INK = "#203244"
GRID = "#DCE5EB"
TEAL = "#0B7C76"
BLUE = "#336184"
ORANGE = "#B7542A"


from ..plotting import chinese_font as _font


def _plot_style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color(GRID)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=0.8)


def _save(fig, output, name):
    fig.savefig(output / name, dpi=190, facecolor="white")
    plt.close(fig)


def _final_figure(output, wide):
    modules = [module for module in sorted(wide.index) if module != "FFF"]
    if "FFF" in wide.index:
        modules.append("FFF")
    wide = wide.loc[modules]
    labels = [f"{module}（既有分析）" if module == "FFF" else module for module in modules]
    y = np.arange(len(modules))
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(11.8, 4.5), layout="constrained")
    comparisons = [
        (
            "加入周次后的误差变化",
            [
                ("TIME_MULTI", "A_MULTI", "多模块训练", TEAL),
                ("TIME_FFF_HIST", "A_FFF_HIST", "仅 FFF 历史训练", ORANGE),
            ],
        ),
        (
            "扩大训练范围后的误差变化",
            [
                ("A_MULTI", "A_FFF_HIST", "齐次模型", BLUE),
                ("TIME_MULTI", "TIME_FFF_HIST", "周次模型", TEAL),
            ],
        ),
    ]
    for ax, (title, specifications) in zip(axes, comparisons):
        ax.axvline(0, color="#8998A4", linestyle="--", linewidth=1, zorder=1)
        if "FFF" in modules:
            row = modules.index("FFF")
            ax.axhspan(row - 0.43, row + 0.43, color="#F1EEE8", zorder=0)
        for offset, (model, baseline, label, color) in zip([-0.15, 0.15], specifications):
            delta = 1000 * (wide[model] - wide[baseline])
            ax.scatter(delta, y + offset, s=37, color=color, label=label, zorder=3)
        ax.set_title(title, fontsize=12, weight="bold")
        ax.set_yticks(y, labels)
        ax.set_ylim(len(modules) - 0.48, -0.48)
        ax.xaxis.set_major_locator(ticker.MaxNLocator(6))
        ax.tick_params(axis="y", length=0)
        ax.margins(x=0.13)
        ax.legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.15), ncols=2, frameon=False, fontsize=9
        )
        _plot_style(ax)
    fig.suptitle("2014J 各模块的预测误差差值", fontsize=16, weight="bold")
    fig.supxlabel("Brier 差值（以 0.001 为单位）。负值表示误差下降。", fontsize=10)
    _save(fig, output, "多批次_分模块结果.png")


def _validation_figure(output, validation, selected):
    rows = validation.sort_values("macro_brier", kind="stable")
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(8.5, max(3.0, 1.65 + 0.45 * len(rows))), layout="constrained")
    colors = [
        TEAL if code == selected else ORANGE if code == "A_VALID" else BLUE
        for code in rows.candidate_id
    ]
    ax.scatter(rows.macro_brier, y, color=colors, s=50, zorder=3)
    ax.set_yticks(
        y, ["A_VALID（齐次参照）" if code == "A_VALID" else code for code in rows.candidate_id]
    )
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(6))
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.6f"))
    ax.set_xlabel("验证批次宏平均 Brier（越低越好）")
    _plot_style(ax)
    fig.suptitle(f"时间验证候选规格 · 选定 {selected}", fontsize=15, weight="bold")
    _save(fig, output, "多批次_验证选模.png")


def _direction(point, interval):
    low, high = interval
    if high < 0:
        return "差值区间低于 0，支持周次模型在这组最终批次中降低误差。"
    if low > 0:
        return "差值区间高于 0，支持周次模型在这组最终批次中增加误差。"
    direction = "较低" if point < 0 else "较高" if point > 0 else "相同"
    return f"周次模型的点估计{direction}，差值区间包含 0，本次评估无法确认误差有差异。"


def _metric_table(wide):
    lines = [
        "| 最终模块 | `A_MULTI` | `TIME_MULTI` | `A_FFF_HIST` | `TIME_FFF_HIST` | 多模块周次减齐次 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for module in sorted(wide.index, key=lambda item: (item == "FFF", item)):
        row = wide.loc[module]
        label = "FFF（既有分析）" if module == "FFF" else module
        values = " | ".join(f"{row[model]:.8f}" for model in MODELS)
        delta = row.TIME_MULTI - row.A_MULTI
        lines.append(f"| {label} | {values} | {delta:+.8f} |")
    return "\n".join(lines)


def _validation_table(validation, selected):
    lines = ["| 候选规格 | 宏平均 Brier |", "|---|---:|"]
    for row in validation.sort_values("macro_brier", kind="stable").itertuples(index=False):
        label = (
            f"**`{row.candidate_id}`**" if row.candidate_id == selected else f"`{row.candidate_id}`"
        )
        lines.append(f"| {label} | {row.macro_brier:.8f} |")
    return "\n".join(lines)


def _fff_note(weekly, horizon):
    if weekly is None or weekly.empty:
        return ""
    rows = weekly.loc[weekly.code_module.eq("FFF") & weekly.prediction_week.eq(1)].set_index(
        "model_id"
    )
    if not set(MODELS).issubset(rows.index):
        return ""
    base, model = rows.loc["A_MULTI"], rows.loc["TIME_MULTI"]
    return (
        f"作为延续性检查，FFF 第 1 周末的 {int(base.n_samples):,} 个起点中，随后 {horizon} 周的"
        f"实际退课比例为 {base.observed_rate:.2%}。多模块齐次和周次模型的平均预测分别为 "
        f"{base.mean_predicted_risk:.2%} 与 {model.mean_predicted_risk:.2%}。"
        "这个模块的 2014J 开课批次此前已用于项目分析，在表图中单列。"
    )


def write_report(output, validation, metrics, summary, weekly, protocol, metadata):
    """Write report text and static figures from the finalized experiment outputs."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    selected = summary["selected_candidate"]
    wide = metrics.pivot(index="code_module", columns="model_id", values="brier_score")
    macro = summary["primary_macro_scores"]
    delta = summary["primary_macro_delta"]
    interval = summary["primary_macro_ci"]
    horizon = protocol["horizon_weeks"]
    initial_waves = "、".join(protocol["selection_train_waves"])
    final_train_waves = "、".join(protocol["final_training_waves"])
    validation_period = protocol["selection_wave"]
    final_period = protocol["final_wave"]
    cap = "、".join(
        f"{wave} 只用到目标第 {week} 周"
        for wave, week in protocol["selection_calendar_cap"].items()
    )
    validation_scores = validation.set_index("candidate_id").macro_brier
    validation_delta = validation_scores.loc[selected] - validation_scores.loc["A_VALID"]
    validation_direction = (
        "更低" if validation_delta < 0 else "更高" if validation_delta > 0 else "相同"
    )
    total_student_weeks = int(metrics.loc[metrics.model_id.eq("A_MULTI"), "n_samples"].sum())
    report = f"""# 学生退课风险的多批次时间评估

## 最终批次的主比较

在 {summary["primary_n_cohorts"]} 个主评估模块上，多模块齐次模型 `A_MULTI` 的宏平均 Brier 为 **{macro["A_MULTI"]:.8f}**，多模块周次模型 `TIME_MULTI` 为 **{macro["TIME_MULTI"]:.8f}**。配对差值为 **{delta:+.8f}**，95% 区间 **[{interval[0]:+.8f}, {interval[1]:+.8f}]**。{_direction(delta, interval)}周次模型在 **{summary["primary_n_improved"]}/{summary["primary_n_cohorts"]}** 个模块的点估计较低。此前已用于项目分析的 FFF 作为延续性检查，单列于结果表和图。

## 时间划分与选模

候选模型用 `{initial_waves}` 训练，在 `{validation_period}` 的 {summary["n_validation_cohorts"]} 个模块开课批次比较。选模时，{cap}，以确保 2013 年 10 月开课的数据前缀在 2014 年 2 月验证期开始前可以取得。选定规格后，用 `{final_train_waves}` 的 {summary["n_train_cohorts"]} 个历史批次重拟合，使用第 {protocol["week_min"]} 至 {protocol["week_max"]} 周窗口。`{final_period}` 的 {summary["n_final_cohorts"]} 个批次用于最终评估。

同一开课波次内保留学生在不同模块的注册。若学生 ID 出现在更早波次的完整原始名单中，当前波次的全部相关注册排除。每个起点取尚在读学生的周末状态，结局是随后 {horizon} 周内正式退课。周状态分为无访问 `00`、有访问 `Active` 和正式退课 `Withdrawn`。

在收缩权重非零的候选规格中，使用验证批次等权的宏平均 Brier 选出 **`{selected}`**。它的验证 Brier 比同一训练数据的齐次参照 `A_VALID` **{validation_direction}**，差值为 **{validation_delta:+.8f}**。最终批次没有参与规格选择或概率校准。

{_validation_table(validation, selected)}

![历史批次候选规格的验证表现](多批次_验证选模.png)

## 四个模型的对照

| 模型 | 历史训练范围 | 转移设定 |
|---|---|---|
| `A_MULTI` | 多模块历史开课批次 | 齐次 |
| `TIME_MULTI` | 与 `A_MULTI` 相同 | 按选定的周次规格建模 |
| `A_FFF_HIST` | 仅 FFF 的历史开课批次 | 齐次 |
| `TIME_FFF_HIST` | 与 `A_FFF_HIST` 相同 | 使用同一选定的周次规格 |

训练为每个模块开课批次分配相同的总权重，齐次与周次模型共享该权重。周次模型用当前访问状态和相对课程进度（目标周 × 7 / 官方课程天数）估计单步退课概率。分段线性候选额外加入位于 25%、50%、75% 的折点。候选 ID 中的末尾数字是逻辑回归风险的混合权重，其余权重给同一训练数据的齐次退课概率。留在课程内的转移使用按访问状态汇总的条件比例，按时间顺序相乘得到累计退课风险。

用 `TIME_MULTI − A_MULTI` 对照相同历史样本上的周次信息。用同设定的多模块模型减 FFF 历史模型考察扩大训练范围后的变化，其中也包含样本量和构成的影响。FFF 历史齐次和周次模型在主评估模块的宏平均 Brier 分别为 **{macro["A_FFF_HIST"]:.8f}** 和 **{macro["TIME_FFF_HIST"]:.8f}**。

补充比较中，15 批次周次模型减仅用 3 个 FFF 历史批次训练的同规格模型，Brier 差为 **{summary["supplementary_breadth_delta"]:+.8f}**，95% 配对区间为 **[{summary["supplementary_breadth_ci"][0]:+.8f}, {summary["supplementary_breadth_ci"][1]:+.8f}]**。两种模型使用同一选定规格，历史训练覆盖面和组成同时改变。这项比较与预定的同训练数据主对照分别解读。

## 最终批次分模块结果

各模型对同一模块用相同的预测起点和实际标签。全部最终批次合计 {total_student_weeks:,} 个学生周起点。表内 Brier 以模块内的预测起点等权计算，主结果再对模块等权平均。

{_metric_table(wide)}

![各模块的周次信息和训练范围对照](多批次_分模块结果.png)

{_fff_note(weekly, horizon)}

## 解释范围

这是一项按开课时间划分的回顾性评估，最终批次是已知模块的新开课期。日期和结局资格审核采用事后汇总记录。按学生 ID 在主评估模块间联合配对重抽样 {protocol["bootstrap_reps"]:,} 次，保留学生跨模块的注册和全部预测窗口。差值区间反映固定模型和固定模块集合内的学生抽样波动。主评估覆盖的模块有限，推广到其他课程及实际部署的表现仍需检验。
"""
    (output / "多批次评估报告.md").write_text(report, encoding="utf-8")
    with plt.rc_context(
        {
            "font.family": _font(),
            "font.size": 10.5,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.unicode_minus": False,
        }
    ):
        _validation_figure(output, validation, selected)
        _final_figure(output, wide)
