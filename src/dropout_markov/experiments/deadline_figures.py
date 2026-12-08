"""Visualize the deadline-phase transition model and held-out evaluation."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import ticker
from matplotlib.lines import Line2D
import numpy as np


STATES = ["00", "0E", "EE", "AE", "Withdrawn"]
PHASES = ["deadline", "ordinary"]
PHASE_COLORS = {"deadline": "#B44E16", "ordinary": "#267891"}
INK = "#203244"
GRID = "#D9E2E9"


from ..plotting import chinese_font as _chinese_font


def _polish_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color(GRID)
    ax.set_axisbelow(True)


def _save(fig, output_dir, filename):
    fig.savefig(
        output_dir / filename, dpi=200, facecolor="white", bbox_inches="tight", pad_inches=0.14
    )
    plt.close(fig)


def _heatmaps(probabilities, output_dir, zh):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.9), layout="constrained")
    phase_names = ["截止附近", "普通周"] if zh else ["Near deadline", "Ordinary weeks"]
    state_labels = [*STATES[:-1], "退课"] if zh else STATES
    for ax, phase, title in zip(axes, PHASES, phase_names):
        matrix = probabilities[phase].loc[STATES, STATES].to_numpy()
        image = ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues")
        ax.set_title(title, pad=12, color=PHASE_COLORS[phase], weight="bold")
        ax.set_xticks(range(len(STATES)), state_labels)
        ax.set_yticks(range(len(STATES)), state_labels)
        ax.set_xlabel("下一周状态" if zh else "Next-week state")
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        for row, column in np.ndindex(matrix.shape):
            value = matrix[row, column]
            ax.text(
                column,
                row,
                f"{value:.1%}",
                ha="center",
                va="center",
                color="white" if value >= 0.55 else INK,
                fontsize=9.5,
            )
    axes[0].set_ylabel("当前周状态" if zh else "Current-week state")
    fig.suptitle(
        "方案 B 的两阶段一周转移矩阵" if zh else "Model B one-week transition matrices",
        fontsize=16,
        weight="bold",
    )
    colorbar = fig.colorbar(
        image,
        ax=axes,
        shrink=0.75,
        pad=0.025,
        ticks=np.linspace(0, 1, 6),
        format=ticker.PercentFormatter(1),
    )
    colorbar.outline.set_visible(False)
    _save(fig, output_dir, "phase_matrix_heatmaps.png")


def _key_transitions(key_transitions, output_dir, zh):
    active = STATES[1:-1]
    events = [
        ("00", "restore_activity", "00 → 恢复活动" if zh else "00 → Any activity"),
        *[
            (state, "withdraw", f"{state} → {'退课' if zh else 'Withdrawn'}")
            for state in STATES[:-1]
        ],
        *[(state, "to_inactive", f"{state} → 00") for state in active],
    ]
    labels = key_transitions.set_index(["phase", "state_from", "event"])
    fig, ax = plt.subplots(figsize=(10.7, 6.2), layout="constrained")
    y = np.arange(len(events))
    phase_names = ["截止附近", "普通周"] if zh else ["Near deadline", "Ordinary weeks"]
    for phase, phase_name, offset in zip(PHASES, phase_names, [-0.17, 0.17]):
        rows = labels.loc[[(phase, state, event) for state, event, _ in events]]
        color = PHASE_COLORS[phase]
        ax.barh(y + offset, rows.probability, 0.28, color=color, label=phase_name)
        for position, amount, denominator in zip(y + offset, rows.probability, rows.n_origin):
            qualifier = ""
            if denominator == 0:
                qualifier = "，沿用 A" if zh else ", from A"
            ax.text(
                amount + 0.012,
                position,
                f"{amount:.1%} (n={denominator:,}{qualifier})",
                va="center",
                fontsize=9.25,
                color=color,
            )
    max_probability = key_transitions.probability.max()
    x_max = max(0.30, max_probability + 0.27)
    tick_step = 0.1 if x_max < 0.65 else 0.2
    ax.set_xlim(0, x_max)
    ax.set_xticks(np.arange(0, min(1, x_max) + 0.001, tick_step))
    ax.xaxis.set_major_formatter(ticker.PercentFormatter(1))
    ax.set_yticks(y, [label for _, _, label in events])
    ax.invert_yaxis()
    for separator in (0.5, 4.5):
        ax.axhline(separator, color=GRID, lw=0.8)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.set_xlabel(
        "估计转移概率   ·   n 为该阶段起始状态的训练转移次数"
        if zh
        else "Estimated probability  ·  n = training transitions from the origin state"
    )
    fig.suptitle(
        "两阶段的关键转移概率" if zh else "Key transitions by course phase",
        fontsize=16,
        weight="bold",
    )
    ax.legend(loc="lower right", frameon=True, framealpha=1, edgecolor=GRID)
    _polish_axes(ax)
    ax.spines["left"].set_visible(False)
    _save(fig, output_dir, "key_transitions.png")


def _weekly_risk(by_week, deadlines, output_dir, zh):
    data = by_week.sort_values("prediction_week")
    weeks = data.prediction_week
    fig, ax = plt.subplots(figsize=(11.5, 4.85), layout="constrained")
    labels = ["实际退课率", "方案 A", "方案 B"] if zh else ["Observed", "Model A", "Model B"]
    series = [
        ("observed_rate", INK, "-", "o"),
        ("mean_predicted_A", "#267891", "--", None),
        ("mean_predicted_B", "#B44E16", "-", None),
    ]
    for (field, color, linestyle, marker), label in zip(series, labels):
        ax.plot(
            weeks,
            data[field],
            color=color,
            lw=2.0,
            linestyle=linestyle,
            marker=marker,
            markersize=4,
            label=label,
        )
    deadline_color = "#788492"
    handles, _ = ax.get_legend_handles_labels()
    visible_deadlines = [week for week in deadlines if weeks.min() <= week <= weeks.max()]
    for week in visible_deadlines:
        ax.axvline(week, color=deadline_color, linestyle=":", lw=1.2, zorder=1)
    if visible_deadlines:
        handles.append(
            Line2D(
                [],
                [],
                color=deadline_color,
                linestyle=":",
                lw=1.2,
                label="TMA 截止周" if zh else "TMA deadline week",
            )
        )
    ax.set_xlim(weeks.min() - 0.35, weeks.max() + 0.35)
    ax.set_xticks(weeks)
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_formatter(ticker.PercentFormatter(1, decimals=None))
    ax.yaxis.set_major_locator(ticker.MaxNLocator(6))
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_xlabel("预测起始周" if zh else "Prediction origin week")
    ax.set_ylabel("预测窗口内退课比例" if zh else "Withdrawal proportion in the prediction window")
    fig.suptitle(
        "留出集逐周退课风险" if zh else "Weekly withdrawal risk in the held-out students",
        fontsize=16,
        weight="bold",
    )
    ax.legend(
        handles=handles, loc="upper right", ncols=2, frameon=True, framealpha=1, edgecolor=GRID
    )
    _polish_axes(ax)
    _save(fig, output_dir, "weekly_risk.png")


def make_figures(probabilities, key_transitions, by_week, deadlines, output_dir):
    """Save the three report figures to the given directory."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    font = _chinese_font()
    with plt.rc_context(
        {
            "font.family": font or "DejaVu Sans",
            "font.size": 10.5,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.unicode_minus": False,
        }
    ):
        _heatmaps(probabilities, output_dir, bool(font))
        _key_transitions(key_transitions, output_dir, bool(font))
        _weekly_risk(by_week, deadlines, output_dir, bool(font))
