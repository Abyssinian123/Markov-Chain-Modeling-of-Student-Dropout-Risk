"""Figures for the C_INACTIVITY extension (mirrors A's src/figures.py style)."""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


def export(fig, path):
    fig.savefig(str(path) + ".png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_figures(p, recovery, subgroup, out):
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "svg.fonttype": "none",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    # 1) next-week outcome by inactivity duration (the key result)
    fig, ax = plt.subplots(figsize=(8.2, 5))
    x = np.arange(3)
    width = 0.26
    labels = ["00_1", "00_2", "00_3plus"]
    ax.bar(
        x - width,
        recovery["recovery_probability"],
        width,
        label="Recovery (→ 0E/EE/AE)",
        color="#386f9e",
    )
    ax.bar(
        x,
        recovery["stay_inactive_probability"],
        width,
        label="Stay inactive (→ next 00_*)",
        color="#d49b49",
    )
    ax.bar(
        x + width,
        recovery["withdrawal_probability"],
        width,
        label="Formal withdrawal",
        color="#a4453c",
    )
    for i, s in enumerate(labels):
        for off, col in [
            (-1, "recovery_probability"),
            (0, "stay_inactive_probability"),
            (1, "withdrawal_probability"),
        ]:
            v = recovery.loc[recovery.state_from.eq(s), col].iloc[0]
            ax.text(
                i + off * width,
                v + 0.015,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=9,
                color="#333333",
            )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Next-week probability")
    ax.set_xlabel("Consecutive inactive weeks")
    ax.set_title("Next-week outcomes by consecutive inactivity duration")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, ncol=3, loc="upper center", fontsize=9)
    export(fig, out / "recovery_by_inactivity")

    # 2) 7x7 transition probability heatmap
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        p,
        annot=True,
        fmt=".3f",
        cmap="Blues",
        vmin=0,
        vmax=1,
        linewidths=0.5,
        square=True,
        ax=ax,
        cbar_kws={"label": "Probability"},
    )
    ax.set(
        xlabel="Next week",
        ylabel="Current week",
        title="Extended-state transition probability matrix (7×7)",
    )
    ax.set_xticklabels(ax.get_xticklabels(), rotation=25, ha="right")
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
    export(fig, out / "inactivity_heatmap")

    # 3) 00 subgroup: predicted vs observed 4-week withdrawal risk
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    x = np.arange(3)
    width = 0.34
    ax.bar(
        x - width / 2,
        subgroup["mean_predicted_risk"],
        width,
        label="Predicted risk",
        color="#64a58d",
    )
    ax.bar(x + width / 2, subgroup["observed_rate"], width, label="Observed rate", color="#386f9e")
    for i, row in enumerate(subgroup.itertuples()):
        ax.text(
            i - width / 2,
            row.mean_predicted_risk + 0.002,
            f"{row.mean_predicted_risk:.3f}",
            ha="center",
            fontsize=9,
            color="#333333",
        )
        ax.text(
            i + width / 2,
            row.observed_rate + 0.002,
            f"{row.observed_rate:.3f}",
            ha="center",
            fontsize=9,
            color="#333333",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(subgroup["state_inactivity"])
    ax.set_ylabel("4-week formal-withdrawal risk")
    ax.set_xlabel("Consecutive inactive weeks")
    ax.set_title("Predicted vs observed 4-week withdrawal risk (inactive 00 subgroup)")
    ax.legend(frameon=False)
    upper = max(subgroup[["mean_predicted_risk", "observed_rate"]].max().max() * 1.25, 0.1)
    ax.set_ylim(0, upper)
    export(fig, out / "risk_vs_observed_by_inactivity")
