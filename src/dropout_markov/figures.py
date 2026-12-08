import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Circle
import seaborn as sns


def export(fig, path):
    fig.savefig(str(path) + ".png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_chain(p, name, path):
    states = list(p.index)
    pos = {"00": (-1, 1), "0E": (1, 1), "EE": (-1, -1), "AE": (1, -1), "Withdrawn": (3.3, 0)}
    if len(states) == 4:
        pos.update({"00": (-1, 1), "0E": (1, 1), "EE": (0, -1)})
    fig, ax = plt.subplots(figsize=(11, 6.5))
    rad = 0.27
    for s in states:
        x, y = pos[s]
        ax.add_patch(
            Circle(
                (x, y),
                rad,
                facecolor="#fce8e6" if s == "Withdrawn" else "#e6eff8",
                edgecolor="#9e3c36" if s == "Withdrawn" else "#315775",
                lw=1.6,
                zorder=5,
            )
        )
        ax.text(
            x, y, "W" if s == "Withdrawn" else s, ha="center", va="center", fontsize=14, zorder=6
        )
    for i, s in enumerate(states):
        x, y = pos[s]
        if p.iloc[i, i] > 0:
            direction = -1 if y < 0 else 1
            arrow = FancyArrowPatch(
                (x - 0.17, y + direction * 0.22),
                (x + 0.17, y + direction * 0.22),
                connectionstyle=f"arc3,rad={-direction * 2.1}",
                arrowstyle="-|>",
                mutation_scale=12,
                color="#5e7485",
                lw=1.2,
            )
            ax.add_patch(arrow)
            ax.text(
                x,
                y + direction * 0.76,
                f"{100 * p.iloc[i, i]:.1f}%",
                ha="center",
                fontsize=10,
                color="#324a5e",
            )
        for j, z in enumerate(states):
            prob = p.iloc[i, j]
            if i == j or prob == 0 or (z != "Withdrawn" and prob < 0.10):
                continue
            x2, y2 = pos[z]
            dx, dy = x2 - x, y2 - y
            norm = np.hypot(dx, dy)
            start = (x + rad * dx / norm, y + rad * dy / norm)
            end = (x2 - rad * dx / norm, y2 - rad * dy / norm)
            curve = 0.18 if z != "Withdrawn" else (0.12 if y > 0 else -0.12)
            color = "#a4453c" if z == "Withdrawn" else "#4a6e8a"
            ax.add_patch(
                FancyArrowPatch(
                    start,
                    end,
                    connectionstyle=f"arc3,rad={curve}",
                    arrowstyle="-|>",
                    mutation_scale=13,
                    color=color,
                    lw=1 + 2 * prob,
                    alpha=0.85,
                )
            )
            mx, my = (x + x2) / 2 + curve * dy * 0.6, (y + y2) / 2 - curve * dx * 0.6
            ax.text(
                mx,
                my,
                f"{100 * prob:.2f}%" if prob < 0.01 else f"{100 * prob:.1f}%",
                ha="center",
                va="center",
                fontsize=10,
                color=color,
                bbox=dict(facecolor="white", edgecolor="none", pad=1),
                zorder=4,
            )
    ax.set(xlim=(-1.8, 4.2), ylim=(-2.1, 2.15), aspect="equal")
    ax.axis("off")
    ax.set_title(f"{name}: weekly state transitions", loc="left", fontsize=16, pad=12)
    fig.text(
        0.12,
        0.04,
        "Shown: self-loops, transitions ≥10%, and all observed withdrawals.  W = Withdrawn.",
        fontsize=10,
        color="#555555",
    )
    export(fig, path)


def make_figures(models, pred, samples, cfg, root):
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "svg.fonttype": "none",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    out = root / "outputs/figures"
    for name, m in models.items():
        fig, ax = plt.subplots(figsize=(8.5, 6))
        sns.heatmap(
            m["p"],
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
        ax.set(xlabel="Next week", ylabel="Current week", title=f"{name}: transition probabilities")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=25, ha="right")
        ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
        export(fig, out / f"{name}_heatmap")
        draw_chain(m["p"], name, out / f"{name}_state_graph")
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(4)
    for k, (name, m) in enumerate(models.items()):
        vals = list(m["t"]) + [np.nan] * (4 - len(m["t"]))
        ax.bar(
            x + (k - 1) * 0.24,
            vals,
            width=0.24,
            label=name,
            color=["#386f9e", "#64a58d", "#d49b49"][k],
        )
    ax.set(
        xticks=x,
        xticklabels=["00", "0E", "EE", "AE"],
        ylabel="Expected weeks to absorption",
        xlabel="Initial state",
        title="Infinite-horizon absorption times",
    )
    ax.set_ylim(0, 175)
    ax.legend(frameon=False, ncol=3, loc="upper left")
    ax.text(
        0.99,
        0.97,
        "P3 has no AE state",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=10,
        color="#555",
    )
    export(fig, out / "expected_absorption_times")
    joined = pred.merge(
        samples[["id_student", "prediction_week", "state_base"]],
        on=["id_student", "prediction_week"],
        validate="one_to_one",
    )
    cal = (
        joined.groupby("state_base")
        .agg(n=("y_true", "size"), mean_risk=("p_pred", "mean"), observed_rate=("y_true", "mean"))
        .reset_index()
    )
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.8))
    for row in cal.itertuples():
        ax.scatter(row.mean_risk, row.observed_rate, s=45 + row.n / 40, color="#386f9e", alpha=0.8)
        ax.annotate(
            f"{row.state_base} (n={row.n})",
            (row.mean_risk, row.observed_rate),
            xytext=(5, 8),
            textcoords="offset points",
            fontsize=9,
        )
    upper = max(cal.mean_risk.max(), cal.observed_rate.max()) * 1.35
    ax.plot([0, upper], [0, upper], "--", color="#999", lw=1)
    ax.set(
        xlim=(0, upper),
        ylim=(0, upper),
        xlabel="Mean predicted 4-week risk",
        ylabel="Observed withdrawal proportion",
        title="Calibration by current state",
    )
    bx.hist(
        joined.p_pred,
        bins=np.linspace(0, max(joined.p_pred.max() * 1.15, 0.1), 18),
        color="#64a58d",
        edgecolor="white",
    )
    bx.set(
        xlabel="Predicted 4-week withdrawal probability",
        ylabel="Test student-weeks",
        title="Baseline risk distribution",
    )
    fig.tight_layout(w_pad=3)
    export(fig, out / "baseline_calibration_distribution")
    from .common import save_csv

    save_csv(cal, root / "outputs/baseline/calibration_by_state.csv")
