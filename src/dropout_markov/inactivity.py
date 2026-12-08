"""Inactivity-duration state-space extension (INACTIVITY).

Reads A's shared outputs/data and outputs/baseline, writes
outputs/inactivity.  Follows the group protocol v1.0 (section 8):
split state_base == "00" into 00_1 / 00_2 / 00_3plus and keep the rest, then fit
a homogeneous 7x7 absorbing Markov chain and predict 4-week formal-withdrawal
risk on the common test samples.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import save_csv, save_json


# --- state naming (frozen by protocol / config) -------------------------------

BASE_STATE_ORDER = ["00", "0E", "EE", "AE", "Withdrawn"]
INACTIVITY_STATE_ORDER = ["00_1", "00_2", "00_3plus", "0E", "EE", "AE", "Withdrawn"]


def base_of(state):
    """Map an extended inactivity state back to A's base state."""
    return "00" if state in ("00_1", "00_2", "00_3plus") else state


def _map_streak(streak):
    return np.where(streak >= 3, "00_3plus", np.where(streak == 2, "00_2", "00_1"))


def compute_streak(weekly, cap=3):
    """Add inactivity_streak and state_inactivity columns to a weekly frame.

    A week accumulates the streak only when the student is at risk AND did nothing
    (state_base == "00").  Any activity, withdrawal or pre-registration week resets
    the counter.  The first (possibly partial) registered week counts as one
    observation week.  streak stores the true cumulative count; the state maps it
    to 3+ with the cap.
    """
    if cap != 3:
        raise ValueError("The fixed state space requires inactivity_cap=3")
    x = weekly.sort_values(["id_student", "week"]).copy()
    inactive = (x["is_at_risk"].eq(1) & x["state_base"].eq("00")).to_numpy()
    streak = np.zeros(len(x), dtype=int)
    ids = x["id_student"].to_numpy()
    starts = np.r_[0, 1 + np.flatnonzero(ids[1:] != ids[:-1])]
    for k in range(len(starts)):
        i0 = starts[k]
        i1 = starts[k + 1] if k + 1 < len(starts) else len(ids)
        s = 0
        for i in range(i0, i1):
            s = s + 1 if inactive[i] else 0
            streak[i] = s
    x["inactivity_streak"] = streak
    x["state_inactivity"] = np.where(x["state_base"].eq("00"), _map_streak(streak), x["state_base"])
    return x


def map_base_row_to_extended(base_row, src, ext_order):
    """Spread one base-state distribution over the extended target states.

    A's base target ``00`` (still inactive next week) maps to the structurally
    legal extended target for the source state ``src``; every other base target
    stays unchanged.
    """
    out = np.zeros(len(ext_order))
    for b, mass in base_row.items():
        if b == "00":
            if src in ("0E", "EE", "AE"):
                tgt = "00_1"
            elif src == "00_1":
                tgt = "00_2"
            else:  # 00_2, 00_3plus
                tgt = "00_3plus"
        else:
            tgt = b
        out[ext_order.index(tgt)] += mass
    return out


def count_extended_transitions(transitions, weekly_map, states):
    """Relabel A's shared transition samples with extended states and count them."""
    t = transitions.drop(columns=["state_from", "state_to"]).copy()
    t = t.merge(
        weekly_map.rename(columns={"week": "week_from", "state_inactivity": "state_from"}),
        on=["id_student", "week_from"],
        how="left",
        validate="many_to_one",
    )
    t = t.merge(
        weekly_map.rename(columns={"week": "week_to", "state_inactivity": "state_to"}),
        on=["id_student", "week_to"],
        how="left",
        validate="many_to_one",
    )
    if t[["state_from", "state_to"]].isna().any().any():
        raise ValueError("extended state relabel produced missing states")
    if not set(t.state_from).union(t.state_to).issubset(states):
        raise ValueError("extended states omitted from matrix")
    return (
        pd.crosstab(t.state_from, t.state_to)
        .reindex(index=states, columns=states, fill_value=0)
        .astype(int)
    )


def estimate_extended(counts, base_p, states, base_order):
    """Row-normalize counts; zero-observation rows fall back to A's mapped base row."""
    a = counts.to_numpy(dtype=float)
    sums = a.sum(axis=1)
    p = np.zeros_like(a)
    flags = []
    for i in range(len(states) - 1):  # last state Withdrawn is absorbing
        if sums[i] > 0:
            p[i] = a[i] / sums[i]
        else:
            src = states[i]
            base_row = base_p.loc[base_of(src)]
            p[i] = map_base_row_to_extended(base_row, src, states)
            flags.append(src)
    p[-1, -1] = 1.0
    return pd.DataFrame(p, index=states, columns=states), flags


def risk_from_matrix(p, states_col, h):
    """4-week formal-withdrawal risk = 1 - e_s Q^h 1 for each extended state."""
    q = p.iloc[:-1, :-1].to_numpy()
    risk = 1 - np.linalg.matrix_power(q, h).sum(axis=1)
    lookup = dict(zip(p.index[:-1], risk))
    r = states_col.map(lookup)
    if r.isna().any() or not r.between(-1e-12, 1 + 1e-12).all():
        raise ValueError("invalid risk prediction")
    return r.clip(0, 1)


def structural_check(counts):
    """Return structurally-impossible 'stay inactive' transitions (must be empty)."""
    forbidden = [
        ("00_1", "00_1"),
        ("00_1", "00_3plus"),
        ("00_2", "00_1"),
        ("00_2", "00_2"),
        ("00_3plus", "00_1"),
        ("00_3plus", "00_2"),
        ("0E", "00_2"),
        ("0E", "00_3plus"),
        ("EE", "00_2"),
        ("EE", "00_3plus"),
        ("AE", "00_2"),
        ("AE", "00_3plus"),
    ]
    violations = []
    for f, t in forbidden:
        if f in counts.index and t in counts.columns and counts.loc[f, t] != 0:
            violations.append({"state_from": f, "state_to": t, "count": int(counts.loc[f, t])})
    return violations


def recovery_summary(p, counts):
    """Next-week recovery / stay-inactive / withdrawal probabilities for 00_* rows."""
    active = ["0E", "EE", "AE"]
    rows = []
    for s in ["00_1", "00_2", "00_3plus"]:
        row = p.loc[s]
        n = int(counts.loc[s].sum())
        recovery = float(row[active].sum())
        stay_target = {"00_1": "00_2", "00_2": "00_3plus", "00_3plus": "00_3plus"}[s]
        stay = float(row[stay_target])
        withdraw = float(row["Withdrawn"])
        rows.append(
            {
                "state_from": s,
                "observed_transitions": n,
                "recovery_probability": recovery,
                "stay_inactive_probability": stay,
                "withdrawal_probability": withdraw,
            }
        )
    return pd.DataFrame(rows)


def brier_frame(pred, model_id="INACTIVITY"):
    """9-field metric dict on a prediction frame (all_origins scope)."""
    loss = (pred["p_pred"] - pred["y_true"]) ** 2
    return {
        "model_id": model_id,
        "n_students": int(pred["id_student"].nunique()),
        "n_samples": int(len(pred)),
        "n_positive": int(pred["y_true"].sum()),
        "observed_rate": float(pred["y_true"].mean()),
        "mean_predicted_risk": float(pred["p_pred"].mean()),
        "brier_score": float(loss.mean()),
        "student_weighted_brier": float(loss.groupby(pred["id_student"]).mean().mean()),
        "delta_brier": 0.0,
    }


def student_weighted_brier(pred):
    """Mean of per-student mean squared error (student-weighted Brier)."""
    loss = (pred["p_pred"] - pred["y_true"]) ** 2
    return float(loss.groupby(pred["id_student"]).mean().mean())


def run(root):
    root = Path(root)
    data = root / "outputs" / "data"
    baseline = root / "outputs" / "baseline"
    out = root / "outputs" / "inactivity"
    out.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((root / "outputs/run/run_manifest.json").read_text(encoding="utf-8"))["config"]
    states = list(cfg["inactivity_state_order"])
    base_order = list(cfg["base_state_order"])
    h = int(cfg["horizon_weeks"])
    cap = int(cfg["inactivity_cap"])

    # ---- inputs ------------------------------------------------------------
    weekly = pd.read_csv(
        data / "student_weekly_states.csv",
        dtype={"state_raw": str, "state_base": str, "split": str},
    )
    weekly["is_at_risk"] = weekly["is_at_risk"].astype(int)
    transitions = pd.read_csv(
        data / "transition_samples.csv", dtype={"state_from": str, "state_to": str, "split": str}
    )
    samples = pd.read_csv(data / "prediction_samples.csv", dtype={"state_base": str, "split": str})
    base_p = pd.read_csv(baseline / "transition_probabilities.csv", index_col="state_from")
    base_p = base_p[base_order]  # enforce column order

    # ---- extended states ---------------------------------------------------
    weekly = compute_streak(weekly, cap)
    weekly_map = weekly[["id_student", "week", "state_inactivity"]].copy()

    # ---- fit 7x7 on train transitions --------------------------------------
    train_t = transitions.loc[transitions["split"].eq("train")].copy()
    counts = count_extended_transitions(train_t, weekly_map, states)
    p, flags = estimate_extended(counts, base_p, states, base_order)

    violations = structural_check(counts)
    if violations:
        raise ValueError(f"structurally impossible transitions observed: {violations}")

    # ---- predict on common test samples ------------------------------------
    smap = samples.merge(
        weekly_map.rename(columns={"week": "prediction_week", "state_inactivity": "state_inact"}),
        on=["id_student", "prediction_week"],
        how="left",
        validate="many_to_one",
    )
    if smap["state_inact"].isna().any():
        raise ValueError("prediction sample missing extended state")
    test = smap.loc[smap["split"].eq("test")].copy()
    test["p_pred"] = risk_from_matrix(p, test["state_inact"], h)

    # ---- metrics (delta_brier vs A_BASE on identical keys) -----------------
    a_pred = pd.read_csv(baseline / "predictions_A_BASE.csv")
    a_bs = float(np.mean((a_pred["p_pred"] - a_pred["y_true"]) ** 2))
    a_byweek = ((a_pred.p_pred - a_pred.y_true) ** 2).groupby(a_pred.prediction_week).mean()

    m = brier_frame(test)
    m["delta_brier"] = m["brier_score"] - a_bs
    metrics_df = pd.DataFrame(
        [
            {
                k: m[k]
                for k in [
                    "model_id",
                    "n_students",
                    "n_samples",
                    "n_positive",
                    "observed_rate",
                    "mean_predicted_risk",
                    "brier_score",
                    "student_weighted_brier",
                    "delta_brier",
                ]
            }
        ]
    )

    byweek = pd.DataFrame(
        [{**brier_frame(g), "prediction_week": int(w)} for w, g in test.groupby("prediction_week")]
    )
    byweek["brier_A"] = byweek["prediction_week"].map(a_byweek)
    byweek["delta_brier"] = byweek["brier_score"] - byweek["brier_A"]

    # ---- robustness supplements (student-weighted + by-group delta) --------
    merged = test.merge(
        a_pred[["id_student", "prediction_week", "p_pred"]].rename(columns={"p_pred": "p_pred_A"}),
        on=["id_student", "prediction_week"],
        how="left",
        validate="one_to_one",
    )

    def _brier(frame, col):
        return float(np.mean((frame[col] - frame["y_true"]) ** 2))

    def _sw(frame, col):
        loss = (frame[col] - frame["y_true"]) ** 2
        return float(loss.groupby(frame["id_student"]).mean().mean())

    groups = []
    for label, mask in [
        ("all_origins", pd.Series(True, index=merged.index)),
        ("state_00", merged["state_base"].eq("00")),
        ("state_non00", merged["state_base"].ne("00")),
        ("state_00_1", merged["state_inact"].eq("00_1")),
        ("state_00_2", merged["state_inact"].eq("00_2")),
        ("state_00_3plus", merged["state_inact"].eq("00_3plus")),
    ]:
        g = merged.loc[mask]
        groups.append(
            {
                "group": label,
                "n_samples": int(len(g)),
                "brier_C": _brier(g, "p_pred"),
                "brier_A": _brier(g, "p_pred_A"),
                "student_weighted_brier_C": _sw(g, "p_pred"),
                "student_weighted_brier_A": _sw(g, "p_pred_A"),
            }
        )
    robust = pd.DataFrame(groups)
    robust["delta_brier"] = robust["brier_C"] - robust["brier_A"]
    robust["delta_student_weighted_brier"] = (
        robust["student_weighted_brier_C"] - robust["student_weighted_brier_A"]
    )

    # ---- outputs -----------------------------------------------------------
    save_csv(counts.rename_axis("state_from"), out / "transition_counts.csv", index=True)
    save_csv(p.rename_axis("state_from"), out / "transition_probabilities.csv", index=True)
    save_csv(
        pd.DataFrame(
            {
                "state_from": p.index,
                "observed_transitions": counts.sum(axis=1),
                "fallback": [s in flags for s in p.index],
                "fixed_absorbing": [s == "Withdrawn" for s in p.index],
            }
        ),
        out / "row_diagnostics.csv",
    )
    save_json({"structurally_impossible_transitions": violations}, out / "structural_checks.json")
    recovery = recovery_summary(p, counts)
    save_csv(recovery, out / "recovery_withdrawal_by_inactivity.csv")

    pred = test[["id_student", "prediction_week", "horizon_end_week", "y_true", "p_pred"]].copy()
    pred.insert(0, "model_id", "INACTIVITY")
    pred = pred.sort_values(["id_student", "prediction_week"])
    save_csv(pred, out / "predictions_INACTIVITY.csv")
    save_csv(metrics_df, out / "metrics_INACTIVITY.csv")
    save_csv(byweek, out / "metrics_by_week.csv")

    # 00-subgroup: predicted risk vs actual withdrawal rate by inactivity duration
    sub = test.loc[test["state_base"].eq("00")].copy()
    subgroup = (
        sub.groupby("state_inact")
        .agg(
            n_samples=("y_true", "size"),
            n_positive=("y_true", "sum"),
            observed_rate=("y_true", "mean"),
            mean_predicted_risk=("p_pred", "mean"),
        )
        .reset_index()
        .rename(columns={"state_inact": "state_inactivity"})
    )
    save_csv(subgroup, out / "subgroup_00_risk_by_inactivity.csv")
    save_csv(robust, out / "robustness_by_group.csv")

    save_json(
        {
            "model_id": "INACTIVITY",
            "feature_columns": ["state_inactivity"],
            "forbidden_features": [
                "final_result",
                "first_assessment_submitted",
                "first_assessment_score",
                "date_unregistration",
                "withdrawal_week",
            ],
            "student_split_file": "outputs/data/student_split.csv",
            "fit_week_range": [1, cfg["week_max"]],
            "zero_row_fallback": flags,
            "horizon_weeks": h,
            "inactivity_cap": cap,
            "validation_design": "retrospective held-out students, not prospective calendar-time validation",
        },
        out / "model_provenance.json",
    )

    return dict(
        weekly=weekly,
        p=p,
        counts=counts,
        test=test,
        metrics=metrics_df,
        recovery=recovery,
        subgroup=subgroup,
        violations=violations,
        out=out,
    )
