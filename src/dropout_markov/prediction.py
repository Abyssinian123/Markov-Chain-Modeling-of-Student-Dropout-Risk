"""Retrospective held-out students; full training course allowed by group protocol."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import brier_score_loss
from .common import save_csv, save_json
from .markov import adjacent_transitions, count_transitions, estimate


def make_samples(weekly, cfg, calendar):
    lo, hi = cfg["prediction_week_min"], cfg["prediction_week_max"]
    h = cfg["horizon_weeks"]
    x = weekly.loc[weekly.week.between(lo, hi) & weekly.is_at_risk.eq(1)].copy()
    x = x.loc[x.week.add(h).le(cfg["week_max"])]
    x["y_true"] = (
        x.date_unregistration.gt(7 * x.week) & x.date_unregistration.le(7 * (x.week + h))
    ).astype(int)
    x["horizon_end_week"] = x.week + h
    x["phase_at_origin"] = x.week.map(calendar.set_index("week").phase)
    return x.rename(columns={"week": "prediction_week"})[
        [
            "id_student",
            "prediction_week",
            "horizon_end_week",
            "state_base",
            "phase_at_origin",
            "y_true",
            "split",
        ]
    ].sort_values(["id_student", "prediction_week"])


def risk_from_matrix(p, samples, h):
    q = p.iloc[:-1, :-1].to_numpy()
    risk = 1 - np.linalg.matrix_power(q, h).sum(axis=1)
    lookup = dict(zip(p.index[:-1], risk))
    result = samples.state_base.map(lookup)
    if result.isna().any() or not result.between(-1e-12, 1 + 1e-12).all():
        raise ValueError("invalid risk prediction")
    return result.clip(0, 1)


def metrics(pred, label):
    if pred.empty:
        return dict(
            model_id="A_BASE",
            scope=label,
            n_students=0,
            n_samples=0,
            n_positive=0,
            observed_rate=np.nan,
            mean_predicted_risk=np.nan,
            brier_score=np.nan,
            student_weighted_brier=np.nan,
            delta_brier=0.0,
        )
    loss = (pred.p_pred - pred.y_true) ** 2
    return dict(
        model_id="A_BASE",
        scope=label,
        n_students=pred.id_student.nunique(),
        n_samples=len(pred),
        n_positive=int(pred.y_true.sum()),
        observed_rate=pred.y_true.mean(),
        mean_predicted_risk=pred.p_pred.mean(),
        brier_score=brier_score_loss(pred.y_true, pred.p_pred),
        student_weighted_brier=loss.groupby(pred.id_student).mean().mean(),
        delta_brier=0.0,
    )


def baseline(weekly, students, schedule, cfg, root):
    out, shared = root / "outputs/baseline", root / "outputs/data"
    ids = np.sort(students.loc[students.prediction_eligible, "id_student"].unique())
    train, test = train_test_split(
        ids,
        test_size=cfg["test_size"],
        random_state=cfg["random_state"],
        shuffle=True,
        stratify=None,
    )
    split = pd.DataFrame(
        {"id_student": ids, "split": np.where(np.isin(ids, train), "train", "test")}
    )
    weekly = weekly.merge(split, on="id_student", how="left", validate="many_to_one")
    weekly["split"] = weekly.split.fillna("excluded")
    cal = pd.DataFrame({"week": range(1, cfg["week_max"] + 1)})
    deadlines = schedule.loc[
        schedule.assessment_type.eq(cfg["assessment_type"]) & schedule.deadline_week.notna(),
        "deadline_week",
    ].to_numpy(dtype=int)
    cal["phase"] = [
        "deadline" if any(abs(w - deadlines) <= cfg["deadline_window_weeks"]) else "ordinary"
        for w in cal.week
    ]
    transitions = adjacent_transitions(weekly, "state_base")
    transitions = transitions.loc[transitions.is_at_risk.eq(1)].copy()
    transitions["week_to"] = transitions.week_to.astype(int)
    transitions["phase_to"] = transitions.week_to.map(cal.set_index("week").phase)
    transitions = transitions[
        ["id_student", "week_from", "week_to", "state_from", "state_to", "phase_to", "split"]
    ]
    counts = count_transitions(
        transitions.loc[transitions.split.eq("train")], cfg["base_state_order"]
    )
    p, flags = estimate(counts, pooled_fallback=True)
    samples = make_samples(weekly, cfg, cal)
    pred = samples.loc[samples.split.eq("test")].copy()
    pred["p_pred"] = risk_from_matrix(p, pred, cfg["horizon_weeks"])
    pred["model_id"] = "A_BASE"
    pred = pred[
        ["model_id", "id_student", "prediction_week", "horizon_end_week", "y_true", "p_pred"]
    ]
    m = pd.DataFrame(
        [
            metrics(pred, "all_origins"),
            metrics(
                pred.loc[pred.prediction_week.eq(cfg["prediction_week"])],
                f"week_{cfg['prediction_week']}",
            ),
        ]
    )
    byweek = pd.DataFrame(
        [
            metrics(f, f"week_{w}") | {"prediction_week": w}
            for w, f in pred.groupby("prediction_week")
        ]
    )
    save_csv(p.rename_axis("state_from"), out / "transition_probabilities.csv", index=True)
    save_csv(counts.rename_axis("state_from"), out / "transition_counts.csv", index=True)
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
    save_json(
        {
            "model_id": "A_BASE",
            "feature_columns": ["state_base"],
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
            "validation_design": "retrospective held-out students, not prospective calendar-time validation",
        },
        out / "model_provenance.json",
    )
    save_csv(pred, out / "predictions_A_BASE.csv")
    save_csv(m.iloc[:1].drop(columns="scope"), out / "metrics_A_BASE.csv")
    save_csv(byweek, out / "metrics_by_week.csv")
    save_csv(split, shared / "student_split.csv")
    save_csv(schedule, shared / "assessment_schedule.csv")
    save_csv(cal, shared / "week_calendar.csv")
    save_csv(transitions, shared / "transition_samples.csv")
    save_csv(samples, shared / "prediction_samples.csv")
    # The sole weekly table excludes retrospective outcome/group metadata.
    cols = [
        "id_student",
        "week",
        "state_raw",
        "state_base",
        "planned_resources",
        "visited_planned_resources",
        "visited_other_resources",
        "date_registration",
        "date_unregistration",
        "withdrawal_week",
        "is_at_risk",
        "split",
    ]
    save_csv(weekly[cols], shared / "student_weekly_states.csv")
    return weekly, transitions, samples, pred, p, m
