"""Train and evaluate the deadline-phase Markov model on A's fixed split."""

import hashlib
import json
from ..common import require

import numpy as np
import pandas as pd


MODEL_ID = "B_DEADLINE"
KEY = ["id_student", "prediction_week"]
OUTCOME_KEY = KEY + ["horizon_end_week", "y_true"]
PHASES = ("deadline", "ordinary")
BOOTSTRAP_REPS = 5000
BOOTSTRAP_SEED = 4102


def load_inputs(a_root):
    output = a_root / "outputs"
    paths = {
        "manifest": output / "run/run_manifest.json",
        "schedule": output / "data/assessment_schedule.csv",
        "calendar": output / "data/week_calendar.csv",
        "split": output / "data/student_split.csv",
        "transitions": output / "data/transition_samples.csv",
        "samples": output / "data/prediction_samples.csv",
        "a_counts": output / "baseline/transition_counts.csv",
        "a_matrix": output / "baseline/transition_probabilities.csv",
        "a_predictions": output / "baseline/predictions_A_BASE.csv",
        "a_metrics": output / "baseline/metrics_A_BASE.csv",
    }
    cfg = json.loads(paths["manifest"].read_text(encoding="utf-8"))["config"]
    matrices = {
        name: pd.read_csv(paths[name], dtype={"state_from": str}).set_index("state_from")
        for name in ("a_counts", "a_matrix")
    }
    frames = {
        name: pd.read_csv(paths[name], dtype=state_columns)
        for name, state_columns in {
            "schedule": None,
            "calendar": None,
            "split": None,
            "transitions": {"state_from": str, "state_to": str},
            "samples": {"state_base": str},
            "a_predictions": None,
            "a_metrics": None,
        }.items()
    }
    return cfg, paths, frames | matrices


def verify_calendar(schedule, calendar, cfg):
    require(
        cfg["deadline_week_reference"] == "destination_week",
        "B requires phase classification by destination week",
    )
    require(cfg["smoothing_alpha"] == 0, "B uses frequency estimates without smoothing")
    require(tuple(cfg["phase_order"]) == PHASES, "Unexpected phase order")
    lo, hi = cfg["week_min"], cfg["week_max"]
    expected_weeks = list(range(lo, hi + 1))
    phase_by_week = calendar.set_index("week").phase.sort_index()
    require(
        phase_by_week.index.tolist() == expected_weeks, "Calendar weeks are missing or duplicated"
    )
    tma = schedule.loc[
        schedule.assessment_type.eq(cfg["assessment_type"]) & schedule.deadline_day.notna()
    ].copy()
    require(not tma.empty, "No valid TMA deadline days")
    exact_week = np.ceil(tma.deadline_day / 7).astype(int)
    require(exact_week.eq(tma.deadline_week).all(), "TMA weeks do not match deadline days")
    deadlines = sorted(exact_week.unique().tolist())
    radius = cfg["deadline_window_weeks"]
    expected_phases = [
        "deadline" if any(abs(week - d) <= radius for d in deadlines) else "ordinary"
        for week in expected_weeks
    ]
    require(
        phase_by_week.tolist() == expected_phases,
        "A's frozen calendar does not match its TMA deadline configuration",
    )
    return phase_by_week, deadlines, tma


def prepare_samples(data, cfg, calendar):
    transitions = data["transitions"]
    samples = data["samples"]
    split = data["split"].set_index("id_student").split
    states = set(cfg["base_state_order"])
    absorbing = cfg["absorbing_state"]
    horizon = cfg["horizon_weeks"]
    require(
        split.index.is_unique and set(split) == {"train", "test"},
        "A's fixed student split is invalid",
    )
    for frame in (transitions, samples):
        require(
            frame.id_student.map(split).eq(frame.split).all(),
            "Rows disagree with A's student split",
        )
    require(
        not transitions.duplicated(["id_student", "week_from"]).any(), "Duplicate transition keys"
    )
    require(
        transitions.week_to.eq(transitions.week_from + 1).all()
        and transitions.week_from.ge(cfg["week_min"]).all()
        and transitions.week_to.le(cfg["week_max"]).all(),
        "Transition weeks must be consecutive and inside the analysis window",
    )
    require(
        transitions.week_to.map(calendar).eq(transitions.phase_to).all(),
        "Transition phase disagrees with its destination week",
    )
    require(
        set(transitions.state_from) <= states - {absorbing} and set(transitions.state_to) <= states,
        "Invalid transition states",
    )
    require(
        not samples.duplicated(KEY).any() and set(samples.state_base) <= states - {absorbing},
        "Invalid prediction sample keys or states",
    )
    require(
        samples.prediction_week.between(
            cfg["prediction_week_min"], cfg["prediction_week_max"]
        ).all()
        and samples.horizon_end_week.eq(samples.prediction_week + horizon).all()
        and samples.horizon_end_week.le(cfg["week_max"]).all()
        and samples.prediction_week.map(calendar).eq(samples.phase_at_origin).all()
        and samples.y_true.isin([0, 1]).all(),
        "Invalid prediction weeks, phases or labels",
    )
    train = transitions.loc[transitions.split.eq("train")]
    test = samples.loc[samples.split.eq("test")].sort_values(KEY).reset_index(drop=True)
    baseline = data["a_predictions"].sort_values(KEY).reset_index(drop=True)
    require(not train.empty and not test.empty, "Training or test data are empty")
    require(
        baseline.model_id.eq("A_BASE").all() and baseline.p_pred.between(0, 1).all(),
        "A baseline predictions are invalid",
    )
    pd.testing.assert_frame_equal(test[OUTCOME_KEY], baseline[OUTCOME_KEY])
    return train, test, baseline


def transition_counts(transitions, states):
    return (
        pd.crosstab(transitions.state_from, transitions.state_to)
        .reindex(index=states, columns=states, fill_value=0)
        .rename_axis("state_from")
        .astype(int)
    )


def estimate_phase(counts, baseline_matrix, absorbing):
    totals = counts.sum(axis=1)
    fallback = totals.eq(0) & (counts.index != absorbing)
    fixed = counts.index == absorbing
    require(totals.loc[absorbing] == 0, "Already-withdrawn origins cannot appear in training")
    probabilities = counts.div(totals.replace(0, np.nan), axis="index")
    probabilities.loc[fallback] = baseline_matrix.loc[fallback]
    probabilities.loc[absorbing] = 0.0
    probabilities.loc[absorbing, absorbing] = 1.0
    require(
        np.isfinite(probabilities).to_numpy().all()
        and probabilities.ge(0).to_numpy().all()
        and np.allclose(probabilities.sum(axis=1), 1, atol=1e-12, rtol=0),
        "Phase matrix must contain valid probability rows",
    )
    diagnostics = pd.DataFrame(
        {
            "state_from": counts.index,
            "n_origin": totals.to_numpy(),
            "fallback_to_A": fallback.to_numpy(),
            "fixed_absorbing": fixed,
        }
    )
    return probabilities, diagnostics


def fit_models(train, data, cfg):
    states = cfg["base_state_order"]
    absorbing = cfg["absorbing_state"]
    a_matrix = data["a_matrix"]
    require(states[-1] == absorbing, "The absorbing state must be last")
    require(
        a_matrix.index.tolist() == states and a_matrix.columns.tolist() == states,
        "A baseline matrix state order differs from the protocol",
    )
    require(
        np.isfinite(a_matrix).to_numpy().all()
        and a_matrix.ge(0).to_numpy().all()
        and np.allclose(a_matrix.sum(axis=1), 1, atol=1e-12, rtol=0)
        and np.array_equal(a_matrix.loc[absorbing], np.eye(len(states))[-1]),
        "A baseline matrix must have probability rows and a fixed absorbing row",
    )
    counts = {
        phase: transition_counts(train.loc[train.phase_to.eq(phase)], states) for phase in PHASES
    }
    pooled_counts = counts["deadline"] + counts["ordinary"]
    np.testing.assert_array_equal(pooled_counts, data["a_counts"].loc[states, states])
    require(
        int(pooled_counts.to_numpy().sum()) == len(train), "Some training transitions were lost"
    )
    totals = pooled_counts.sum(axis=1)
    empirical_rows = totals.gt(0)
    np.testing.assert_allclose(
        a_matrix.loc[empirical_rows],
        pooled_counts.loc[empirical_rows].div(totals[empirical_rows], axis=0),
        atol=1e-12,
        rtol=0,
    )
    probabilities = {}
    diagnostics = []
    for phase in PHASES:
        probabilities[phase], rows = estimate_phase(counts[phase], a_matrix, absorbing)
        diagnostics.append(rows.assign(phase=phase))
    return counts, probabilities, pd.concat(diagnostics, ignore_index=True)


def phase_risk(probabilities, destination_phases):
    """Return a withdrawal probability per starting state in chronological order."""
    matrices = [probabilities[phase].to_numpy() for phase in destination_phases]
    chain = np.eye(matrices[0].shape[0])
    transient = np.eye(matrices[0].shape[0] - 1)
    for matrix in matrices:
        chain = chain @ matrix
        transient = transient @ matrix[:-1, :-1]
    risk = chain[:-1, -1]
    np.testing.assert_allclose(risk, 1 - transient.sum(axis=1), atol=1e-12, rtol=0)
    require(
        (risk >= -1e-12).all() and (risk <= 1 + 1e-12).all(), "Computed risks fall outside [0, 1]"
    )
    return np.clip(risk, 0, 1)


def predict(test, baseline, a_matrix, probabilities, calendar, cfg):
    states = cfg["base_state_order"][:-1]
    h = cfg["horizon_weeks"]
    require(h > 0, "Prediction horizon must be positive")
    risk_a = np.linalg.matrix_power(a_matrix.to_numpy(), h)[:-1, -1]
    np.testing.assert_allclose(
        test.state_base.map(dict(zip(states, risk_a))), baseline.p_pred, atol=1e-12, rtol=0
    )

    risk_table = []
    for origin in sorted(test.prediction_week.unique()):
        future_phases = calendar.loc[origin + 1 : origin + h].tolist()
        require(len(future_phases) == h, "Missing future destination weeks in the calendar")
        risk_b = phase_risk(probabilities, future_phases)
        for state, p_a, p_b in zip(states, risk_a, risk_b):
            risk_table.append(
                {
                    "prediction_week": origin,
                    "horizon_end_week": origin + h,
                    "state_base": state,
                    "destination_phases": "|".join(future_phases),
                    "p_A": p_a,
                    "p_B": p_b,
                }
            )
    lookup = pd.DataFrame(risk_table)
    matched = test.merge(
        lookup,
        on=["prediction_week", "horizon_end_week", "state_base"],
        how="left",
        validate="many_to_one",
    )
    pd.testing.assert_frame_equal(matched[OUTCOME_KEY], baseline[OUTCOME_KEY])
    require(matched.p_B.between(0, 1).all(), "Missing or invalid B predictions")
    predictions = matched[OUTCOME_KEY].assign(p_pred=matched.p_B)
    predictions.insert(0, "model_id", MODEL_ID)
    return predictions, matched, lookup


def summarize(matched, reference_metrics):
    frame = matched.assign(
        loss_a=(matched.p_A - matched.y_true) ** 2,
        loss_b=(matched.p_B - matched.y_true) ** 2,
    )
    weekly = frame.groupby("prediction_week", as_index=False).agg(
        n_students=("id_student", "nunique"),
        n_samples=("y_true", "size"),
        n_positive=("y_true", "sum"),
        observed_rate=("y_true", "mean"),
        mean_predicted_A=("p_A", "mean"),
        mean_predicted_B=("p_B", "mean"),
        brier_A=("loss_a", "mean"),
        brier_B=("loss_b", "mean"),
    )
    weekly["delta_brier"] = weekly.brier_B - weekly.brier_A
    per_student = frame.groupby("id_student").agg(
        n=("y_true", "size"), total_loss_a=("loss_a", "sum"), total_loss_b=("loss_b", "sum")
    )
    a_brier = frame.loss_a.mean()
    b_brier = frame.loss_b.mean()
    a_student = (per_student.total_loss_a / per_student.n).mean()
    b_student = (per_student.total_loss_b / per_student.n).mean()
    a = {
        "model_id": "A_BASE",
        "n_students": len(per_student),
        "n_samples": len(frame),
        "n_positive": int(frame.y_true.sum()),
        "observed_rate": frame.y_true.mean(),
        "mean_predicted_risk": frame.p_A.mean(),
        "brier_score": a_brier,
        "student_weighted_brier": a_student,
        "delta_brier": 0.0,
    }
    b = a | {
        "model_id": MODEL_ID,
        "mean_predicted_risk": frame.p_B.mean(),
        "brier_score": b_brier,
        "student_weighted_brier": b_student,
        "delta_brier": b_brier - a_brier,
    }
    require(
        reference_metrics.model_id.tolist() == ["A_BASE"], "Expected A's single overall metric row"
    )
    for field in a.keys() - {"model_id"}:
        require(
            np.isclose(a[field], reference_metrics[field].iloc[0], atol=1e-12, rtol=0),
            f"Recomputed A metric does not match A's output: {field}",
        )
    return a, b, weekly, per_student


def paired_interval(per_student):
    """Resample entire held-out students, keeping each fitted model fixed."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    count = per_student.n.to_numpy()
    loss_difference = (per_student.total_loss_b - per_student.total_loss_a).to_numpy()
    indices = rng.integers(len(count), size=(BOOTSTRAP_REPS, len(count)))
    deltas = loss_difference[indices].sum(axis=1) / count[indices].sum(axis=1)
    return np.quantile(deltas, [0.025, 0.975]).tolist()


def key_transition_table(counts, probabilities, absorbing):
    rows = []
    for phase in PHASES:
        count, prob = counts[phase], probabilities[phase]
        active = [state for state in count.index if state not in ("00", absorbing)]
        comparisons = [("00", "restore_activity", active)]
        comparisons += [(state, "withdraw", [absorbing]) for state in ["00", *active]]
        comparisons += [(state, "to_inactive", ["00"]) for state in active]
        for origin, event, destinations in comparisons:
            rows.append(
                {
                    "phase": phase,
                    "state_from": origin,
                    "event": event,
                    "count": int(count.loc[origin, destinations].sum()),
                    "n_origin": int(count.loc[origin].sum()),
                    "probability": prob.loc[origin, destinations].sum(),
                }
            )
    return pd.DataFrame(rows)


def run(a_root, output):
    from .deadline_figures import make_figures
    from .deadline_report import write_report

    cfg, inputs, data = load_inputs(a_root)
    calendar, deadlines, tma = verify_calendar(data["schedule"], data["calendar"], cfg)
    train, test, baseline = prepare_samples(data, cfg, calendar)
    counts, probabilities, diagnostics = fit_models(train, data, cfg)
    predictions, matched, lookup = predict(
        test, baseline, data["a_matrix"], probabilities, calendar, cfg
    )
    a, b, weekly, by_student = summarize(matched, data["a_metrics"])
    interval = paired_interval(by_student)
    key_transitions = key_transition_table(counts, probabilities, cfg["absorbing_state"])

    output.mkdir(parents=True, exist_ok=True)
    for phase in PHASES:
        counts[phase].to_csv(output / f"transition_counts_{phase}.csv")
        probabilities[phase].to_csv(output / f"transition_probabilities_{phase}.csv")
    tables = {
        "row_diagnostics": diagnostics[
            ["phase", "state_from", "n_origin", "fallback_to_A", "fixed_absorbing"]
        ],
        "key_transitions": key_transitions,
        "risk_by_origin_state": lookup,
        f"predictions_{MODEL_ID}": predictions,
        f"metrics_{MODEL_ID}": pd.DataFrame([b]),
        "weekly_comparison": weekly,
    }
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    manifest = {
        "model_id": MODEL_ID,
        "inputs_sha256": {
            path.relative_to(a_root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in inputs.values()
        },
        "shared_config": cfg,
        "train_transition_counts_by_phase": train.phase_to.value_counts().to_dict(),
        "deadline_weeks": deadlines,
        "phase_matrix_fallback": "Copy the matching A training row only for a zero-count transient row.",
        "retrospective_validation": "Hold out students; allow all observed weeks for training students.",
        "bootstrap": {
            "replicates": BOOTSTRAP_REPS,
            "seed": BOOTSTRAP_SEED,
            "unit": "held-out student, models kept fixed",
            "confidence_level": 0.95,
            "delta_brier_interval": interval,
        },
    }
    (output / "run_manifest_B.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    make_figures(probabilities, key_transitions, weekly, deadlines, output)
    write_report(
        output, cfg, calendar, tma, diagnostics, train, key_transitions, a, b, weekly, interval
    )
    print(f"{MODEL_ID}: {b['n_students']} held-out students, {b['n_samples']} predictions")
    print(f"Brier A={a['brier_score']:.8f} B={b['brier_score']:.8f} Delta={b['delta_brier']:+.8f}")
    print(f"95% paired student-bootstrap interval: [{interval[0]:+.8f}, {interval[1]:+.8f}]")
    print(f"Outputs: {output}")
