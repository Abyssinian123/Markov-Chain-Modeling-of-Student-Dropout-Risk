"""Chronological multi-offering assessment of a portable withdrawal model."""

import hashlib
import json
from ..common import require as check

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression

from .multicohort_data import build_data


MODELS = ("A_MULTI", "TIME_MULTI", "A_FFF_HIST", "TIME_FFF_HIST")
COHORT = ["code_module", "code_presentation"]
KEY = COHORT + ["id_student", "prediction_week"]


def features(state, week, course_days, shape, protocol):
    progress = 7 * week / course_days
    columns = [state, 4 * (progress - 0.5)]
    if shape == "smooth":
        columns.extend(4 * np.maximum(progress - knot, 0) for knot in protocol["progress_knots"])
    return np.column_stack(columns)


def fit(training, protocol):
    states = protocol["states"]
    count_by_course = training.groupby(COHORT).id_student.transform("size").to_numpy()
    n_cohorts = len(training[COHORT].drop_duplicates())
    weights = len(training) / (n_cohorts * count_by_course)
    np.testing.assert_allclose(weights.mean(), 1, atol=1e-12, rtol=0)
    state = pd.Categorical(training.state_from, categories=states[:-1]).codes
    successor = pd.Categorical(training.state_to, categories=states).codes
    check((state >= 0).all() and (successor >= 0).all(), "Invalid source transition state")
    c = np.zeros((3, 3))
    np.add.at(c, (state, successor), weights)
    check((c[:-1, :-1].sum(axis=1) > 0).all(), "Missing continuing-state training row")
    a = c.copy()
    a[:-1] /= a[:-1].sum(axis=1, keepdims=True)
    a[-1, -1] = 1
    m = c[:-1, :-1] / c[:-1, :-1].sum(axis=1, keepdims=True)
    observed = (successor == 2).astype(int)
    week = training.week_to.to_numpy()
    duration = training.course_days.to_numpy()
    hazards = {}
    for shape in protocol["feature_shapes"]:
        estimator = LogisticRegression(
            C=protocol["logistic_C"],
            solver=protocol["logistic_solver"],
            tol=protocol["logistic_tol"],
            max_iter=protocol["logistic_max_iter"],
        )
        estimator.fit(
            features(state, week, duration, shape, protocol), observed, sample_weight=weights
        )
        check(
            estimator.n_iter_.max() < protocol["logistic_max_iter"],
            "Hazard model failed to converge",
        )
        hazards[shape] = estimator
    return a, m, hazards


def risk_table(fitted, plan, shape, lam, protocol):
    a, m, hazards = fitted
    probabilities = {}
    for days, rows in plan.groupby("course_days"):
        per_week = {}
        for target in range(protocol["week_min"] + 1, protocol["week_max"] + 1):
            x = features(np.arange(2), np.full(2, target), np.full(2, days), shape, protocol)
            h = (1 - lam) * a[:-1, -1] + lam * hazards[shape].predict_proba(x)[:, 1]
            matrix = np.zeros((3, 3))
            matrix[:-1, :-1] = (1 - h[:, None]) * m
            matrix[:-1, -1] = h
            matrix[-1, -1] = 1
            np.testing.assert_allclose(matrix.sum(1), 1, atol=1e-12, rtol=0)
            if lam == 0:
                np.testing.assert_allclose(matrix, a, atol=1e-12, rtol=0)
            per_week[target] = matrix
        for start, end in (
            rows[["prediction_week", "horizon_end_week"]].drop_duplicates().itertuples(index=False)
        ):
            v = np.zeros(2)
            full = np.eye(3)
            for target in reversed(range(start + 1, end + 1)):
                p = per_week[target]
                v = p[:-1, -1] + p[:-1, :-1] @ v
                full = p @ full
            np.testing.assert_allclose(v, full[:-1, -1], atol=1e-12, rtol=0)
            for state, risk in zip(protocol["states"][:-1], v):
                probabilities[days, start, state] = risk
    return probabilities


def predict(fitted, data, shape, lam, protocol):
    # Only the current state, prediction window, and known course length enter the model.
    plan = data[["course_days", "prediction_week", "horizon_end_week", "state_base"]]
    lookup = risk_table(fitted, plan, shape, lam, protocol)
    result = np.array(
        [
            lookup[days, week, state]
            for days, week, _, state in plan.itertuples(index=False, name=None)
        ]
    )
    check(
        np.isfinite(result).all() and (result >= 0).all() and (result <= 1).all(),
        "Invalid four-week probability",
    )
    return result


def wave_filter(transitions, samples, rosters, waves):
    all_previous = set()
    per_wave = {}
    for wave in waves:
        # A whole raw roster is excluded even when the prior person had no usable labels.
        t = transitions.loc[
            transitions.code_presentation.eq(wave) & ~transitions.id_student.isin(all_previous)
        ]
        p = samples.loc[samples.code_presentation.eq(wave) & ~samples.id_student.isin(all_previous)]
        check(
            not set(t.id_student).intersection(all_previous)
            and not set(p.id_student).intersection(all_previous),
            "Recurring student was retained",
        )
        per_wave[wave] = (t, p)
        all_previous |= set(rosters[wave])
    return per_wave


def choose_model(early, validation, protocol):
    fitted = fit(early, protocol)
    candidates = [("A_VALID", "linear", 0.0)]
    candidates += [
        (f"{shape}_{lam:.2f}", shape, lam)
        for shape in protocol["feature_shapes"]
        for lam in protocol["shrink_grid"]
    ]
    rows = []
    per_cohort = []
    for name, shape, lam in candidates:
        error = (
            predict(fitted, validation, shape, lam, protocol) - validation.y_true.to_numpy()
        ) ** 2
        scores = validation[COHORT].assign(brier=error).groupby(COHORT, as_index=False).brier.mean()
        rows.append(
            {
                "candidate_id": name,
                "shape": shape,
                "lambda": lam,
                "macro_brier": scores.brier.mean(),
            }
        )
        per_cohort.append(scores.assign(candidate_id=name))
    results = pd.DataFrame(rows)
    temporal = results.loc[results["lambda"].gt(0)]
    best = (
        temporal.loc[temporal.macro_brier.le(temporal.macro_brier.min() + 1e-12)]
        .sort_values(["shape", "lambda"])
        .iloc[0]
    )
    return (
        results,
        pd.concat(per_cohort, ignore_index=True),
        {
            "candidate_id": best.candidate_id,
            "shape": best["shape"],
            "lambda": float(best["lambda"]),
            "macro_brier": float(best.macro_brier),
            "baseline_macro_brier": float(
                results.loc[results.candidate_id.eq("A_VALID"), "macro_brier"].iloc[0]
            ),
        },
    )


def score(predictions, group_columns):
    scored = []
    for keys, rows in predictions.groupby(group_columns):
        keys = keys if isinstance(keys, tuple) else (keys,)
        for model in MODELS:
            error = (rows[model] - rows.y_true) ** 2
            scored.append(
                dict(zip(group_columns, keys))
                | {
                    "model_id": model,
                    "n_students": rows.id_student.nunique(),
                    "n_samples": len(rows),
                    "n_positive": int(rows.y_true.sum()),
                    "observed_rate": rows.y_true.mean(),
                    "mean_predicted_risk": rows[model].mean(),
                    "brier_score": error.mean(),
                    "student_weighted_brier": error.groupby(rows.id_student).mean().mean(),
                }
            )
    return pd.DataFrame(scored)


def paired_macro_interval(predictions, protocol, model, baseline):
    # Draw a student once across all modules in which they appear.
    sub = predictions.assign(
        delta=predictions[model].sub(predictions.y_true).pow(2)
        - predictions[baseline].sub(predictions.y_true).pow(2)
    )
    groups = sub.groupby(["id_student", "code_module"]).delta.agg(["sum", "size"])
    delta = groups["sum"].unstack(fill_value=0).to_numpy()
    count = groups["size"].unstack(fill_value=0).to_numpy()
    point = (delta.sum(axis=0) / count.sum(axis=0)).mean()
    rng = np.random.default_rng(protocol["bootstrap_seed"])
    rows = []
    rep = protocol["bootstrap_reps"]
    for start in range(0, rep, 80):
        indices = rng.integers(len(delta), size=(min(80, rep - start), len(delta)))
        resampled_count = count[indices].sum(axis=1)
        check((resampled_count > 0).all(), "Resampled cohort has no prediction origin")
        rows.append((delta[indices].sum(axis=1) / resampled_count).mean(axis=1))
    return float(point), np.quantile(np.concatenate(rows), [0.025, 0.975]).tolist()


def run(a_root, output, protocol_path):
    from .multicohort_report import write_report

    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    transitions, samples, rosters, cohort_metadata = build_data(a_root, protocol)
    waves = protocol["final_training_waves"] + [protocol["final_wave"]]
    per_wave = wave_filter(transitions, samples, rosters, waves)
    early = pd.concat(
        [
            per_wave[wave][0].loc[
                lambda t: t.week_to.le(
                    protocol["selection_calendar_cap"].get(wave, protocol["week_max"])
                )
            ]
            for wave in protocol["selection_train_waves"]
        ],
        ignore_index=True,
    )
    validation = per_wave[protocol["selection_wave"]][1]
    check(
        not set(early.id_student).intersection(validation.id_student),
        "Student overlap in chronological validation",
    )
    validation_scores, validation_by_cohort, selected = choose_model(early, validation, protocol)
    output.mkdir(parents=True, exist_ok=True)
    (output / "locked_selection.json").write_text(
        json.dumps(selected, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # The functional form and strength are fixed before refitting or scoring October 2014.
    history = pd.concat(
        [per_wave[wave][0] for wave in protocol["final_training_waves"]], ignore_index=True
    )
    fff = protocol["previously_examined_module"]
    historic_fff = history.loc[history.code_module.eq(fff)]
    fitted_multi = fit(history, protocol)
    fitted_fff = fit(historic_fff, protocol)
    predictions = per_wave[protocol["final_wave"]][1].copy().sort_values(KEY).reset_index(drop=True)
    check(
        not set(history.id_student).intersection(predictions.id_student),
        "Student overlap with final set",
    )
    check(
        not predictions.duplicated(KEY).any()
        and predictions.y_true.isin([0, 1]).all()
        and predictions.horizon_end_week.eq(
            predictions.prediction_week + protocol["horizon_weeks"]
        ).all(),
        "Invalid keys or dates in final samples",
    )
    for baseline, model, fitted in (
        ("A_MULTI", "TIME_MULTI", fitted_multi),
        ("A_FFF_HIST", "TIME_FFF_HIST", fitted_fff),
    ):
        predictions[baseline] = predict(fitted, predictions, selected["shape"], 0, protocol)
        predictions[model] = predict(
            fitted, predictions, selected["shape"], selected["lambda"], protocol
        )
    np.testing.assert_array_equal(
        predictions.TIME_MULTI,
        predict(
            fitted_multi,
            predictions.assign(y_true=1 - predictions.y_true),
            selected["shape"],
            selected["lambda"],
            protocol,
        ),
    )
    metrics = score(predictions, COHORT)
    weekly = score(predictions, COHORT + ["prediction_week"])
    primary_predictions = predictions.loc[~predictions.code_module.eq(fff)]
    primary = metrics.loc[~metrics.code_module.eq(fff)]
    macro_scores = primary.groupby("model_id").brier_score.mean().to_dict()
    delta, interval = paired_macro_interval(primary_predictions, protocol, "TIME_MULTI", "A_MULTI")
    breadth_delta, breadth_interval = paired_macro_interval(
        primary_predictions, protocol, "TIME_MULTI", "TIME_FFF_HIST"
    )
    np.testing.assert_allclose(
        delta, macro_scores["TIME_MULTI"] - macro_scores["A_MULTI"], atol=1e-13, rtol=0
    )
    main = primary.pivot(index="code_module", columns="model_id", values="brier_score")
    summary = {
        "selected_candidate": selected["candidate_id"],
        "selected": selected,
        "n_selection_train_cohorts": len(early[COHORT].drop_duplicates()),
        "n_train_cohorts": len(history[COHORT].drop_duplicates()),
        "n_train_transitions": len(history),
        "n_fff_training_cohorts": len(historic_fff[COHORT].drop_duplicates()),
        "n_fff_training_transitions": len(historic_fff),
        "n_validation_cohorts": len(validation[COHORT].drop_duplicates()),
        "n_final_cohorts": len(predictions[COHORT].drop_duplicates()),
        "primary_n_cohorts": len(main),
        "primary_n_students": int(primary_predictions.id_student.nunique()),
        "primary_n_origins": len(primary_predictions),
        "primary_macro_scores": macro_scores,
        "primary_macro_delta": delta,
        "primary_macro_ci": interval,
        "primary_n_improved": int(main.TIME_MULTI.lt(main.A_MULTI).sum()),
        "supplementary_breadth_delta": breadth_delta,
        "supplementary_breadth_ci": breadth_interval,
    }
    cohorts = cohort_metadata.copy()
    for wave, (t, p) in per_wave.items():
        for rows, col in ((t, "usable_transitions"), (p, "usable_origins")):
            counts = rows.groupby("code_module").size()
            mask = cohorts.code_presentation.eq(wave)
            cohorts.loc[mask, col] = (
                cohorts.loc[mask, "code_module"].map(counts).fillna(0).astype(int)
            )
    for name, frame in (
        ("validation_metrics", validation_scores),
        ("validation_by_cohort", validation_by_cohort),
        ("metrics_2014J", metrics),
        ("weekly_metrics_2014J", weekly),
        ("predictions_2014J", predictions),
        ("cohort_audit", cohorts),
    ):
        frame.to_csv(output / f"{name}.csv", index=False)
    raw = a_root / "data/raw"
    manifest = summary | {
        "protocol_sha256": hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
        "software": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "sklearn": sklearn.__version__,
        },
        "inputs_sha256": {},
    }
    for name in ("courses", "studentInfo", "studentRegistration", "studentVle"):
        with (raw / f"{name}.csv").open("rb") as f:
            manifest["inputs_sha256"][f"{name}.csv"] = hashlib.file_digest(f, "sha256").hexdigest()
    (output / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_report(output, validation_scores, metrics, summary, weekly, protocol, cohorts)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Outputs: {output}")
