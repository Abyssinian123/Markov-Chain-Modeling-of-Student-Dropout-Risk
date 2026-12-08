"""Fit the locked weekly-hazard models and evaluate historical transfer."""

import json
from ..common import require, file_sha256 as sha256
import platform

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from .external_cohort import build_external


MODELS = ("A_BASE", "B_DEADLINE", "B_TIME", "B_TIME_DEADLINE")
PHASES = ("ordinary", "deadline")
KEY = ["id_student", "prediction_week"]
PREDICTION_COLUMNS = KEY + ["horizon_end_week", "state_base", "y_true"]
FEATURE_NAMES = ("state_0E", "state_EE", "state_AE", "target_week_2", "target_week_scaled")
CONTRASTS = (
    ("B_DEADLINE", "A_BASE"),
    ("B_TIME", "A_BASE"),
    ("B_TIME_DEADLINE", "A_BASE"),
    ("B_TIME_DEADLINE", "B_TIME"),
)


def reference_data(root, protocol):
    output = root / "outputs"
    names = {
        "manifest": "run/run_manifest.json",
        "transitions": "data/transition_samples.csv",
        "samples": "data/prediction_samples.csv",
        "calendar": "data/week_calendar.csv",
        "all_students": "data/student_metadata_reproduction.csv",
        "a_matrix": "baseline/transition_probabilities.csv",
    }
    paths = {name: output / relative for name, relative in names.items()}
    cfg = json.loads(paths["manifest"].read_text(encoding="utf-8"))["config"]
    for name in (
        "code_module",
        "horizon_weeks",
        "week_min",
        "week_max",
        "assessment_type",
        "deadline_window_weeks",
        "deadline_week_reference",
    ):
        require(cfg[name] == protocol[name], f"Source configuration mismatch: {name}")
    require(
        cfg["code_presentation"] == protocol["source_presentation"]
        and cfg["base_state_order"] == protocol["states"],
        "Source course/state mismatch",
    )
    transitions = (
        pd.read_csv(paths["transitions"], dtype={"state_from": str, "state_to": str})
        .query("split == 'train'")
        .copy()
    )
    samples = (
        pd.read_csv(paths["samples"], dtype={"state_base": str})
        .query("split == 'train'")
        .reset_index(drop=True)
    )
    calendar = pd.read_csv(paths["calendar"]).set_index("week").phase
    ids = set(pd.read_csv(paths["all_students"], usecols=["id_student"]).id_student)
    require(
        transitions.week_to.eq(transitions.week_from + 1).all()
        and transitions.week_to.map(calendar).eq(transitions.phase_to).all()
        and not transitions.duplicated(["id_student", "week_from"]).any(),
        "Training transitions must use unique consecutive weeks and the destination phase",
    )
    require(
        set(transitions.id_student) <= ids and set(samples.id_student) <= ids,
        "Training students missing from source roster",
    )
    verify_samples(samples, calendar, protocol)
    return cfg, transitions, samples, calendar, ids, paths


def verify_samples(samples, calendar, protocol):
    require(
        not samples.empty and not samples.duplicated(KEY).any(),
        "Prediction sample keys are empty or duplicated",
    )
    require(
        samples.y_true.isin([0, 1]).all()
        and samples.state_base.isin(protocol["states"][:-1]).all()
        and samples.prediction_week.map(calendar).eq(samples.phase_at_origin).all(),
        "Invalid prediction labels, states or phases",
    )
    require(
        samples.horizon_end_week.eq(samples.prediction_week + protocol["horizon_weeks"]).all()
        and samples.prediction_week.ge(protocol["week_min"]).all()
        and samples.horizon_end_week.le(protocol["week_max"]).all(),
        "Incomplete prediction horizons",
    )


def counts_for(rows, states):
    return (
        pd.crosstab(rows.state_from, rows.state_to)
        .reindex(index=states, columns=states, fill_value=0)
        .to_numpy(dtype=float)
    )


def normalize(counts, fallback):
    total = counts.sum(axis=1, keepdims=True)
    return np.divide(counts, total, out=fallback.copy(), where=total > 0)


def design(state_index, week, phase, protocol, include_deadline):
    terms = [
        np.eye(4)[state_index, 1:],
        week == protocol["early_destination_week"],
        (week - protocol["week_center"]) / protocol["week_scale"],
    ]
    if include_deadline:
        terms.append(phase == "deadline")
    return np.column_stack(terms)


def fit(rows, protocol):
    states = protocol["states"]
    require(
        len(states) == 5
        and states[-1] == "Withdrawn"
        and set(rows.state_from) <= set(states[:-1])
        and set(rows.state_to) <= set(states),
        "Invalid training state space",
    )
    pooled_counts = counts_for(rows, states)
    require(
        pooled_counts.sum() == len(rows) and len(rows) > 0,
        "Lost transitions while counting pooled data",
    )
    row_prior = pooled_counts.sum(axis=0) / len(rows)
    fallback = np.tile(row_prior, (len(states), 1))
    fallback[-1] = np.eye(len(states))[-1]
    pooled = normalize(pooled_counts, fallback)
    phase_counts = {
        phase: counts_for(rows.loc[rows.phase_to.eq(phase)], states) for phase in PHASES
    }
    np.testing.assert_array_equal(
        phase_counts["ordinary"] + phase_counts["deadline"], pooled_counts
    )
    phase_matrices = {phase: normalize(count, pooled) for phase, count in phase_counts.items()}

    survivors = pooled_counts[:-1, :-1]
    require(survivors.sum() > 0, "No conditional activity transitions")
    survivor_prior = np.tile(survivors.sum(axis=0) / survivors.sum(), (len(states) - 1, 1))
    activity = normalize(survivors, survivor_prior)
    row_states = pd.Categorical(rows.state_from, categories=states[:-1]).codes
    week, phase = rows.week_to.to_numpy(), rows.phase_to.to_numpy()
    y = rows.state_to.eq(states[-1]).to_numpy(dtype=int)
    require(np.unique(y).size == 2, "Hazard training requires both observed outcomes")

    regressions = {}
    for model, include in (("B_TIME", False), ("B_TIME_DEADLINE", True)):
        model_fit = LogisticRegression(
            C=protocol["logistic_C"],
            solver=protocol["logistic_solver"],
            tol=protocol["logistic_tol"],
            max_iter=protocol["logistic_max_iter"],
        )
        model_fit.fit(design(row_states, week, phase, protocol, include), y)
        require(
            int(model_fit.n_iter_.max()) < protocol["logistic_max_iter"],
            "Weekly hazard solver did not converge",
        )
        regressions[model] = model_fit
    return pooled, phase_matrices, activity, regressions


def predict_matrix(models, calendar, protocol):
    pooled, by_phase, activity, regressions = models
    matrices = {}
    for week, phase in calendar.items():
        matrices[week] = {"A_BASE": pooled, "B_DEADLINE": by_phase[phase]}
        for name, regression in regressions.items():
            predictors = design(
                np.arange(4),
                np.full(4, week),
                np.full(4, phase),
                protocol,
                name == "B_TIME_DEADLINE",
            )
            hazard = regression.predict_proba(predictors)[:, 1]
            p = np.zeros((5, 5))
            p[:4, :4] = (1 - hazard[:, None]) * activity
            p[:4, 4] = hazard
            p[4, 4] = 1
            matrices[week][name] = p
        for p in matrices[week].values():
            require(
                np.isfinite(p).all()
                and (p >= 0).all()
                and np.array_equal(p[-1], np.eye(5)[-1])
                and np.allclose(p.sum(axis=1), 1, rtol=0, atol=1e-12),
                "Invalid transition matrix or absorbing row",
            )
    return matrices


def predict(samples, matrices, protocol):
    keys = samples[PREDICTION_COLUMNS].copy()
    states = protocol["states"][:-1]
    risk = {model: {} for model in MODELS}
    horizons = keys[["prediction_week", "horizon_end_week"]].drop_duplicates()
    for week, end in horizons.itertuples(index=False):
        for model in MODELS:
            chain = np.eye(5)
            q = np.eye(4)
            for target in range(week + 1, end + 1):
                p = matrices[target][model]
                chain = chain @ p
                q = q @ p[:-1, :-1]
            rates = chain[:-1, -1]
            np.testing.assert_allclose(rates, 1 - q.sum(axis=1), atol=1e-12, rtol=0)
            risk[model].update({(week, state): rate for state, rate in zip(states, rates)})
    for model in MODELS:
        keys[model] = [risk[model][w, s] for w, s in zip(keys.prediction_week, keys.state_base)]
        require(keys[model].between(0, 1).all(), "Invalid four-week prediction")
    return keys


def cross_validation(samples, transitions, calendar, protocol):
    folds = GroupKFold(
        n_splits=protocol["cv_n_splits"], shuffle=True, random_state=protocol["cv_seed"]
    )
    validation_outputs = []
    for fold, (train_idx, val_idx) in enumerate(folds.split(samples, groups=samples.id_student), 1):
        validation = samples.iloc[val_idx]
        validation_ids = validation.id_student.unique()
        require(
            not samples.iloc[train_idx].id_student.isin(validation_ids).any(),
            "Student overlap between CV training and validation",
        )
        training = transitions.loc[~transitions.id_student.isin(validation_ids)]
        learned = fit(training, protocol)
        matrices = predict_matrix(learned, calendar, protocol)
        validation_outputs.append(predict(validation, matrices, protocol).assign(fold=fold))
    result = pd.concat(validation_outputs).sort_values(KEY).reset_index(drop=True)
    pd.testing.assert_frame_equal(
        result[PREDICTION_COLUMNS],
        samples[PREDICTION_COLUMNS].sort_values(KEY).reset_index(drop=True),
    )
    return result


def score(preds, evaluation, group_col=None):
    grouped = [(None, preds)] if group_col is None else preds.groupby(group_col)
    rows = []
    for group, frame in grouped:
        baseline_loss = ((frame.A_BASE - frame.y_true) ** 2).mean()
        for model in MODELS:
            loss = (frame[model] - frame.y_true) ** 2
            brier = loss.mean()
            row = {
                "evaluation": evaluation,
                "model_id": model,
                "n_samples": len(frame),
                "n_students": frame.id_student.nunique(),
                "n_positive": int(frame.y_true.sum()),
                "observed_rate": frame.y_true.mean(),
                "mean_predicted_risk": frame[model].mean(),
                "brier_score": brier,
                "student_weighted_brier": loss.groupby(frame.id_student).mean().mean(),
                "delta_brier": brier - baseline_loss,
            }
            if group_col is not None:
                row[group_col] = group
            rows.append(row)
    return pd.DataFrame(rows)


def intervals(transfer, protocol):
    losses = transfer[list(MODELS)].sub(transfer.y_true, axis=0).pow(2)
    group_losses = losses.groupby(transfer.id_student).sum()
    group_sizes = transfer.groupby("id_student").size().to_numpy()
    difference = np.column_stack(
        [group_losses[model] - group_losses[reference] for model, reference in CONTRASTS]
    )
    rng = np.random.default_rng(protocol["bootstrap_seed"])
    reps = protocol["bootstrap_reps"]
    draws = []
    for start in range(0, reps, 200):
        choices = rng.integers(len(group_sizes), size=(min(200, reps - start), len(group_sizes)))
        denominator = group_sizes[choices].sum(axis=1)
        draws.append(difference[choices].sum(axis=1) / denominator[:, None])
    lo, hi = np.quantile(np.concatenate(draws), [0.025, 0.975], axis=0)
    return pd.DataFrame(
        {
            "model_id": [pair[0] for pair in CONTRASTS],
            "reference_model": [pair[1] for pair in CONTRASTS],
            "delta_brier": difference.sum(axis=0) / group_sizes.sum(),
            "ci_low": lo,
            "ci_high": hi,
        }
    )


def coefficients_for(learned):
    rows = []
    for name, regression in learned[-1].items():
        features = FEATURE_NAMES + (
            ("target_week_near_deadline",) if name == "B_TIME_DEADLINE" else ()
        )
        terms = ("intercept",) + features
        beta = np.r_[regression.intercept_, regression.coef_.ravel()]
        rows.extend(
            {"model_id": name, "term": label, "coefficient": value}
            for label, value in zip(terms, beta)
        )
    return pd.DataFrame(rows)


def long_predictions(preds):
    keep = PREDICTION_COLUMNS + (["fold"] if "fold" in preds else [])
    return preds.melt(id_vars=keep, value_vars=MODELS, var_name="model_id", value_name="p_pred")


def run(a_root, output, protocol_path):
    from .hazard_report import make_report

    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    require(
        protocol["early_destination_week"] == 2, "Coefficient schema expects the locked week-2 term"
    )
    cfg, transitions, samples, source_calendar, reference_ids, reference_paths = reference_data(
        a_root, protocol
    )
    cv = cross_validation(samples, transitions, source_calendar, protocol)
    learned = fit(transitions, protocol)
    a_matrix = pd.read_csv(reference_paths["a_matrix"], dtype={"state_from": str}).set_index(
        "state_from"
    )
    require(
        a_matrix.index.tolist() == a_matrix.columns.tolist() == protocol["states"],
        "Frozen A matrix state order differs",
    )
    np.testing.assert_allclose(learned[0], a_matrix, atol=1e-12, rtol=0)

    external, calendar, audit = build_external(
        a_root, reference_ids, cfg, presentation=protocol["transfer_presentation"]
    )
    require(not external.id_student.isin(reference_ids).any(), "Cross-presentation student overlap")
    verify_samples(external, calendar, protocol)
    day_schedule = audit["tma_schedule"]
    audit.update(
        n_registered=audit["n_raw_students"],
        n_overlap_excluded=audit["n_overlap_students"],
        n_invalid_dates_excluded=audit["n_label_excluded_students"]
        - (audit["n_overlap_students"] - audit["n_eligible_overlap_students"]),
        n_eligible=audit["n_eligible_students"],
        deadline_days=[row["deadline_day"] for row in day_schedule],
    )
    matrices = predict_matrix(learned, calendar, protocol)
    transfer = predict(external, matrices, protocol)
    reversed_labels = external.assign(y_true=1 - external.y_true)
    np.testing.assert_array_equal(
        transfer[list(MODELS)], predict(reversed_labels, matrices, protocol)[list(MODELS)]
    )
    comparisons = intervals(transfer, protocol)
    external_metrics = score(transfer, "2013J_transfer")
    bounds = comparisons.loc[
        comparisons.reference_model.eq("A_BASE"), ["model_id", "ci_low", "ci_high"]
    ]
    external_metrics = external_metrics.merge(
        bounds, on="model_id", how="left", validate="one_to_one"
    )
    external_metrics.loc[external_metrics.model_id.eq("A_BASE"), ["ci_low", "ci_high"]] = 0
    cv_metrics = score(cv, "2014J_train_cv").assign(ci_low=np.nan, ci_high=np.nan)
    metrics = pd.concat([cv_metrics, external_metrics], ignore_index=True)
    weekly = pd.concat(
        [
            score(cv, "2014J_train_cv", "prediction_week"),
            score(transfer, "2013J_transfer", "prediction_week"),
        ],
        ignore_index=True,
    )
    fold_metrics = score(cv, "2014J_train_cv", "fold")
    coefficients = coefficients_for(learned)

    output.mkdir(parents=True, exist_ok=True)
    tables = {
        "metrics": metrics,
        "weekly_metrics": weekly,
        "fold_metrics": fold_metrics,
        "paired_comparisons_2013J": comparisons,
        "hazard_coefficients": coefficients,
        "predictions_cross_validation": long_predictions(cv),
        "predictions_2013J_transfer": long_predictions(transfer),
    }
    for name, frame in tables.items():
        frame.to_csv(output / f"{name}.csv", index=False)
    state_order = protocol["states"][:-1]
    pd.DataFrame(learned[2], index=state_order, columns=state_order).rename_axis(
        "state_from"
    ).to_csv(output / "conditional_activity_matrix.csv")
    hazards = [
        {
            "target_week": week,
            "phase": calendar.loc[week],
            "model_id": model,
            "state_from": state,
            "p_next_week_withdrawal": rate,
        }
        for week, by_model in matrices.items()
        for model in MODELS
        for state, rate in zip(state_order, by_model[model][:-1, -1])
    ]
    pd.DataFrame(hazards).to_csv(output / "weekly_hazards_2013J.csv", index=False)
    (output / "external_cohort_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    raw_paths = [
        a_root / "data/raw" / f"{name}.csv"
        for name in (
            "assessments",
            "courses",
            "studentInfo",
            "studentRegistration",
            "studentVle",
            "vle",
        )
    ]
    manifest = {
        "protocol_sha256": sha256(protocol_path),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "inputs_sha256": {
            path.relative_to(a_root).as_posix(): sha256(path)
            for path in (*reference_paths.values(), *raw_paths)
        },
        "source_training_students_with_transitions": int(transitions.id_student.nunique()),
        "source_training_students_with_origins": int(samples.id_student.nunique()),
        "source_training_transitions": len(transitions),
        "source_cv_origins": len(cv),
        "external_cohort": audit,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    make_report(output, metrics, weekly, fold_metrics, audit, coefficients, protocol)
    print(
        metrics[["evaluation", "model_id", "n_samples", "brier_score", "delta_brier"]].to_string(
            index=False
        )
    )
    print(f"Results: {output}")
