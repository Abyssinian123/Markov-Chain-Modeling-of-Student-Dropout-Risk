"""Evaluate frozen, portable Markov models on two further FFF presentations."""

import json
from ..common import require as check, file_sha256 as digest

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression

from .cohort_transfer_data import build_cohort, roster


KEY = ["id_student", "prediction_week", "horizon_end_week", "state_base", "y_true"]
ACCESS = ["00", "Active", "Withdrawn"]
TO_ACCESS = {state: "Active" for state in ("0E", "EE", "AE")}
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


def read_reference(a_root, previous_root, protocol):
    from . import hazard as previous

    previous_protocol = json.loads((a_root / "configs/hazard.json").read_text(encoding="utf-8"))
    for name in (
        "code_module",
        "source_presentation",
        "week_min",
        "week_max",
        "horizon_weeks",
        "deadline_window_weeks",
        "assessment_type",
        "states",
        "logistic_C",
        "logistic_solver",
        "logistic_max_iter",
        "logistic_tol",
    ):
        check(previous_protocol[name] == protocol[name], f"Original B protocol differs at {name}")
    check(
        previous_protocol["week_center"] == protocol["progress_center"]
        and previous_protocol["week_scale"] == protocol["progress_scale"]
        and previous_protocol["early_destination_week"] == 2,
        "Original B time feature settings cannot be reproduced",
    )
    _, training, _, _, ids, paths = previous.reference_data(a_root, previous_protocol)
    source = protocol["source_presentation"]
    check(ids == roster(a_root, source, protocol["code_module"]), "Source roster differs")
    known = previous.fit(training, previous_protocol)
    saved = pd.read_csv(previous_root / "hazard_coefficients.csv")
    rebuilt = previous.coefficients_for(known)
    pd.testing.assert_frame_equal(rebuilt, saved, atol=1e-12, rtol=0)
    return previous, previous_protocol, known, training, ids, paths


def design(state, week, phase, states, protocol, spike, deadline):
    inner = len(states) - 1
    terms = [
        np.eye(inner)[state, 1:],
        (week - protocol["progress_center"]) / protocol["progress_scale"],
    ]
    if spike:
        terms.append(week == 2)
    if deadline:
        terms.append(phase == "deadline")
    return np.column_stack(terms)


def train_parts(training, states):
    counts = (
        pd.crosstab(training.state_from, training.state_to)
        .reindex(index=states, columns=states, fill_value=0)
        .to_numpy()
    )
    check(
        counts.sum() == len(training) and counts[-1].sum() == 0,
        "Invalid transitions for the selected state space",
    )
    sizes = counts[:-1].sum(axis=1, keepdims=True)
    check((sizes > 0).all(), "Each nonabsorbing state needs training transitions")
    homogeneous = np.zeros_like(counts, dtype=float)
    homogeneous[:-1] = counts[:-1] / sizes
    homogeneous[-1, -1] = 1
    survivor_counts = counts[:-1, :-1]
    total = survivor_counts.sum(axis=1, keepdims=True)
    check((total > 0).all(), "Each state needs a continuing-activity row")
    return homogeneous, survivor_counts / total


def train_hazard(training, states, protocol, *, spike=False, deadline=False):
    s = pd.Categorical(training.state_from, categories=states[:-1]).codes
    check((s >= 0).all(), "Invalid hazard origin state")
    y = training.state_to.eq(states[-1]).to_numpy(dtype=int)
    check(np.unique(y).size == 2, "Missing hazard training outcome")
    model = LogisticRegression(
        C=protocol["logistic_C"],
        solver=protocol["logistic_solver"],
        max_iter=protocol["logistic_max_iter"],
        tol=protocol["logistic_tol"],
    )
    x = design(
        s,
        training.week_to.to_numpy(),
        training.phase_to.to_numpy(),
        states,
        protocol,
        spike,
        deadline,
    )
    model.fit(x, y)
    check(model.n_iter_.max() < protocol["logistic_max_iter"], "Hazard fit did not converge")
    return model, spike, deadline


def assemble_hazard(regression, activity, states, protocol, week, phase):
    model, spike, deadline = regression
    count = len(states) - 1
    x = design(
        np.arange(count),
        np.full(count, week),
        np.full(count, phase),
        states,
        protocol,
        spike,
        deadline,
    )
    hazard = model.predict_proba(x)[:, 1]
    p = np.zeros((count + 1, count + 1))
    p[:count, :count] = (1 - hazard[:, None]) * activity
    p[:count, count] = hazard
    p[count, count] = 1
    return p


def build_models(training, pooled, protocol):
    states = protocol["states"]
    access = pooled.assign(
        state_from=pooled.state_from.replace(TO_ACCESS), state_to=pooled.state_to.replace(TO_ACCESS)
    )
    access_a, access_m = train_parts(access, ACCESS)
    pooled_a, pooled_m = train_parts(pooled, states)
    _, single_m = train_parts(training, states)
    hazards = {
        "TIME_LINEAR_SINGLE": (train_hazard(training, states, protocol), single_m, states),
        "TIME_POOL_SPIKE": (train_hazard(pooled, states, protocol, spike=True), pooled_m, states),
        "TIME_POOL": (train_hazard(pooled, states, protocol), pooled_m, states),
        "TIME_PHASE_POOL": (
            train_hazard(pooled, states, protocol, deadline=True),
            pooled_m,
            states,
        ),
        "TIME_ACCESS_POOL": (train_hazard(access, ACCESS, protocol), access_m, ACCESS),
    }
    return pooled_a, access_a, hazards


def by_week(previous, previous_protocol, known, learned, calendar, protocol):
    reference = previous.predict_matrix(known, calendar, previous_protocol)
    pooled_a, access_a, hazards = learned
    matrices = {}
    for week, phase in calendar.items():
        a = reference[week]
        matrices[week] = {
            "A_SINGLE": a["A_BASE"],
            "B_DEADLINE_SINGLE": a["B_DEADLINE"],
            "B_TIME_SINGLE": a["B_TIME"],
            "A_POOL": pooled_a,
            "A_ACCESS_POOL": access_a,
        }
        for model, (fit, activity, states) in hazards.items():
            matrices[week][model] = assemble_hazard(fit, activity, states, protocol, week, phase)
        for p in matrices[week].values():
            np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-12, rtol=0)
            check(
                (p >= 0).all() and np.array_equal(p[-1], np.eye(len(p))[-1]),
                "Invalid weekly probability matrix",
            )
    return matrices


def predict(samples, matrices, protocol):
    result = samples[KEY].copy()
    check(
        not result.duplicated(["id_student", "prediction_week"]).any()
        and result.y_true.isin([0, 1]).all(),
        "Duplicate prediction origin or invalid labels",
    )
    check(
        result.horizon_end_week.eq(result.prediction_week + protocol["horizon_weeks"]).all()
        and result.prediction_week.between(
            protocol["prediction_week_min"], protocol["prediction_week_max"]
        ).all()
        and result.horizon_end_week.le(protocol["week_max"]).all(),
        "Incomplete four-week window",
    )
    for model in MODELS:
        activity = model in ("A_ACCESS_POOL", "TIME_ACCESS_POOL")
        states = ACCESS if activity else protocol["states"]
        start = result.state_base.replace(TO_ACCESS) if activity else result.state_base
        risks = {}
        for week, end in (
            result[["prediction_week", "horizon_end_week"]]
            .drop_duplicates()
            .itertuples(index=False)
        ):
            value = np.zeros(len(states) - 1)
            chain = np.eye(len(states))
            for target in range(end, week, -1):
                p = matrices[target][model]
                value = p[:-1, -1] + p[:-1, :-1] @ value
                chain = p @ chain
            np.testing.assert_allclose(value, chain[:-1, -1], atol=1e-12, rtol=0)
            risks.update({(week, s): p for s, p in zip(states[:-1], value)})
        result[model] = [risks[w, s] for w, s in zip(result.prediction_week, start)]
        check(result[model].between(0, 1).all(), "Invalid prediction probability")
    return result


def score(preds, presentation, weekly=False):
    sets = preds.groupby("prediction_week") if weekly else [(None, preds)]
    rows = []
    for week, frame in sets:
        for model in MODELS:
            loss = (frame[model] - frame.y_true) ** 2
            row = {
                "presentation": presentation,
                "model_id": model,
                "n_students": int(frame.id_student.nunique()),
                "n_samples": len(frame),
                "n_positive": int(frame.y_true.sum()),
                "observed_rate": frame.y_true.mean(),
                "mean_predicted_risk": frame[model].mean(),
                "brier_score": loss.mean(),
                "student_weighted_brier": loss.groupby(frame.id_student).mean().mean(),
            }
            if weekly:
                row["prediction_week"] = week
            rows.append(row)
    return pd.DataFrame(rows)


def compare(prediction, presentation, protocol):
    pairs = [("TIME_POOL", "A_POOL")] + [tuple(pair) for pair in protocol["supporting_contrasts"]]
    losses = prediction[list(MODELS)].sub(prediction.y_true, axis=0).pow(2)
    totals = losses.groupby(prediction.id_student).sum()
    n = prediction.groupby("id_student").size().to_numpy()
    d = np.column_stack([totals[model] - totals[base] for model, base in pairs])
    rng = np.random.default_rng(protocol["bootstrap_seed"])
    replicates = protocol["bootstrap_reps"]
    chunks = []
    for start in range(0, replicates, 200):
        draw = rng.integers(len(n), size=(min(200, replicates - start), len(n)))
        chunks.append(d[draw].sum(axis=1) / n[draw].sum(axis=1)[:, None])
    lo, hi = np.quantile(np.concatenate(chunks), [0.025, 0.975], axis=0)
    return pd.DataFrame(
        {
            "presentation": presentation,
            "model_id": [pair[0] for pair in pairs],
            "reference_model": [pair[1] for pair in pairs],
            "delta_brier": d.sum(axis=0) / n.sum(),
            "ci_low": lo,
            "ci_high": hi,
        }
    )


def run(a_root, previous_root, output, protocol_path):
    from .transfer_report import write_report

    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    protocol["absorbing_state"] = protocol["states"][-1]
    previous, old_protocol, known, training, ids, inputs = read_reference(
        a_root, previous_root, protocol
    )
    extra = protocol["pooled_additional_presentation"]
    _, other_training, _, source_audit = build_cohort(a_root, extra, ids, protocol)
    check(not other_training.id_student.isin(ids).any(), "Overlapping development students")
    pooled = pd.concat([training, other_training], ignore_index=True)
    learned = build_models(training, pooled, protocol)

    # Freeze all fitted objects before opening either target cohort.
    module = protocol["code_module"]
    holdouts = [protocol["primary_holdout"], protocol["secondary_holdout"]]
    excluded = ids | roster(a_root, extra, module)
    audits = {
        protocol["source_presentation"]: {
            "n_training_students": training.id_student.nunique(),
            "n_transitions": len(training),
        },
        extra: source_audit,
    }
    totals, weekly, comparisons, prediction_files = [], [], [], {}
    for presentation in holdouts:
        data, _, calendar, audit = build_cohort(a_root, presentation, excluded, protocol)
        check(not data.id_student.isin(excluded).any(), "Overlapping target student")
        matrices = by_week(previous, old_protocol, known, learned, calendar, protocol)
        prediction = predict(data, matrices, protocol)
        reversed_labels = predict(data.assign(y_true=1 - data.y_true), matrices, protocol)
        np.testing.assert_array_equal(prediction[list(MODELS)], reversed_labels[list(MODELS)])
        totals.append(score(prediction, presentation))
        weekly.append(score(prediction, presentation, weekly=True))
        comparisons.append(compare(prediction, presentation, protocol))
        prediction_files[presentation] = prediction
        audits[presentation] = audit
        excluded |= roster(a_root, presentation, module)

    metrics = pd.concat(totals, ignore_index=True)
    weekly = pd.concat(weekly, ignore_index=True)
    comparisons = pd.concat(comparisons, ignore_index=True)
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in (
        ("metrics", metrics),
        ("weekly_metrics", weekly),
        ("paired_comparisons", comparisons),
        *((f"predictions_{p}", frame) for p, frame in prediction_files.items()),
    ):
        frame.to_csv(output / f"{name}.csv", index=False)
    raw_files = [
        a_root / "data/raw" / f"{table}.csv"
        for table in (
            "courses",
            "assessments",
            "studentInfo",
            "studentRegistration",
            "vle",
            "studentVle",
        )
    ]
    manifest = {
        "protocol_sha256": digest(protocol_path),
        "previous_protocol_sha256": digest(a_root / "configs/hazard.json"),
        "previous_runner_sha256": digest(a_root / "src/dropout_markov/experiments/hazard.py"),
        "input_sha256": {
            p.relative_to(a_root).as_posix(): digest(p) for p in (*inputs.values(), *raw_files)
        },
        "versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "sklearn": sklearn.__version__,
        },
        "pooled_n_training_students": int(pooled.id_student.nunique()),
        "pooled_n_transitions": len(pooled),
        "cohorts": audits,
    }
    (output / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_report(output, metrics, comparisons, weekly, audits, protocol)
    print(comparisons.to_string(index=False))
    print(f"Outputs: {output}")
