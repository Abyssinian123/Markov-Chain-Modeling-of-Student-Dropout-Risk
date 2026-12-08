"""Mathematical, relational and adversarial leakage checks; failures stop delivery."""

import numpy as np
import pandas as pd
from .common import save_csv, fingerprints
from .markov import count_transitions, estimate
from .preprocess import unique_visits, activity_grid
from .prediction import risk_from_matrix


def validate(
    weekly, students, visits, tables, transitions, samples, pred, p, models, cfg, root, raw_before
):
    results = []

    def check(name, ok, detail=""):
        results.append(dict(check=name, passed=bool(ok), detail=str(detail)))
        if not ok:
            save_csv(pd.DataFrame(results), root / "outputs/run/quality_checks.csv")
            raise AssertionError(name + ": " + str(detail))

    check("weekly_primary_key", not weekly.duplicated(["id_student", "week"]).any())
    check(
        "complete_29_week_grid",
        weekly.groupby("id_student")
        .week.apply(lambda x: list(x) == list(range(1, cfg["week_max"] + 1)))
        .all(),
    )
    check(
        "continuous_adjacent_transitions", transitions.week_to.eq(transitions.week_from + 1).all()
    )
    from_key = weekly[["id_student", "week", "state_base"]].rename(
        columns={"week": "week_from", "state_base": "state_from"}
    )
    to_key = weekly[["id_student", "week", "state_base"]].rename(
        columns={"week": "week_to", "state_base": "state_to"}
    )
    chk = transitions.merge(
        from_key, on=["id_student", "week_from", "state_from"], how="inner", validate="many_to_one"
    ).merge(to_key, on=["id_student", "week_to", "state_to"], how="inner", validate="many_to_one")
    check("no_cross_student_transitions", len(chk) == len(transitions))
    check(
        "resource_counts_bounded",
        weekly.visited_planned_resources.le(weekly.planned_resources).all(),
    )
    check(
        "no_00_division_as_complete",
        weekly.loc[weekly.planned_resources.eq(0)].activity_state.isin(["00", "0E"]).all(),
    )
    check(
        "withdrawal_never_reversed",
        not weekly.groupby("id_student")
        .state_raw.apply(lambda s: ((s == "Withdrawn").astype(int).diff().fillna(0) < 0).any())
        .any(),
    )
    for name, mp in [("A_BASE", p)] + [(n, m["p"]) for n, m in models.items()]:
        check(
            name + "_nonnegative_stochastic",
            np.isfinite(mp).all().all()
            and mp.ge(0).all().all()
            and np.allclose(mp.sum(axis=1), 1, atol=1e-12),
        )
        check(name + "_absorbing", np.array_equal(mp.iloc[-1].to_numpy(), np.eye(len(mp))[-1]))
    for name, m in models.items():
        eye = np.eye(len(m["q"]))
        check(name + "_fundamental_identity", np.allclose((eye - m["q"]) @ m["n"], eye, atol=1e-10))
        check(
            name + "_fundamental_recursion", np.allclose(m["n"], eye + m["q"] @ m["n"], atol=1e-10)
        )
        check(
            name + "_absorption_equations",
            np.allclose(m["b"], m["q"] @ m["b"] + m["r"], atol=1e-10)
            and np.allclose(m["b"], 1, atol=1e-10),
        )
        check(name + "_expected_time", np.allclose(m["t"], 1 + m["q"] @ m["t"], atol=1e-10))
    tr = set(weekly.loc[weekly.split.eq("train"), "id_student"])
    te = set(weekly.loc[weekly.split.eq("test"), "id_student"])
    check("student_split_disjoint", not tr & te)
    check("one_split_per_student", weekly.groupby("id_student").split.nunique().eq(1).all())
    check(
        "all_predictions_in_unit_interval",
        pred.p_pred.between(0, 1).all() and pred.p_pred.notna().all(),
    )
    check("prediction_key_unique", not samples.duplicated(["id_student", "prediction_week"]).any())
    check("complete_observation_window", samples.horizon_end_week.le(cfg["week_max"]).all())
    event = samples.merge(
        students[["id_student", "date_registration", "date_unregistration"]],
        on="id_student",
        validate="many_to_one",
    )
    check(
        "prediction_risk_set",
        event.date_registration.le(7 * event.prediction_week).all()
        and (
            event.date_unregistration.isna()
            | event.date_unregistration.gt(7 * event.prediction_week)
        ).all(),
    )
    labels = (
        event.date_unregistration.gt(7 * event.prediction_week)
        & event.date_unregistration.le(7 * event.horizon_end_week)
    ).astype(int)
    check("four_week_labels", np.array_equal(labels, event.y_true))
    expected = samples.loc[
        samples.split.eq("test"), ["id_student", "prediction_week", "y_true"]
    ].reset_index(drop=True)
    check(
        "identical_common_test_keys_labels",
        pred[["id_student", "prediction_week", "y_true"]].reset_index(drop=True).equals(expected),
    )
    cnt = count_transitions(transitions.loc[transitions.split.eq("train")], cfg["base_state_order"])
    fit, _ = estimate(cnt, pooled_fallback=True)
    check("fit_from_training_only", np.array_equal(fit, p))
    perturbed = transitions.copy()
    perturbed.loc[perturbed.split.eq("test"), "state_to"] = "Withdrawn"
    alt, _ = estimate(
        count_transitions(perturbed.loc[perturbed.split.eq("train")], cfg["base_state_order"]), True
    )
    check("test_transition_perturbation_invariance", np.array_equal(alt, p))
    # Independently rebuild from daily logs truncated at week 10; no suffix log can change its prefix states.
    t = cfg["prediction_week"]
    prefix = tables["studentVle"].loc[tables["studentVle"].date.le(7 * t)]
    prefix_visits = unique_visits(prefix, tables["vle"])
    prefix_grid = activity_grid(prefix_visits, tables["vle"], students.id_student, t)
    actual = weekly.loc[weekly.week.le(t)]
    check(
        "future_log_deletion_prefix_invariance",
        np.array_equal(prefix_grid.activity_state, actual.activity_state)
        and np.array_equal(prefix_grid.visited_planned_resources, actual.visited_planned_resources)
        and np.array_equal(prefix_grid.visited_other_resources, actual.visited_other_resources),
    )
    poisoned = samples.copy()
    poisoned["final_result"] = "Pass"
    poisoned["date_unregistration"] = -999
    poisoned["first_assessment_submitted"] = 1
    check(
        "forbidden_metadata_prediction_invariance",
        np.array_equal(
            risk_from_matrix(p, poisoned, cfg["horizon_weeks"]),
            risk_from_matrix(p, samples, cfg["horizon_weeks"]),
        ),
    )
    # Every at-risk origin is retained; selection must not depend on future state E0/A0.
    origins = weekly.loc[
        weekly.is_at_risk.eq(1)
        & weekly.week.between(cfg["prediction_week_min"], cfg["prediction_week_max"])
        & weekly.week.add(cfg["horizon_weeks"]).le(cfg["week_max"])
    ]
    check(
        "no_future_trajectory_exclusion",
        len(origins) == len(samples)
        and origins.id_student.nunique() == samples.id_student.nunique(),
    )
    direct = np.linalg.matrix_power(p.to_numpy(), cfg["horizon_weeks"])[:-1, -1]
    formula = 1 - np.linalg.matrix_power(p.iloc[:-1, :-1].to_numpy(), cfg["horizon_weeks"]).sum(
        axis=1
    )
    check("finite_horizon_absorption_two_formulas", np.allclose(direct, formula, atol=1e-12))
    check(
        "raw_files_sha256_unchanged", raw_before == fingerprints((root / "data/raw").glob("*.csv"))
    )
    save_csv(pd.DataFrame(results), root / "outputs/run/quality_checks.csv")
    return pd.DataFrame(results)
