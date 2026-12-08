"""Build presentation-level OULAD inputs using A's state and risk-set rules."""

from pathlib import Path

import numpy as np
import pandas as pd


COURSE_COLUMNS = ["code_module", "code_presentation"]
SAMPLE_COLUMNS = [
    "id_student",
    "prediction_week",
    "horizon_end_week",
    "state_base",
    "phase_at_origin",
    "y_true",
]
TRANSITION_COLUMNS = [
    "id_student",
    "week_from",
    "week_to",
    "state_from",
    "state_to",
    "phase_to",
]


def _select_course(frame, module, presentation):
    return frame.loc[frame.code_module.eq(module) & frame.code_presentation.eq(presentation)]


def _read_course(raw, table, columns, module, presentation):
    frame = pd.read_csv(raw / f"{table}.csv", usecols=COURSE_COLUMNS + columns, na_values=["?"])
    return _select_course(frame, module, presentation)[columns]


def roster(a_root, presentation, module="FFF"):
    """Return the raw roster before any label or risk-set exclusions."""
    raw = Path(a_root) / "data" / "raw"
    students = _read_course(raw, "studentInfo", ["id_student"], module, presentation)
    if students.empty or students.id_student.isna().any() or students.id_student.duplicated().any():
        raise ValueError(f"{module}/{presentation} needs a nonempty, unique student roster")
    return set(students.id_student.astype(int))


def _weekly_visits(raw, resources, students, module, presentation, week_max):
    observed = []
    n_log_rows = 0
    log_columns = ["id_student", "id_site", "date"]
    for chunk in pd.read_csv(
        raw / "studentVle.csv",
        usecols=COURSE_COLUMNS + log_columns,
        na_values=["?"],
        chunksize=500_000,
    ):
        selected = _select_course(chunk, module, presentation)
        n_log_rows += len(selected)
        observed.append(
            selected.loc[
                selected.date.between(0, 7 * week_max) & selected.id_student.isin(students),
                log_columns,
            ]
        )
    if n_log_rows == 0:
        raise ValueError(f"{module}/{presentation} has no VLE log records")
    visits = pd.concat(observed, ignore_index=True)
    visits["week"] = np.ceil(visits.date.clip(lower=1) / 7).astype(int)
    visits = visits[["id_student", "week", "id_site"]].drop_duplicates()
    planned_week = visits.id_site.map(resources.set_index("id_site").week_from)
    visits["planned"] = visits.week.eq(planned_week)
    counts = visits.groupby(["id_student", "week"], as_index=False).planned.agg(
        planned_visits="sum", total_visits="size"
    )
    return counts, n_log_rows


def build_cohort(a_root, presentation, exclude_ids, config):
    """Return labeled forecast rows, adjacent transitions, calendar and audit counts."""
    raw = Path(a_root) / "data" / "raw"
    module = config["code_module"]
    first_week = config["week_min"]
    last_week = config["week_max"]
    origin_min = config["prediction_week_min"]
    origin_max = config["prediction_week_max"]
    horizon = config["horizon_weeks"]
    if horizon < 1 or not 1 <= first_week <= origin_min <= origin_max <= last_week - horizon:
        raise ValueError("Prediction origins must have complete windows in the observation period")

    def read_course(table, columns):
        return _read_course(raw, table, columns, module, presentation)

    course = read_course("courses", ["module_presentation_length"])
    if len(course) != 1 or not course.module_presentation_length.ge(7 * last_week).all():
        raise ValueError(f"{module}/{presentation} cannot supply the full observation period")
    info = read_course("studentInfo", ["id_student", "final_result"])
    if info.empty or info.id_student.isna().any() or info.id_student.duplicated().any():
        raise ValueError(f"{module}/{presentation} needs a nonempty, unique student roster")
    dates = read_course(
        "studentRegistration", ["id_student", "date_registration", "date_unregistration"]
    )
    students = info.merge(dates, on="id_student", how="left", validate="one_to_one")
    overlap = students.id_student.isin(set(exclude_ids))
    unmatched = students.loc[~overlap]
    missing_registration = unmatched.date_registration.isna()
    conflicting_result = unmatched.final_result.eq("Withdrawn").ne(
        unmatched.date_unregistration.notna()
    )
    bad_dates = missing_registration | conflicting_result
    eligible = unmatched.loc[~bad_dates, ["id_student", "date_registration", "date_unregistration"]]
    if eligible.empty:
        raise ValueError(f"{module}/{presentation} has no eligible students after exclusions")

    assessments = read_course("assessments", ["id_assessment", "assessment_type", "date"])
    deadlines = assessments.loc[
        assessments.assessment_type.eq(config["assessment_type"]) & assessments.date.notna()
    ].sort_values(["date", "id_assessment"])
    if deadlines.empty or deadlines.id_assessment.duplicated().any():
        raise ValueError(f"{module}/{presentation} needs a unique dated assessment schedule")
    deadline_weeks = np.ceil(deadlines.date.to_numpy() / 7).astype(int)
    week_index = pd.RangeIndex(first_week, last_week + 1, name="week")
    in_deadline_window = (
        np.abs(week_index.to_numpy()[:, None] - deadline_weeks) <= config["deadline_window_weeks"]
    ).any(axis=1)
    calendar = pd.Series(
        np.where(in_deadline_window, "deadline", "ordinary"), index=week_index, name="phase"
    )

    resources = read_course("vle", ["id_site", "week_from"])
    if resources.empty or resources.id_site.isna().any() or resources.id_site.duplicated().any():
        raise ValueError(f"{module}/{presentation} needs a unique VLE resource map")
    plan_counts = resources.groupby("week_from").size()
    visits, n_log_rows = _weekly_visits(
        raw, resources, eligible.id_student, module, presentation, last_week
    )
    weekly = pd.MultiIndex.from_product(
        [sorted(eligible.id_student), week_index], names=["id_student", "week"]
    ).to_frame(index=False)
    weekly = weekly.merge(eligible, on="id_student", validate="many_to_one")
    weekly = weekly.merge(visits, on=["id_student", "week"], how="left", validate="one_to_one")
    total = weekly.total_visits.fillna(0)
    planned = weekly.planned_visits.fillna(0)
    available = weekly.week.map(plan_counts).fillna(0)
    # After E0→EE and A0→AE, nonplanned visits only distinguish 00 from 0E.
    weekly["state_base"] = np.select(
        [total.eq(0), planned.eq(0), planned.eq(available)], ["00", "0E", "AE"], default="EE"
    )
    week_end = 7 * weekly.week
    withdrawn = weekly.date_unregistration.le(week_end)
    weekly.loc[withdrawn, "state_base"] = config["absorbing_state"]
    at_risk = weekly.date_registration.le(week_end) & ~withdrawn

    samples = weekly.loc[at_risk & weekly.week.between(origin_min, origin_max)].copy()
    samples = samples.rename(columns={"week": "prediction_week"})
    samples["horizon_end_week"] = samples.prediction_week + horizon
    samples["phase_at_origin"] = samples.prediction_week.map(calendar)
    samples["y_true"] = (
        samples.date_unregistration.gt(7 * samples.prediction_week)
        & samples.date_unregistration.le(7 * samples.horizon_end_week)
    ).astype(int)
    samples = samples[SAMPLE_COLUMNS].sort_values(
        ["id_student", "prediction_week"], ignore_index=True
    )

    weekly["state_to"] = weekly.groupby("id_student", sort=False).state_base.shift(-1)
    transitions = weekly.loc[at_risk & weekly.week.lt(last_week)].copy()
    transitions = transitions.rename(columns={"week": "week_from", "state_base": "state_from"})
    transitions["week_to"] = transitions.week_from + 1
    transitions["phase_to"] = transitions.week_to.map(calendar)
    transitions = transitions[TRANSITION_COLUMNS].sort_values(
        ["id_student", "week_from"], ignore_index=True
    )
    if transitions.state_to.isna().any():
        raise RuntimeError("An adjacent transition lacks a destination state")

    audit = {
        "code_module": module,
        "code_presentation": presentation,
        "course_length_days": int(course.module_presentation_length.iloc[0]),
        "n_registered": int(len(students)),
        "n_overlap_excluded": int(overlap.sum()),
        "n_bad_dates_excluded": int(bad_dates.sum()),
        "n_missing_registration_after_overlap": int(missing_registration.sum()),
        "n_withdrawal_date_conflicts_after_overlap": int(conflicting_result.sum()),
        "n_eligible": int(len(eligible)),
        "n_students_with_predictions": int(samples.id_student.nunique()),
        "n_predictions": int(len(samples)),
        "n_positive": int(samples.y_true.sum()),
        "n_transitions": int(len(transitions)),
        "n_vle_log_rows": int(n_log_rows),
        "n_vle_resources": int(len(resources)),
        "last_planned_week": int(plan_counts.index.max()) if not plan_counts.empty else None,
        "deadline_days": [int(day) for day in deadlines.date],
        "deadline_weeks": deadline_weeks.tolist(),
        "deadline_window_weeks": int(config["deadline_window_weeks"]),
        "phase_deadline_weeks": calendar.index[calendar.eq("deadline")].tolist(),
    }
    return samples, transitions, calendar, audit
