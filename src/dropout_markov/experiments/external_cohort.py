"""Prepare a separate OULAD presentation for historical transfer validation."""

from pathlib import Path

import numpy as np
import pandas as pd


COURSE_KEYS = ["code_module", "code_presentation"]
MISSING_VALUES = ["?"]
OUTPUT_COLUMNS = [
    "id_student",
    "prediction_week",
    "horizon_end_week",
    "state_base",
    "phase_at_origin",
    "y_true",
]


def build_external(a_root: Path, reference_ids, cfg, presentation="2013J"):
    """Rebuild an external risk set with the same weekly-state rules as A."""
    raw = Path(a_root) / "data" / "raw"
    module = cfg["code_module"]
    week_min = cfg["week_min"]
    week_max = cfg["week_max"]
    horizon = cfg["horizon_weeks"]
    origin_min = cfg["prediction_week_min"]
    origin_max = min(cfg["prediction_week_max"], week_max - horizon)
    if not week_min <= origin_min <= origin_max or horizon < 1:
        raise ValueError("External cohort needs complete observation windows")
    if presentation == cfg["code_presentation"]:
        raise ValueError("External cohort must use a different presentation")

    def select_course(frame):
        return frame.loc[frame.code_module.eq(module) & frame.code_presentation.eq(presentation)]

    def read_course(table, columns):
        frame = pd.read_csv(
            raw / f"{table}.csv", usecols=COURSE_KEYS + columns, na_values=MISSING_VALUES
        )
        return select_course(frame)[columns]

    course = read_course("courses", ["module_presentation_length"])
    if len(course) != 1 or course.module_presentation_length.iloc[0] < 7 * week_max:
        raise ValueError(f"{module}/{presentation} cannot supply the full observation period")
    info = read_course("studentInfo", ["id_student", "final_result"])
    dates = read_course(
        "studentRegistration", ["id_student", "date_registration", "date_unregistration"]
    )
    students = info.merge(dates, on="id_student", how="left", validate="one_to_one")
    if students.empty:
        raise ValueError(f"{module}/{presentation} has no student records")
    missing_registration = students.date_registration.isna()
    date_conflict = students.final_result.eq("Withdrawn").ne(students.date_unregistration.notna())
    bad_label = missing_registration | date_conflict
    overlaps = students.id_student.isin(set(reference_ids))
    eligible = students.loc[~bad_label & ~overlaps]
    if eligible.empty:
        raise ValueError("External cohort has no eligible students outside the source presentation")

    resources = read_course("vle", ["id_site", "week_from"])
    if resources.empty or resources.id_site.duplicated().any():
        raise ValueError("External cohort needs a unique plan mapping for VLE resources")
    plan_counts = resources.groupby("week_from").size()
    schedule = read_course("assessments", ["id_assessment", "assessment_type", "date"])
    tma = schedule.loc[
        schedule.assessment_type.eq(cfg["assessment_type"]) & schedule.date.notna()
    ].sort_values(["date", "id_assessment"])
    if tma.empty:
        raise ValueError("External cohort has no dated assessments of the requested type")
    deadline_weeks = np.ceil(tma.date.to_numpy() / 7).astype(int)
    weeks = pd.RangeIndex(week_min, week_max + 1, name="week")
    near_deadline = (
        np.abs(weeks.to_numpy()[:, None] - deadline_weeks) <= cfg["deadline_window_weeks"]
    ).any(axis=1)
    calendar = pd.Series(np.where(near_deadline, "deadline", "ordinary"), index=weeks, name="phase")

    raw_log_rows = 0
    log_frames = []
    for chunk in pd.read_csv(
        raw / "studentVle.csv",
        usecols=COURSE_KEYS + ["id_student", "id_site", "date"],
        chunksize=500_000,
        na_values=MISSING_VALUES,
    ):
        selected = select_course(chunk)
        raw_log_rows += len(selected)
        observed = selected.loc[
            selected.date.between(0, 7 * origin_max)
            & selected.id_student.isin(eligible.id_student),
            ["id_student", "id_site", "date"],
        ]
        log_frames.append(observed)
    visits = pd.concat(log_frames, ignore_index=True)
    visits["prediction_week"] = np.ceil(visits.date.clip(lower=1) / 7).astype(int)
    visits = visits[["id_student", "prediction_week", "id_site"]].drop_duplicates()
    planned_week = visits.id_site.map(resources.set_index("id_site").week_from)
    visits["planned"] = visits.prediction_week.eq(planned_week)
    counts = visits.groupby(["id_student", "prediction_week"]).planned.agg(
        planned_visits="sum", total_visits="size"
    )

    grid = pd.MultiIndex.from_product(
        [sorted(eligible.id_student), range(origin_min, origin_max + 1)],
        names=["id_student", "prediction_week"],
    ).to_frame(index=False)
    grid = grid.merge(eligible, on="id_student", validate="many_to_one")
    origin_day = 7 * grid.prediction_week
    observed_at_origin = grid.date_registration.le(origin_day) & (
        grid.date_unregistration.isna() | grid.date_unregistration.gt(origin_day)
    )
    samples = grid.loc[observed_at_origin].merge(
        counts.reset_index(),
        on=["id_student", "prediction_week"],
        how="left",
        validate="one_to_one",
    )
    planned = samples.planned_visits.fillna(0)
    total = samples.total_visits.fillna(0)
    available = samples.prediction_week.map(plan_counts).fillna(0)
    # In A, E0 maps to EE and A0 maps to AE. Visits outside the plan only distinguish 00/0E.
    samples["state_base"] = np.select(
        [total.eq(0), planned.eq(0), planned.eq(available)], ["00", "0E", "AE"], default="EE"
    )
    samples["phase_at_origin"] = samples.prediction_week.map(calendar)
    samples["horizon_end_week"] = samples.prediction_week + horizon
    samples["y_true"] = samples.date_unregistration.between(
        7 * samples.prediction_week + 1, 7 * samples.horizon_end_week
    ).astype(int)
    samples = samples[OUTPUT_COLUMNS].sort_values(
        ["id_student", "prediction_week"], ignore_index=True
    )

    audit = {
        "code_module": module,
        "code_presentation": presentation,
        "course_length_days": int(course.module_presentation_length.iloc[0]),
        "n_raw_students": int(len(students)),
        "n_raw_vle_logs": int(raw_log_rows),
        "n_vle_resources": int(len(resources)),
        "last_planned_week": int(plan_counts.index.max()) if not plan_counts.empty else None,
        "n_missing_registration": int(missing_registration.sum()),
        "n_withdrawal_date_outcome_conflicts": int(date_conflict.sum()),
        "n_label_excluded_students": int(bad_label.sum()),
        "n_eligible_before_removing_overlap": int((~bad_label).sum()),
        "n_overlap_students": int(overlaps.sum()),
        "n_eligible_overlap_students": int((~bad_label & overlaps).sum()),
        "n_eligible_students": int(len(eligible)),
        "n_prediction_students": int(samples.id_student.nunique()),
        "n_predictions": int(len(samples)),
        "n_positive": int(samples.y_true.sum()),
        "tma_schedule": [
            {"id_assessment": int(assessment), "deadline_day": int(day), "deadline_week": int(week)}
            for assessment, day, week in zip(tma.id_assessment, tma.date, deadline_weeks)
        ],
        "deadline_weeks": sorted(set(deadline_weeks.tolist())),
        "phase_deadline_weeks": calendar.index[calendar.eq("deadline")].tolist(),
    }
    return samples, calendar, audit
