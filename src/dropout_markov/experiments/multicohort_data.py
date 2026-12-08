"""Build unified weekly OULAD states for all module presentations."""

from pathlib import Path

import numpy as np
import pandas as pd


COHORT = ["code_module", "code_presentation"]
ENROLLMENT = COHORT + ["id_student"]
STATES = np.array(["00", "Active", "Withdrawn"], dtype=object)
BASE_COLUMNS = ENROLLMENT + ["course_days"]
TRANSITION_COLUMNS = ENROLLMENT + ["week_from", "week_to", "state_from", "state_to", "course_days"]
SAMPLE_COLUMNS = ENROLLMENT + [
    "prediction_week",
    "horizon_end_week",
    "state_base",
    "y_true",
    "course_days",
]


def _read(raw, table, columns):
    return pd.read_csv(raw / f"{table}.csv", usecols=columns, na_values=["?"])


def _read_enrollments(raw, end_day):
    courses = _read(raw, "courses", COHORT + ["module_presentation_length"]).rename(
        columns={"module_presentation_length": "course_days"}
    )
    if courses[COHORT].isna().any().any() or not courses.course_days.ge(end_day).all():
        raise ValueError("Every presentation needs course keys and a complete observation horizon")
    students = _read(raw, "studentInfo", ENROLLMENT + ["final_result"])
    if students[ENROLLMENT].isna().any().any():
        raise ValueError("An enrollment key is missing from studentInfo")
    registrations = _read(
        raw, "studentRegistration", ENROLLMENT + ["date_registration", "date_unregistration"]
    )
    students = students.merge(registrations, on=ENROLLMENT, how="left", validate="one_to_one")
    students = students.merge(courses, on=COHORT, how="left", validate="many_to_one")
    if students.course_days.isna().any() or len(students[COHORT].drop_duplicates()) != len(courses):
        raise ValueError("Course roster does not match the presentation list")
    students = students.sort_values(ENROLLMENT, ignore_index=True)
    students["bad_date"] = students.date_registration.isna() | students.final_result.eq(
        "Withdrawn"
    ).ne(students.date_unregistration.notna())
    return students


def _read_activity(raw, students, last_week):
    # Map each valid log to one Boolean enrollment-week cell across all chunks.
    lookup = students[ENROLLMENT].assign(enrollment_row=np.arange(len(students)))
    activity = np.zeros((len(students), last_week), dtype=bool)
    per_chunk_counts = []
    for chunk in pd.read_csv(
        raw / "studentVle.csv",
        usecols=ENROLLMENT + ["date", "sum_click"],
        chunksize=500_000,
        na_values=["?"],
    ):
        chunk["in_window"] = chunk.date.between(0, 7 * last_week)
        chunk["positive_in_window"] = chunk.in_window & chunk.sum_click.gt(0)
        chunk["nonpositive_click"] = chunk.sum_click.le(0)
        chunk["missing_click"] = chunk.sum_click.isna()
        chunk["missing_log_date"] = chunk.date.isna()
        tally = chunk.groupby(COHORT, sort=False).agg(
            n_vle_log_rows=("date", "size"),
            n_vle_log_rows_in_window=("in_window", "sum"),
            n_positive_vle_log_rows_in_window=("positive_in_window", "sum"),
            n_nonpositive_click_log_rows=("nonpositive_click", "sum"),
            n_missing_click_log_rows=("missing_click", "sum"),
            n_missing_vle_date_log_rows=("missing_log_date", "sum"),
        )
        per_chunk_counts.append(tally)

        observed = chunk.loc[chunk.positive_in_window, ENROLLMENT + ["date"]].merge(
            lookup, on=ENROLLMENT, how="left", validate="many_to_one"
        )
        if observed.enrollment_row.isna().any():
            raise ValueError("A qualifying VLE log has no matching student enrollment")
        week = np.ceil(observed.date.clip(lower=1).to_numpy() / 7).astype(int)
        activity[observed.enrollment_row.to_numpy(dtype=int), week - 1] = True

    counts = pd.concat(per_chunk_counts).groupby(level=COHORT, sort=True).sum()
    return activity, counts


def build_data(a_root, protocol):
    """Return transition rows, forecasts, raw student rosters and cohort metadata."""
    raw = Path(a_root) / "data" / "raw"
    first_week = int(protocol.get("week_min", 1))
    last_week = int(protocol.get("week_max", 29))
    first_origin = int(protocol.get("prediction_week_min", 1))
    last_origin = int(protocol.get("prediction_week_max", 25))
    horizon = int(protocol.get("horizon_weeks", 4))
    if horizon < 1 or not 1 <= first_week <= first_origin <= last_origin <= last_week - horizon:
        raise ValueError("Prediction origins must have complete windows in the observation period")

    students = _read_enrollments(raw, 7 * last_week)
    rosters = {
        str(presentation): set(rows.id_student.astype(int))
        for presentation, rows in students.groupby("code_presentation", sort=True)
    }
    activity, log_counts = _read_activity(raw, students, last_week)
    weeks = np.arange(1, last_week + 1)
    week_end_days = 7 * weeks
    withdrawal_days = students.date_unregistration.to_numpy()
    has_withdrawn = withdrawal_days[:, None] <= week_end_days
    at_risk = (
        ~students.bad_date.to_numpy()[:, None]
        & (students.date_registration.to_numpy()[:, None] <= week_end_days)
        & ~has_withdrawn
    )
    states = activity.astype(np.int8)
    states[has_withdrawn] = 2

    transition_row, transition_week_index = np.nonzero(
        at_risk & (weeks >= first_week) & (weeks < last_week)
    )
    transitions = students.iloc[transition_row][BASE_COLUMNS].reset_index(drop=True)
    transitions["week_from"] = weeks[transition_week_index]
    transitions["week_to"] = transitions.week_from + 1
    transitions["state_from"] = STATES[states[transition_row, transition_week_index]]
    transitions["state_to"] = STATES[states[transition_row, transition_week_index + 1]]
    transitions = transitions[TRANSITION_COLUMNS]

    sample_row, sample_week_index = np.nonzero(
        at_risk & (weeks >= first_origin) & (weeks <= last_origin)
    )
    samples = students.iloc[sample_row][BASE_COLUMNS].reset_index(drop=True)
    samples["prediction_week"] = weeks[sample_week_index]
    samples["horizon_end_week"] = samples.prediction_week + horizon
    samples["state_base"] = STATES[states[sample_row, sample_week_index]]
    sample_withdrawal_days = withdrawal_days[sample_row]
    samples["y_true"] = (
        (sample_withdrawal_days > 7 * samples.prediction_week.to_numpy())
        & (sample_withdrawal_days <= 7 * samples.horizon_end_week.to_numpy())
    ).astype(int)
    samples = samples[SAMPLE_COLUMNS]

    resources = _read(raw, "vle", COHORT + ["id_site"])
    if (
        resources[COHORT + ["id_site"]].isna().any().any()
        or resources.duplicated(COHORT + ["id_site"]).any()
    ):
        raise ValueError("VLE resource keys must be unique within a course presentation")
    cohort_metadata = (
        students.assign(active_weeks=activity.sum(axis=1))
        .groupby(COHORT, sort=True)
        .agg(
            n_registered=("id_student", "size"),
            n_bad_dates=("bad_date", "sum"),
            course_days=("course_days", "first"),
            n_active_enrollment_weeks=("active_weeks", "sum"),
        )
    )
    cohort_metadata["n_eligible"] = cohort_metadata.n_registered - cohort_metadata.n_bad_dates
    resource_counts = resources.groupby(COHORT).size().rename("n_vle_resources")
    cohort_metadata = cohort_metadata.join(log_counts).join(resource_counts)
    if cohort_metadata.isna().any().any():
        raise ValueError("Each course presentation needs VLE logs and resource records")
    return transitions, samples, rosters, cohort_metadata.reset_index()
