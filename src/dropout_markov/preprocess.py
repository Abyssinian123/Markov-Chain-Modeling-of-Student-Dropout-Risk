import numpy as np
import pandas as pd
from .common import activity_week, date_week, save_csv

RAW_STATES = ["00", "0E", "E0", "EE", "A0", "AE", "Withdrawn"]
BASE_MAP = {
    "00": "00",
    "0E": "0E",
    "E0": "EE",
    "EE": "EE",
    "A0": "AE",
    "AE": "AE",
    "Withdrawn": "Withdrawn",
}


def unique_visits(logs, vle):
    """Exactly R join-plan then unique(), BEFORE dropping id_site."""
    plan = vle[["id_site", "activity_type", "week_from"]].rename(
        columns={"week_from": "planned_week"}
    )
    if plan.id_site.duplicated().any():
        raise ValueError("R id_site-only join is ambiguous for this course")
    reality = logs.loc[logs.date.ge(0), ["id_student", "id_site", "date"]].copy()
    reality["week"] = activity_week(reality.date)
    reality = reality.drop(columns="date")
    combined = reality.merge(
        plan, on="id_site", how="left", validate="many_to_one"
    ).drop_duplicates()
    combined["planned"] = combined.week.eq(combined.planned_week.fillna(-1))
    return combined


def activity_grid(visits, vle, student_ids, max_week):
    plan_counts = vle.groupby("week_from", dropna=True).size()
    grid = pd.MultiIndex.from_product(
        [sorted(student_ids), range(1, max_week + 1)], names=["id_student", "week"]
    ).to_frame(index=False)
    v = visits.loc[visits.week.between(1, max_week)]
    counts = (
        v.groupby(["id_student", "week", "planned"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=[False, True], fill_value=0)
    )
    counts.columns = ["visited_other_resources", "visited_planned_resources"]
    grid = grid.merge(
        counts.reset_index(), how="left", on=["id_student", "week"], validate="one_to_one"
    )
    cols = ["visited_other_resources", "visited_planned_resources"]
    grid[cols] = grid[cols].fillna(0).astype(int)
    grid["planned_resources"] = grid.week.map(plan_counts).fillna(0).astype(int)
    p, o = grid.visited_planned_resources, grid.visited_other_resources
    # Never call 0/0 complete. Missing Y and N from R spread(fill=0) correspond to count zero.
    first = np.where(p.eq(0), "0", np.where(p.eq(grid.planned_resources), "A", "E"))
    grid["activity_state"] = np.char.add(first, np.where(o.eq(0), "0", "E"))
    return grid


def build_weekly(tables, cfg, root):
    vle, logs = tables["vle"], tables["studentVle"]
    max_plan = int(vle.week_from.max())
    if max_plan != cfg["week_max"]:
        raise ValueError("strict REPRO week_max must equal maximum week_from")
    students = tables["studentInfo"][["id_student", "final_result"]].merge(
        tables["studentRegistration"][["id_student", "date_registration", "date_unregistration"]],
        on="id_student",
        how="left",
        validate="one_to_one",
    )
    tma = tables["assessments"].loc[
        tables["assessments"].assessment_type.eq(cfg["assessment_type"])
    ]
    first_id = int(tma.iloc[0].id_assessment)  # source file order, exactly the R .[1]
    first = tables["studentAssessment"].loc[tables["studentAssessment"].id_assessment.eq(first_id)]
    if first.id_student.duplicated().any():
        raise ValueError("first assessment join would multiply R rows; inspect duplicates")
    students = students.merge(
        first[["id_student", "score", "date_submitted", "is_banked"]].rename(
            columns={"score": "first_assessment_score", "date_submitted": "first_assessment_day"}
        ),
        on="id_student",
        how="left",
        validate="one_to_one",
    )
    students["first_assessment_submitted"] = students.first_assessment_score.notna().astype(int)
    students["withdrawal_week"] = date_week(students.date_unregistration)
    students["prediction_exclusion_reason"] = ""
    students.loc[students.date_registration.isna(), "prediction_exclusion_reason"] = (
        "missing_registration_date"
    )
    # Outcome is used only to audit contradictory event ascertainment, never as a feature.
    conflict = students.final_result.eq("Withdrawn").ne(students.date_unregistration.notna())
    students.loc[conflict, "prediction_exclusion_reason"] = "withdrawal_date_outcome_conflict"
    students["prediction_eligible"] = students.prediction_exclusion_reason.eq("")
    visits = unique_visits(logs, vle)
    weekly = activity_grid(visits, vle, students.id_student, max_plan).merge(
        students, on="id_student", how="left", validate="many_to_one"
    )
    withdrawn = weekly.withdrawal_week.notna() & weekly.week.ge(weekly.withdrawal_week)
    weekly["state_raw"] = weekly.activity_state.mask(withdrawn.fillna(False), "Withdrawn")
    weekly["state_base"] = weekly.state_raw.map(BASE_MAP)
    weekly["state"] = weekly.state_raw
    weekly["is_at_risk"] = (
        weekly.prediction_eligible
        & weekly.date_registration.le(7 * weekly.week)
        & (weekly.date_unregistration.isna() | weekly.date_unregistration.gt(7 * weekly.week))
    ).astype(int)
    save_csv(students, root / "outputs/data/student_metadata_reproduction.csv")
    plan = (
        vle.groupby("week_from")
        .size()
        .rename("planned_resources")
        .reset_index()
        .rename(columns={"week_from": "week"})
    )
    # Intermediate visits stay in memory for leakage checks instead of another disk copy.
    stats = {
        "resources": len(vle),
        "raw_logs": len(logs),
        "pre_course_logs": int(logs.date.lt(0).sum()),
        "nonnegative_logs": int(logs.date.ge(0).sum()),
        "unique_resource_week_visits_all_weeks": len(visits),
        "unique_visits_weeks_1_29": int(visits.week.le(max_plan).sum()),
        "students_before_rare_filter": len(students),
        "weekly_rows_before_rare_filter": len(weekly),
        "first_assessment_id": first_id,
        "missing_registration_dates": int(students.date_registration.isna().sum()),
        "withdrawal_date_outcome_conflicts": int(conflict.sum()),
        "withdrawal_day_zero_or_negative": int(students.date_unregistration.le(0).sum()),
        "missing_plan_weeks": sorted(set(range(1, max_plan + 1)) - set(plan.week.astype(int))),
        "course_length_days": int(tables["courses"].iloc[0].module_presentation_length),
        "first_assessment_latest_submission_day": int(first.date_submitted.max()),
        "first_assessment_after_week4": int(first.date_submitted.gt(28).sum()),
        "post_withdrawal_log_rows": int(
            logs.merge(
                students[["id_student", "date_unregistration"]],
                on="id_student",
                validate="many_to_one",
            )
            .eval("date >= date_unregistration")
            .sum()
        ),
    }
    schedule = tables["assessments"][["id_assessment", "assessment_type", "date", "weight"]].rename(
        columns={"date": "deadline_day"}
    )
    schedule["deadline_week"] = date_week(schedule.deadline_day)
    return weekly, students, visits, schedule, stats
