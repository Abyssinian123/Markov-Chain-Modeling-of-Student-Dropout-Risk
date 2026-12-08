# Generated data dictionary / 生成数据字典

These tables are generated locally under `outputs/` and are excluded from Git. Read state columns with `dtype=str` to preserve `00`. Dates are integer offsets from course start, not calendar timestamps. See [methods](methodology.md) for exact inclusion rules.

| File | Key / important fields | Use and information boundary |
| --- | --- | --- |
| `data/student_weekly_states.csv` | `(id_student, week)`; `state_raw`, `state_base`, visit counts, registration/withdrawal dates, `is_at_risk`, `split` | Complete week grid; future dates and withdrawal week are audit/label fields, never model features |
| `data/student_metadata_reproduction.csv` | `id_student`; final result, first-assessment score/submission, `prediction_eligible`, exclusion reason | Descriptive grouping and retrospective label consistency; forbidden as predictive covariates |
| `data/student_split.csv` | `id_student`, `split` | Fixed train/test assignment among date-eligible students; excluded students appear in weekly table |
| `data/assessment_schedule.csv` | `id_assessment`, type, deadline day/week, weight | Known planned TMA schedule |
| `data/week_calendar.csv` | `week`, `phase` | `deadline` for scheduled TMA week ±1, otherwise `ordinary` |
| `data/transition_samples.csv` | `(id_student, week_from, week_to)`; states, `phase_to`, `split` | Adjacent at-risk transitions; only `split=train` is fitted |
| `data/prediction_samples.csv` | `(id_student, prediction_week)`; end week, origin state, phase, `y_true`, `split` | Common four-week origins and labels; `y_true` is the target |
| `baseline/predictions_A_BASE.csv` | model ID, student, origin/end week, `y_true`, `p_pred` | Held-out individual predictions; stays local |
| `inactivity/predictions_INACTIVITY.csv` | same shared origin identity, inactivity state, probability | Held-out inactivity predictions; stays local |
| `*/transition_counts*.csv` | row = source state, column = next state | Aggregate legal transition counts; published only through allowlist |
| `*/transition_probabilities*.csv` | same state order | Row probabilities; last state is absorbing |
| `reproduction/P*/Q.csv`, `R.csv`, `N.csv` | transient/absorbing state axes | Q and R blocks; fundamental matrix N |
| `*/metrics*.csv` | model and evaluation scope; counts, observed rate, mean risk, Brier | Aggregate evaluation; schemas vary by experiment |
| `*/paired_comparisons*.csv` | model/reference, delta, lower/upper interval | Paired loss contrast; bootstrap clusters by student |
| `*/row_diagnostics.csv` | source state, observed denominator, fallback flag | Identify sparse/unobserved rows |
| `multicohort/locked_selection.json` | candidate, shape, lambda, validation score | Selection written before final positive-label comparison; not external preregistration |
| `multicohort/cohort_audit.csv` | module/presentation; counts and duration | Per-offering construction and inclusion audit |
| `run/run_manifest.json` | actual config, versions, raw/reference/source SHA-256 | Reproduction provenance; no raw student data |

`planned_resources` counts resources scheduled for that week. `visited_planned_resources` and `visited_other_resources` count distinct resource-week visits. `is_at_risk=1` requires a known eligible registration and no known formal withdrawal by the origin. `p_pred` is the predicted probability of formal withdrawal in the next four weeks, clipped only for numerical roundoff. `delta_brier = model − matched baseline`, so negative is lower error.

Multicohort and transfer prediction files have their own cohort keys and model probability columns. They are intentionally not concatenated with the shared FFF holdout predictions. Public [results](../results/README.md) include aggregate outputs only.

中文：学生 ID、周表和个体预测只在本地；状态 `00` 必须按字符串读取。未来退课日期、期末成绩、首次作业结果用于标签或描述性核验，不能作为预测特征。
