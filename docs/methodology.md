# Methodology / 方法与评价协议

## Original reconstruction

The starting point is [Kuzilek et al. (2018)](https://doi.org/10.1007/978-3-319-98572-5_13) and the author's [R companion](https://people.ciirc.cvut.cz/~kuziljak/post/2018_04_12_student_behaviour_analysis/). The original states and P1/P2/P3 analyses belong to those authors. This repository provides a Python reimplementation and separately labeled prediction experiments.

Use FFF/2014J. Exclude activity dates below zero; map day zero to week one and use `ceil(max(day,1)/7)` for visits. A resource is recommended in `week_from`; `week_to` is not expanded. Distinct resource-week visits are counted, rather than clicks or distinct activity types. Build the complete 1–29-week grid. Known withdrawal covers its week and all subsequent weeks; its week uses `ceil(day/7)` without the activity-day-zero adjustment.

| State component | Meaning |
| --- | --- |
| First character `0` / `E` / `A` | None / some / all scheduled resources visited |
| Second character `0` / `E` | No / some other resources visited |
| `Withdrawn` | Recorded formal withdrawal; absorbing |

Zero recommended resources plus zero visits is `00`, never “all completed.” Strict reproduction removes entire students ever in E0/A0. P1 uses weeks 1–29; P2/P3 use weeks 5–29 grouped by nonmissing score for the first TMA in input order. Late submissions exist, so this grouping is descriptive and cannot be assumed known at week five.

Estimate P by row-normalized adjacent transition counts. With transient block Q and absorbing block R:

```text
N = (I − Q)^−1
expected absorption time = N 1
absorption probability = N R
four-week withdrawal risk = 1 − e_state Q^4 1
```

Only unrounded matrices enter calculation. Infinite-horizon results assume the same transitions continue indefinitely; they are not observed final-outcome probabilities.

## Shared student holdout

`configs/reproduction.json` fixes an 80/20 student split, seed 42. The prediction state space maps E0 to EE and A0 to AE, retaining eligible students regardless of future rare activity. Students with contradictory withdrawal/outcome information or missing registration dates are excluded from prediction eligibility, but retained in descriptive records. This is retrospective label ascertainment.

At origin t, include registered students not yet formally withdrawn; require t+4 ≤ 29. The binary target is `7t < withdrawal_day ≤ 7(t+4)`. The interval is open at the origin and closed at its end. Features are current activity state and, for extensions, past inactivity or known schedule/time terms. Final results, assessment outcomes and future withdrawal dates do not enter prediction functions. Future dates are used to construct targets and audit eligibility.

Fit only the training students' legal transitions, allowing their complete 29-week histories. A transient row with no observations falls back to pooled training transitions. `B_DEADLINE` instead uses the matched A row for an unobserved phase row; absorbing rows are fixed. Tests and runtime checks cover these boundaries.

- `B_DEADLINE`: scheduled TMA deadline week ±1. The matrix for each **destination week** enters the chronological product P(t+1)…P(t+4).
- `INACTIVITY`: split `00` into 1, 2, 3+ consecutive at-risk weeks without activity. Pre-registration, activity, withdrawal, and student changes reset streaks. Sparse fallback preserves legal streak transitions.

Primary loss averages Brier squared errors over origins. Student-weighted loss averages each student's errors first. The two weighting schemes answer different questions because early withdrawals contribute fewer origins.

## Additional experiments

`hazard.json`: fit a logistic one-step withdrawal hazard using current state, target week trend, and an early-week indicator, optionally deadline phase. Conditional activity transitions allocate survivor mass. Five-fold GroupKFold uses only the original A training students. FFF/2013J transfer excludes all source-roster IDs. It is a retrospective transfer study, with a source presentation later than the target; it is not chronological validation. Its internal CV was motivated by exploratory diagnostics.

`transfer.json`: compare single-source and pooled J-offering training, early-week ablations, and an alternative three-state access definition on FFF/2014B and 2013B. Exclude complete earlier analysis rosters as specified in the protocol. Report both targets and all contrasts; these models are not selected on a purported untouched prospective test.

`multicohort.json`: use three states (`00`, `Active`, `Withdrawn`) and progress `7 * target_week / course_days`. Tune linear/hinge hazard shape and shrinkage on 2014B using 2013B/2013J history; cap 2013J tuning transitions at destination week 13. Refit fixed choices on the 15 earlier offerings and evaluate 2014J. Select `linear_0.50` under the supplied protocol. Exclude recurring IDs based on **complete raw rosters**, including people with no usable earlier prediction record. Keep different module enrollments within one wave.

Each training offering receives equal total transition weight. Main scores average per-origin Brier within each of six non-FFF 2014J offerings, then weight offerings equally. Previously examined FFF is supplementary. The seven final offerings are new presentations of known modules, not entirely unseen subjects. Nominal wave chronology and the week-13 cap are an approximation; exact deployment-time availability was not established.

## Uncertainty and limitations

Paired bootstrap uses 5,000 replicates, seed 4102. It resamples whole students, jointly across final modules when needed, keeping fitted models fixed. Intervals reflect conditional student sampling, not retraining, future-offering variation or model-search uncertainty. Secondary ablations are exploratory and have no multiplicity adjustment. Small score changes need practical assessment beyond an interval excluding zero.

No causal inference, fairness validation or educational intervention trial is implemented. Formal withdrawal dates can differ from actual disengagement. Missingness, retrospective eligibility screening, survivor risk sets and curriculum-dependent state measurement limit generalization. A broad training pool does not uniformly improve results: the supplementary FFF-history time model scores better than `TIME_MULTI` on the reported macro comparison.

中文：原论文贡献、描述性重建和新增预测任务应分别署名和解释。共同留出实验为回顾性验证；部分迁移实验并非时间前瞻。宏平均、多起点平均和学生平均不能混用；区间不包含模型重拟合和未来批次变化，也不证明干预有效。
