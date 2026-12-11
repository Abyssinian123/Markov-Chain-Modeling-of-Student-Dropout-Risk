# Markov Chain Modeling of Student Dropout Risk

[中文说明](README.zh-CN.md) · [Methods](docs/methodology.md) · [Reproduction notes](docs/reproduction.md) · [Results](results/README.md) · [Interactive demo](demos/study-guardian/README.md)

A stochastic processes course research project that reconstructs the absorbing Markov chains in **Kuzilek, Vaclavek, Fuglik & Zdrahal (2018)**, then evaluates deadline-dependent transitions, consecutive inactivity states, and time-varying withdrawal hazards on OULAD.

The original paper introduced the behavioral representation and absorbing-chain analysis. The Python implementation, held-out prediction protocol, and extension experiments in this repository are course-project work. This is an independent reproduction; it is not the authors' official implementation or an endorsed release.

## Research scope

| Experiment | Question | Evaluation |
| --- | --- | --- |
| `reproduction` | Can the published P1/P2/P3 models be reconstructed? | FFF/2014J; descriptive reconstruction plus a separate student holdout baseline |
| `deadline` | Do scheduled TMA deadline phases improve four-week risk estimates? | Same held-out students and labels as the baseline |
| `inactivity` | Does splitting no-activity into 1, 2, and 3+ consecutive weeks help? | Same held-out students and labels as the baseline |
| `hazard` | Are week-dependent hazards portable? | Grouped internal CV and retrospective FFF/2013J transfer |
| `transfer` | How sensitive are results to presentation and state definitions? | Retrospective FFF/2014B and FFF/2013B checks |
| `multicohort` | Can relative course progress generalize across offerings? | Historical-wave tuning, then six non-FFF 2014J offerings; FFF reported separately |

The outcome is **recorded formal withdrawal within the next four weeks**, not inactivity, academic failure, or a causal effect of an intervention.

## Quick start

Python **3.11 or 3.12** is recommended; the release was rerun on Python 3.12.4. Direct scientific dependencies are pinned in [requirements.txt](requirements.txt). Allow several minutes and approximately 2 GB of working memory; the activity log is read in chunks. A complete run also repeats several cohort scans.

```bash
git clone https://github.com/Abyssinian123/Markov-Chain-Modeling-of-Student-Dropout-Risk.git
cd Markov-Chain-Modeling-of-Student-Dropout-Risk
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -e .
python scripts/prepare_data.py --download
python run.py
```

If the seven OULAD CSVs already exist in `data/raw/`, use `python scripts/prepare_data.py --check` instead of downloading. Existing data is never overwritten by the downloader. See [data provenance](data/README.md) for the source, license, and exact input hashes.

The full run writes generated files under the ignored `outputs/` directory. It does not need the original PDF or author HTML. Optional source-to-number comparisons require private reference copies; their absence is explicitly recorded as `NOT_RUN` without blocking model reconstruction. [Reference setup](references/README.md) explains the distinction.

Run stages separately:

```bash
python run.py --experiment reproduction
python run.py --experiment deadline
python run.py --experiment inactivity
python run.py --experiment hazard
python run.py --experiment transfer
python run.py --experiment multicohort
python -m unittest discover -s tests -v
```

`deadline`, `inactivity`, and `hazard` consume the reproduction outputs; `transfer` additionally consumes `hazard`. `multicohort` needs only the raw data. Repeated runs replace generated stage outputs. Configurations and seeds are versioned in `configs/`; the reproduction pipeline also supports explicit overrides via `python -m dropout_markov.pipeline --help`.

## Findings

Lower Brier scores indicate smaller probability error. These rows represent two separate evaluation designs:

| Population and model | Brier score | Difference from matched baseline |
| --- | ---: | ---: |
| FFF/2014J student holdout — `A_BASE` | 0.03556332 | — |
| Same holdout — `B_DEADLINE` | 0.03574290 | +0.00017958 |
| Same holdout — `INACTIVITY` | 0.03565461 | +0.00009130 |
| Six non-FFF 2014J offerings — `A_MULTI` | 0.02760424 | — |
| Same six offerings — `TIME_MULTI` | 0.02755026 | −0.00005398 |

The first three models share **426 students, 8,627 origins, and 321 positive origins**. Both simple extensions slightly underperform the baseline on this split. The multi-offering improvement is small: a paired student bootstrap gives a 95% interval of approximately **[−0.00006963, −0.00003824]** for its macro Brier difference. It conditions on fitted models and evaluated offerings; it does not establish intervention effectiveness or uncertainty across future universities. See [results and validation](results/README.md) for all stage metrics and verification status.

![Reconstructed P1 transition matrix](results/figures/P1_heatmap.png)

## Interactive classroom demo

The supplied **学迹守护 / Study Guardian** prototype is available in
[`demos/study-guardian/`](demos/study-guardian/README.md). Download and open
[`index.html`](demos/study-guardian/index.html) in a modern browser; it works offline
without Python or external libraries. GitHub's file page shows the source rather
than executing it.

It includes teacher/student views, linked assignment calendars and A/B risk
comparisons. Named students and reminders are simulated. Its built-in seven-state
matrix and some C reference percentages differ from the research outputs; consult
the [demo notes](demos/study-guardian/README.md) before interpreting those panels.

## Repository map

```text
configs/                 Frozen reproduction and extension protocols
src/dropout_markov/      Reusable preprocessing, chain estimation, prediction, checks
  experiments/           Distinct deadline, hazard, transfer and multicohort analyses
tests/                   Synthetic boundary and regression tests; no real student records
scripts/                 Data acquisition and aggregate-only result export
data/                    Provenance and checksums; raw/ is ignored
references/              Citations and source hashes; private/ is ignored
docs/                    Methods, data dictionary, validation and release decisions
demos/                   Standalone classroom prototype and usage/provenance notes
results/                 Reviewed aggregate tables and locally generated figures
outputs/                 Local derived records, predictions and run reports (ignored)
```

Only the allowlisted aggregates are exported by `python scripts/export_results.py`. Raw records, real student identifiers, individual predictions, source PDFs, source HTML, course slides, and private group delivery documents are not distributed.

## Interpretation limits

- The student holdout uses complete training-student trajectories. It estimates retrospective generalization to other students, not prospective training at every origin week.
- Original P2/P3 groups use first-assessment information that can arrive after week four. They are descriptive reproduction groups and are never prediction features.
- Some early transfer checks train on offerings that occur after their target. Only the multicohort experiment uses the documented historical-wave split; eligibility still involves retrospective date/outcome checks.
- Infinite-horizon absorption calculations extrapolate a fixed chain beyond the observation window. They are not estimates of observed end-of-course withdrawal.
- Dates can be missing or inconsistent; state definitions and resource plans differ across offerings. Bootstrap intervals retain within-student dependence but do not include model refitting uncertainty. No fairness or intervention evaluation was performed.

## Attribution and licensing

1. Kuzilek, J., Vaclavek, J., Fuglik, V., & Zdrahal, Z. (2018). *Student Drop-out Modelling Using Virtual Learning Environment Behaviour Data*. In **Lifelong Technology-Enhanced Learning**, pp. 166–171. [doi:10.1007/978-3-319-98572-5_13](https://doi.org/10.1007/978-3-319-98572-5_13).
2. Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017). *Open University Learning Analytics dataset*. **Scientific Data, 4**, 170171. [doi:10.1038/sdata.2017.171](https://doi.org/10.1038/sdata.2017.171).
3. OULAD dataset, UCI record (2015). [doi:10.24432/C5KK69](https://doi.org/10.24432/C5KK69). Data licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

[MIT](LICENSE) covers this repository's original code and original explanatory documentation. It does not relicense the paper, author materials, or OULAD. Data-derived tables and charts in `results/` carry OULAD attribution under CC BY 4.0; see [NOTICE](NOTICE.md). Cite both the original method paper and dataset when reusing this research; [CITATION.cff](CITATION.cff) describes this implementation. Computational assistance was used for repository refactoring, documentation, and validation; it is not an independent peer review.
