# Release validation / 发布验证记录

**Verification status: VERIFIED for the documented reruns.** Date: 2026-12-08. Runtime: Windows, Python 3.12.4; direct package versions are pinned in `requirements.txt` and recorded in the [run manifest](../results/run/run_manifest.json). This is computational verification by the implementation workflow, not independent peer review. Linux and Python 3.11 are configured in CI but were not locally rerun.

## Executed checks

| Check | Observed result |
| --- | --- |
| Synthetic tests | 14 passed: dates, distinct resources, incomplete R shift, risk windows, finite-horizon identity, fallback, phase order, inactivity resets, whole-roster exclusion, data acquisition, missing private sources |
| Full reconstruction checks | 42 passed: key relations, week continuity, matrix identities, train/test separation, feature perturbations, risk labels and unchanged raw-file hashes |
| All six experiment stages | Completed on supplied course CSVs with private references |
| Fresh directory, official CSVs, no private references | All six stages completed; optional reference comparison correctly `NOT_RUN` |
| Official data acquisition | UCI ZIP downloaded over HTTPS; all seven official member hashes checked. Downloader installation tested using that same downloaded archive in a fresh directory |
| Official versus supplied inputs | Two CSVs byte-identical; five parsed tables exactly equal under the missing-value rule |
| Original course outputs versus reorganized run | 84 CSV tables compared; maximum absolute numeric difference **7.762679388179095e-13**, below the declared 1e-12 tolerance |
| Fresh official-data run versus supplied-data run | 81 comparable CSV tables; maximum numeric difference **0.0**, same rows/columns and nonnumeric content |
| Lint and format | Ruff 0.14.8 checks passed |
| Publication selection | Exported 94 allowlisted aggregate files; excluded raw tables, student-level outputs, source PDF/HTML and group slides |
| Visual inspection | Accepted manuscript page 4, regenerated P1 heatmap and module comparison inspected for numeric alignment and legibility |

Detailed machine-readable comparisons: [reproducibility_comparison.json](../results/reproducibility_comparison.json). Input hashes: [checksums](../data/checksums.json). Complete code/config/input provenance: [experiment manifest](../results/run/experiment_manifest.json). Exported artifact hashes: [manifest](../results/manifest.json).

Timing, platform strings, completion timestamps and PNG bytes are not equivalence targets. Numeric differences against archived CSVs are checked with absolute tolerance 1e-12 and zero relative tolerance; source-to-publication comparisons use the separate printed-precision tolerances in [reproduction notes](reproduction.md). The runtime is the same across the two new runs; this does not establish bitwise equality on other operating systems or BLAS builds.

## Original-source numerical comparison

| Source | Quantities checked | Matches at declared display precision |
| --- | ---: | ---: |
| Author R companion | 165 | 164 |
| Accepted manuscript | 77 | 67 |
| Author slides | 66 | 66 |

All author probability cells match. The companion mismatch is a last-digit P3 fundamental-matrix difference near 5.06e-8. The manuscript has ten probability-cell differences, discussed without silently correcting the source. References are used only to check outputs, never fit estimates. See [detailed comparison](../results/reproduction/numeric_comparison.csv).

## Statistical interpretation audit: 11/11 checked

| Pattern | Finding and scope |
| --- | --- |
| Simpson's paradox | Per-offering results and macro averaging retained; pooled and per-cohort directions need separate interpretation |
| Ecological inference | Aggregate model comparisons do not establish individual intervention benefit |
| Selection/Berkson bias | Eligibility requires usable registration/withdrawal information; retrospective exclusions limit population inference |
| Collider adjustment | No causal adjustment claim; outcome-consistency filtering remains an ascertainment limitation |
| Base-rate neglect | Positive-origin count, observed rate, mean risk and Brier retained; rare events make small errors insufficient evidence of useful screening |
| Regression to the mean | No pre/post intervention inference; inactivity recovery is observational |
| Survivorship | Risk sets condition on remaining enrolled at origin; whole roster checks avoid retaining returning students solely because earlier records were unusable |
| Multiple searches | All stage results retained; multiple secondary contrasts are exploratory, without multiplicity correction |
| Forking paths | Historical development stages retained. Versioned protocols and locked selection are not external preregistration |
| Correlation/causation | No causal or educational-impact conclusion follows from these scores |
| Reverse causality | Disengagement, activity and withdrawal may influence each other; prediction does not identify direction of causation |

The two simple holdout extensions have higher Brier than the baseline. The multi-offering time model has a small reduction, with an interval conditional on fixed fitted models and selected offerings. Model refitting, future-course variability, and selection uncertainty are outside that interval. Overall interpretation requires caution; no deployability or fairness claim is made.

中文：本次确认的是文档所述运行与数值核验，不代表独立同行评审或跨平台逐位一致。原文不匹配项如实保留；全部十一类统计解释风险均已检查，并在上述表中说明适用范围。
