# Source comparison and deviations / 原文核验与差异

Source locators refer to the private copies recorded in [sources.json](../references/sources.json). Original numerical tables are not fitted as data. All model estimates come from OULAD transition counts.

- Accepted manuscript: page 3 methods, page 4 displayed P1/P2/P3 and absorption times, page 5 discussion. The published DOI is [10.1007/978-3-319-98572-5_13](https://doi.org/10.1007/978-3-319-98572-5_13).
- Author R companion: zero-based HTML `pre` blocks 33/37 for P1 probabilities/absorption calculations, 49/55 for P2, 52/57 for P3. Additional frequency and schedule blocks are named in the generated numeric comparison.
- EC-TEL author slides: the three Results tables. See [reference links](../references/README.md).

Probability comparisons allow half a unit at the author's displayed two-decimal precision (0.005). N and absorption quantities use half of the last displayed decimal unit for each printed token. Manuscript times are integer displays, checked with a one-week tolerance. Tolerances apply to comparison only; calculations use full-precision matrices.

The release matches all **66 author-web probability cells** and **66 author-slide probability cells** within display precision, all reported state frequencies and the available schedule/count checks. One P3 fundamental-matrix value differs by about **5.06 × 10⁻⁸**, slightly above its printed half-unit tolerance; it remains marked as a mismatch. The author's original R environment was not rerun, so the cause is not established.

Ten manuscript probability cells differ from standard two-decimal display of this reconstruction: three in P1 and seven in P2. In particular, the manuscript P2 AE→0E entry is printed as 0.031, inconsistent with its row sum and the author's web value of 0.32. Several differences are compatible with truncation, but one cannot attribute every difference to truncation without the original typesetting process. The implementation does not “repair” these source values or renormalize printed matrices to force agreement.

The original global circular shift is checked against within-student adjacent transitions on complete grids. Incomplete grids can create cross-student transitions; a synthetic test rejects that case. Rare-state whole-student removal is confined to strict descriptive reconstruction. Prediction merges rare states instead and applies the risk-set rules described in [methods](methodology.md).

Raw transition counts and most intermediate cohort sizes were not published numerically; the repository labels them as locally computed. Absorption probability and fundamental-matrix values absent from the manuscript are not invented as manuscript references. If private HTML is absent, reference checks are explicitly `NOT_RUN`, even when model reconstruction and predictive checks pass.

中文：网页/汇报矩阵可在显示精度内重建；保留一处极小基本矩阵差异和论文正文十个概率格差异。代码不调整数据以追平排版数值，也不把未做的来源核验报告为成功。
