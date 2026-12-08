# Release organization / 发布整理说明

The original course folder contained an A+C delivery and a B delivery with four nested experiment stages. The public repository consolidates those research stages while retaining their distinct scientific protocols.

| Original material | Publication decision |
| --- | --- |
| A+C preprocessing, chains, baseline, inactivity implementation | One installable `src/dropout_markov` package |
| Four B experiment runners and report helpers | Relative-import modules under `experiments/`; one root command line |
| Several requirements files, repeated argument parsers and local absolute paths | One pinned dependency list, one CLI, versioned `configs/` |
| Repeated assertion/hash/font helpers | Shared utilities |
| Group handoff plans, obsolete README instructions, PPTX and spoken script | Local archive only; omit from the research release |
| Source PDF, author HTML and borrowed illustration files | Local archive/private cache only; source links and hashes published |
| Raw and processed student tables and individual predictions | Ignored local inputs/outputs; source download instructions published |
| Duplicate generated tables and student-level output copies | Excluded from publication; aggregate export uses an explicit allowlist |
| Existing MIT LICENSE in the destination repository | Preserved; supplemented with third-party scope notice |

No scientific stage was discarded merely because it gave a negative result. Cohort loaders remain separate where their state definitions, calendar rules or evaluation populations differ; merging these by appearance would change the estimand. Original course delivery files are kept outside the public repository as a local archive, providing a recovery path without publishing obsolete code.

Added: bilingual entry points, attribution, citation metadata, a data downloader/checker, synthetic extension tests, GitHub Actions, aggregate-only result export, input/config/code fingerprints, and an explicit verification record. New report text is generated from computed quantities and cites external sources; author text and figures are not embedded.

中文：公开仓库删除重复入口、依赖副本、旧路径和交接材料，保留独立研究阶段与负结果。原交付件在仓库外本地归档，避免不可逆地丢失材料。
