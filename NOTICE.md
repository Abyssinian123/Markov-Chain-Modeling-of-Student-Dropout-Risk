# Attribution and rights / 署名与权利边界

## Original research

The activity-state representation, P1/P2/P3 analyses, and absorbing-chain interpretation originate in Kuzilek, Vaclavek, Fuglik & Zdrahal (2018), [doi:10.1007/978-3-319-98572-5_13](https://doi.org/10.1007/978-3-319-98572-5_13). This Python project reimplements the published computational workflow and adds explicitly labeled course experiments. Attribution includes the author's [R companion notes](https://people.ciirc.cvut.cz/~kuziljak/post/2018_04_12_student_behaviour_analysis/) and [EC-TEL slides](https://jakubkuzilek.github.io/presentations/ectel2018/drop_out_modelling_presentation.html).

The repository does not bundle the article, its abstract, author R source listings, HTML pages, presentation files, or borrowed illustrations. Reference comparisons use limited factual numeric values with source locators. Locally generated charts visualize new computations and are not copies of the authors' figures. All rights in the original publications and author materials remain with their respective rightsholders. No endorsement is implied.

## Dataset and derived outputs

OULAD creators: **Jakub Kuzilek, Martin Hlosta, Zdenek Zdrahal**. Source: [UCI dataset 349](https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset), [dataset DOI](https://doi.org/10.24432/C5KK69); associated [2017 descriptor](https://doi.org/10.1038/sdata.2017.171). Dataset license: [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).

Raw records are obtained separately. Published tables and charts under `results/` are derived by aggregating weekly behavior, reconstructing states, fitting Markov/hazard models and summarizing errors. These adaptations are by this repository's contributors; results do not imply the data creators endorse them. Data-derived CSV/JSON/PNG outputs are provided under CC BY 4.0, with attribution to the OULAD creators and this implementation. Please retain these notices and identify further changes.

## Supplied classroom prototype

`demos/study-guardian/index.html` is a user-supplied standalone classroom prototype,
preserved verbatim. Its synthetic students and teaching matrix are distinguished
from the embedded OULAD-derived course calendar and A/B aggregate model outputs in
the [demo provenance notes](demos/study-guardian/README.md). OULAD attribution and
CC BY 4.0 continue to apply to those embedded data-derived values; the MIT software
license does not relicense the dataset. Retain this notice and the demo notes when
redistributing the standalone file. Its interface simulations do not establish
intervention effectiveness or imply author or university endorsement.

## Repository license scope

The existing MIT LICENSE (Copyright 2026 Shaira Li) applies to original repository software and original explanatory documentation. It does not override third-party rights or convert the dataset to MIT. Third-party packages retain their own licenses. This notice records the publication boundaries; it does not claim new permission to distribute excluded source materials.

中文：原方法归原作者所有；数据及派生表图保留 OULAD 的 CC BY 4.0 署名。MIT 仅适用于本仓库原创代码和说明。论文、作者网页、原作者代码清单和原图不随仓库发布；本项目不暗示原作者背书。
