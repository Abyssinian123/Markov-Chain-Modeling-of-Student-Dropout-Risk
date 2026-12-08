# Sources and optional local verification / 参考来源与可选核验

| Source | Citation / link | Role |
| --- | --- | --- |
| Method paper | Kuzilek, Vaclavek, Fuglik & Zdrahal (2018), [DOI](https://doi.org/10.1007/978-3-319-98572-5_13), [repository record](https://oro.open.ac.uk/58622/) | Original behavioral states, P1/P2/P3, absorbing-chain analysis |
| Author research notes | [R companion, 2018-04-12](https://people.ciirc.cvut.cz/~kuziljak/post/2018_04_12_student_behaviour_analysis/) | Detailed computational steps and printed numerical outputs; described by its author as a draft |
| Author presentation | [EC-TEL, 2018-09-05](https://jakubkuzilek.github.io/presentations/ectel2018/drop_out_modelling_presentation.html) | Additional displayed matrix reference |
| Dataset descriptor | Kuzilek, Hlosta & Zdrahal (2017), [DOI](https://doi.org/10.1038/sdata.2017.171) | Dataset design and provenance |
| Dataset | [UCI 349](https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset), [DOI](https://doi.org/10.24432/C5KK69) | Raw data; CC BY 4.0 |

No full source paper, source HTML, R listings, source slides, or source illustrations are included. Follow the sources' own access and reuse terms. [sources.json](sources.json) records URLs and hashes of the private copies used for the release comparison; hashes do not grant redistribution rights.

## Optional source comparison

The models and predictive experiments run without private references. For automatic comparison against the author notes and slides, save legitimately obtained HTML copies locally as:

```text
references/private/original_R_analysis.html
references/private/original_slides.html
```

Then rerun `python run.py --experiment reproduction`. A locally retained PDF may be named `references/private/paper.pdf`; the program does not redistribute or parse its text. The small factual paper-matrix reference in `references.py` is attributed to page 4 of the accepted manuscript and is used solely for numerical checking.

Absent author HTML means the numerical comparison is **NOT_RUN**, while the OULAD model reconstruction still runs. Present but structurally incompatible HTML fails rather than silently reporting success. Comparison uses positional source locators, so changed web layouts require review. The actual private-copy hashes are saved in the run manifest; compare them with `sources.json` when reproducing the release's exact source check.

中文：公开链接不等于允许把原文和原代码改为 MIT。请按原来源条款获取材料，仅将私有副本放在被 Git 忽略的 `private/`。缺少网页不影响模型重建，但不能声称完成网页数值核验。
