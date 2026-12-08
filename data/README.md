# Data provenance / 数据来源

Obtain **Open University Learning Analytics Dataset (OULAD)** from [UCI record 349](https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset), [doi:10.24432/C5KK69](https://doi.org/10.24432/C5KK69). Creators: Jakub Kuzilek, Martin Hlosta, Zdenek Zdrahal. The dataset is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); also cite the [2017 Scientific Data descriptor](https://doi.org/10.1038/sdata.2017.171). The repository's MIT license does not cover it.

```bash
python scripts/prepare_data.py --download
python scripts/prepare_data.py --check
```

Download runs only when no expected CSV exists. It stages the official ZIP, checks all seven CSV SHA-256 hashes before installing them, and ignores unrelated archive members. Manual download and extraction of these exact filenames is also supported:

| File | Role |
| --- | --- |
| `courses.csv` | Course identifiers and official duration |
| `assessments.csv` | Assessment type, scheduled date and weight |
| `vle.csv` | Resource identity and planned weeks |
| `studentInfo.csv` | Enrollment roster; final outcome only for retrospective consistency checks |
| `studentRegistration.csv` | Registration and formal withdrawal date offsets |
| `studentAssessment.csv` | First-assessment grouping in descriptive reproduction only |
| `studentVle.csv` | Daily resource interaction records |

Put these files in `data/raw/`. Raw inputs are read-only. Never commit them or generated student-level tables. The ZIP is about 44.6 MB; extracted CSVs occupy roughly 443 MiB. Full runs also write local derived records.

[checksums.json](checksums.json) contains two accepted, complete snapshots: the official UCI CSVs and the supplied course files. Five supplied small tables serialize missing values differently from the official archive; all five parsed tables were checked for exact equality with `na_values=['?']`. The other two files are byte-identical. Input verification accepts either complete snapshot and rejects mixed or modified tables. The downloader installs the official snapshot. Each run manifest records actual input hashes.

中文：七张表只在本地保存。当前课程文件与官方下载文件有五张小表的字节不同；按缺失值规则解析后逐表完全相同。代码接受两套已核验的完整快照，并记录实际输入哈希。不要把真实学生 ID、处理明细或个体预测加入提交。
