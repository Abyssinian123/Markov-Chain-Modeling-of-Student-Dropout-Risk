# Contributing

Install the repository with `python -m pip install -e .` and use Python 3.11 or 3.12. Before proposing a change, run:

```bash
python -m pip install ruff==0.14.8
python -m ruff check .
python -m ruff format --check .
python -m unittest discover -s tests -v
```

For model or preprocessing changes, rerun affected experiments, identify changed inputs/protocols, compare matched populations and report both favorable and unfavorable results. Update the public validation record when regenerating the release snapshot. Do not present a changed exploratory specification as a preregistered analysis.

Keep raw data and student-level predictions in ignored local directories. Use the explicit aggregate exporter when updating `results/`. Do not add third-party paper text, author source listings or borrowed figures; add a citation and link, and preserve the license boundaries in NOTICE.md. Submit original contributions or material you have permission to contribute, with appropriate attribution.

中文：修改模型后重跑对应实验并说明协议变化；保留负结果。原始数据、学生明细和外部论文材料不提交。更新公开结果时使用白名单导出并同步验证记录。
