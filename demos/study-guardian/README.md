# 学迹守护 / Study Guardian

用户补充的随机过程课堂交互原型，原文件名为 `学迹守护_新版作业日历联动版.html`。仓库将其保存为 [index.html](index.html)，文件内容与原件一致。

## 使用方式 / Open the demo

下载本仓库或 HTML 文件，用现代浏览器直接打开 `index.html`。所有样式、脚本和演示数据均在一个文件中，无需 Python、npm 或联网。GitHub 文件页只显示源码；如需在页面上操作，先下载文件再打开。

也可在仓库根目录启动本地静态服务器：

```bash
python -m http.server 8000 --bind 127.0.0.1
```

然后访问 [本地演示](http://127.0.0.1:8000/demos/study-guardian/)。

教师端可切换周次、筛选虚构学生和模拟提醒；学生端可模拟任务完成；矩阵引擎提供作业日历联动、A/B 四周风险对照及七状态计算器。提醒不会发送给真实学生，刷新页面会重新初始化演示。

Download and open `index.html` in a modern browser, or serve the checkout locally
using the command above. The file is self-contained and works offline. GitHub's
source viewer does not execute HTML. The teacher/student views, reminders and
check-ins operate entirely within the page and reset on reload.

## 数据与解释范围 / Data and interpretation

| 页面内容 / Panel | 来源和含义 / Meaning |
| --- | --- |
| FFF/2014J 作业日历、截止阶段、A/B 四周风险、回访计数及 Brier | 内嵌研究汇总值；可与仓库的基线及截止分段矩阵重算核对 / Embedded course calendar and aggregate A/B research outputs |
| 2,359 人模拟班级、24 名具名学生、模拟学号、首次作业标记、轨迹和提醒 | 虚构课堂情境，不是真实 OULAD 学生记录或样本规模 / Synthetic classroom examples, not real student records or research cohort counts |
| `P_MATRIX` 七状态矩阵、任务指数及任务完成后的变化 | 教学模拟设定，**不是**仓库拟合的 INACTIVITY 矩阵 / Pedagogical simulation, distinct from the fitted research model |
| `OBSERVED_4W` 中标为 C 历史对照的比例 | 原演示文件保留的展示参考值，部分与正式结果不同 / Supplied presentation reference values; some differ from the research tables |

本次上传保留原始演示内容，没有将教学矩阵替换为训练矩阵，也没有修改其硬编码参考值。正式研究应以 [INACTIVITY 转移矩阵](../../results/inactivity/transition_probabilities.csv)、[不活跃子组结果](../../results/inactivity/subgroup_00_risk_by_inactivity.csv)及[基线状态校准表](../../results/baseline/calibration_by_state.csv)为准。页面中的“个体等权 Brier”与主实验“学生周起点等权 Brier”是不同指标；完整结果见[结果索引](../../results/README.md)。

The supplied HTML is preserved without replacing its teaching matrix or hardcoded
reference percentages. Use the linked research tables for exact scientific
values. Student-weighted and origin-weighted Brier scores have different
weighting schemes. Simulated task completion and matrix calculations do not
measure the causal effect of educational reminders. The simulated matrix's
infinite-horizon absorption time is not an observed course outcome.

## 来源与许可 / Attribution

研究方法源自 Kuzilek、Vaclavek、Fuglik 与 Zdrahal（2018）；OULAD 数据作者为 Jakub Kuzilek、Martin Hlosta 与 Zdenek Zdrahal，数据许可为 CC BY 4.0。完整引用及软件/数据许可边界见仓库 [README](../../README.md#attribution-and-licensing) 和 [NOTICE](../../NOTICE.md)。转发独立 HTML 时请一并保留本说明与 NOTICE。本课程原型不代表原论文作者或学校背书。

The original method and dataset retain the attribution and license boundaries in
the linked repository notices. OULAD-derived values embedded in this file remain
subject to CC BY 4.0 attribution. Keep this README and NOTICE with redistributed
copies; the prototype does not imply endorsement by the original researchers or
the university named in the supplied interface.

原件与仓库 HTML 的 SHA-256 / SHA-256 of the supplied and committed HTML:

```text
297a49b683e890a874dc09c7b46635d325da4cbd0de19de00eca861d4b901599
```
