# 学生退课风险的马尔科夫链建模

[English](README.md) · [方法与评估设计](docs/methodology.md) · [复现差异](docs/reproduction.md) · [结果](results/README.md) · [交互演示](demos/study-guardian/README.md)

本仓库是随机过程课程的数据科学研究项目：用 Python 重建 **Kuzilek、Vaclavek、Fuglik 与 Zdrahal（2018）** 的吸收马尔科夫链，再利用 OULAD 检验作业截止分段、连续不活跃状态和时变退课风险模型。

**行为状态表示与吸收链分析来自原论文。** 本项目贡献包括 Python 计算实现、独立的留出学生预测协议与拓展实验。这是独立课程复现，不是原作者的官方实现，也不代表原作者认可。

## 研究内容

| 实验入口 | 研究问题 | 评价范围 |
| --- | --- | --- |
| `reproduction` | 能否重建原文 P1/P2/P3？ | FFF/2014J 描述性复现；另建留出学生基线 |
| `deadline` | TMA 截止附近的分段转移能否改善预测？ | 与基线相同的测试学生、起点和标签 |
| `inactivity` | 将无活动拆为连续 1、2、3+ 周是否有效？ | 与基线相同的共同测试集 |
| `hazard` | 周次相关退课风险能否迁移？ | 按学生分组交叉验证及 FFF/2013J 回顾性迁移 |
| `transfer` | 不同批次与状态口径是否改变表现？ | FFF/2014B、FFF/2013B 回顾性检验 |
| `multicohort` | 相对课程进度能否跨开课批次泛化？ | 历史波次选模；六个非 FFF 的 2014J 批次主评估，FFF 单列 |

所有预测任务的事件均是**未来四周内有日期记录的正式退课**。不活跃、考试失败与正式退课不能混为一谈，本项目也不估计教育干预的因果效果。

## 快速复现

推荐 Python **3.11 或 3.12**，本次完整重跑使用 Python 3.12.4。直接科学计算依赖在 [requirements.txt](requirements.txt) 固定版本。请预留数分钟与约 2 GB 工作内存；完整运行会多次扫描活动日志，大表采用分块读取。

```bash
git clone https://github.com/Abyssinian123/Markov-Chain-Modeling-of-Student-Dropout-Risk.git
cd Markov-Chain-Modeling-of-Student-Dropout-Risk
python -m venv .venv
# Windows PowerShell 激活：.\.venv\Scripts\Activate.ps1
# macOS/Linux 激活：source .venv/bin/activate
python -m pip install -e .
python scripts/prepare_data.py --download
python run.py
```

已有原始七张 CSV 时，将其放入 `data/raw/`，运行 `python scripts/prepare_data.py --check`，无需重新下载。下载器不会覆盖已有 CSV；数据来源、许可与 SHA-256 见 [数据说明](data/README.md)。

默认依次运行全部实验，结果写入被 Git 忽略的 `outputs/`。重建模型无需原论文 PDF 或作者网页；可选的来源逐项数值核验需要本地私有副本，缺失时明确记录为 `NOT_RUN`。见 [参考资料配置](references/README.md)。

也可分别执行：

```bash
python run.py --experiment reproduction
python run.py --experiment deadline
python run.py --experiment inactivity
python run.py --experiment hazard
python run.py --experiment transfer
python run.py --experiment multicohort
python -m unittest discover -s tests -v
```

前三个拓展依赖 `reproduction` 生成的共同样本；`transfer` 还依赖 `hazard` 的系数。`multicohort` 只需原始数据。重复运行会替换相应阶段的生成文件。参数与随机种子保存在 `configs/`，基线另支持 `python -m dropout_markov.pipeline --help` 中的显式参数。

## 主要结果

Brier 分数越低越好。下面包含两种独立的评估设计，不能将两组分数直接比较为同一测试集上的模型排名。

| 样本与模型 | Brier | 相对同口径基线的差值 |
| --- | ---: | ---: |
| FFF/2014J 留出学生：`A_BASE` | 0.03556332 | — |
| 同一测试集：`B_DEADLINE` | 0.03574290 | +0.00017958 |
| 同一测试集：`INACTIVITY` | 0.03565461 | +0.00009130 |
| 六个非 FFF 的 2014J 批次：`A_MULTI` | 0.02760424 | — |
| 同一组六批次：`TIME_MULTI` | 0.02755026 | −0.00005398 |

前三项共享 **426 名学生、8,627 个学生周起点和 321 个阳性起点**，两种简单拓展均略差于基线。多批次时变模型的改善幅度很小：配对学生 bootstrap 的宏平均 Brier 差值 95% 区间约为 **[−0.00006963, −0.00003824]**。区间以已拟合模型和已评估批次为条件，不包含模型重拟合及未来学校间的不确定性。全部阶段的结果与核验状态见 [结果索引](results/README.md)。

![本地重算的 P1 转移矩阵](results/figures/P1_heatmap.png)

## 交互演示：学迹守护

新增的[学迹守护课堂原型](demos/study-guardian/README.md)提供教师端、学生端、作业日历联动和 A/B 风险对照。下载后用现代浏览器直接打开 [`index.html`](demos/study-guardian/index.html)，无需 Python 或外部库，可离线使用。GitHub 文件页仅显示源码，不会直接执行页面。

名单、提醒与打卡均为模拟。内置七状态矩阵属于教学设定，部分 C 对照百分比与研究结果表不同；正式数值以 `results/` 为准，区别见[演示说明](demos/study-guardian/README.md)。

## 文件分类

```text
configs/                 固定协议、参数和种子
src/dropout_markov/      预处理、矩阵计算、预测和验证
  experiments/           截止、时变风险、迁移和多批次实验
tests/                   不含真实学生数据的边界与回归测试
scripts/                 数据获取、汇总结果导出
data/                    来源与校验和；raw/ 不上传
references/              引用和来源哈希；private/ 不上传
docs/                    方法、字段字典、验证与整理说明
demos/                   课堂交互原型、使用与来源说明
results/                 经过筛选的汇总表和本地生成图
outputs/                 本地处理明细、个体预测、运行记录（不上传）
```

运行 `python scripts/export_results.py` 只会导出白名单中的汇总结果。仓库不分发原始学生记录、真实学生 ID、个体风险、原论文全文、作者网页、原论文插图或组内课件和讲稿。

## 解释边界

- 留出学生实验使用训练学生完整 29 周轨迹，属于回顾性验证，不能解释为每周实时训练的前瞻部署效果。
- P2/P3 的首次作业分组可能使用第 4 周之后才出现的提交信息；只用于描述性复现，不用于预测。
- 早期部分迁移实验的训练开课期晚于目标开课期。多批次实验才使用文档规定的历史波次切分，但日期/结果资格检查仍具有回顾性。
- 固定链无限延伸后的吸收概率不是实际课程最终退课比例；期望吸收时间也可能超过观察窗。
- 缺失日期、开课计划差异、状态测量变化会影响解释。同一学生的多个起点相关，配对重抽以学生为单位。本项目没有开展公平性或干预效果评估。

## 引用与许可

原方法：Kuzilek, J., Vaclavek, J., Fuglik, V., & Zdrahal, Z. (2018). *Student Drop-out Modelling Using Virtual Learning Environment Behaviour Data*. **Lifelong Technology-Enhanced Learning**, 166–171. [DOI](https://doi.org/10.1007/978-3-319-98572-5_13)。

数据论文：Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017). *Open University Learning Analytics dataset*. **Scientific Data, 4**, 170171. [DOI](https://doi.org/10.1038/sdata.2017.171)。UCI 数据记录：[10.24432/C5KK69](https://doi.org/10.24432/C5KK69)，许可为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。

[MIT](LICENSE) 仅覆盖本仓库原创代码与原创说明，不替原论文、作者材料或 OULAD 授权。`results/` 中数据派生表图附 OULAD 署名并按 CC BY 4.0 提供，详见 [NOTICE](NOTICE.md)。使用研究成果请同时引用原方法论文与数据；本实现的引用元数据见 [CITATION.cff](CITATION.cff)。仓库重构、说明编写与验证使用了计算助手，不构成独立同行评审。
