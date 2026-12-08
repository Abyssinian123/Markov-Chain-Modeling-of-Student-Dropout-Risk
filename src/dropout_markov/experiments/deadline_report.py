"""Write the Chinese results section from the evaluated B experiment."""


def week_spans(weeks):
    spans = []
    for week in weeks:
        if spans and week == spans[-1][-1] + 1:
            spans[-1].append(week)
        else:
            spans.append([week])
    return "、".join(str(s[0]) if len(s) == 1 else f"{s[0]}–{s[-1]}" for s in spans) or "无"


def transition_cell(row):
    total = int(row.n_origin)
    if total == 0:
        return f"无观测（回退至 A，{row.probability:.2%}）"
    return f"{int(row['count']):,}/{total:,}（{row.probability:.2%}）"


def sensitivity_notes(train, weekly, cfg):
    first = weekly.iloc[0]
    other_origins = weekly.iloc[1:]
    target = cfg["week_min"] + 1
    early_withdrawals = int(
        (train.week_to.eq(target) & train.state_to.eq(cfg["absorbing_state"])).sum()
    )
    ordinary_00 = train.loc[
        train.phase_to.eq("ordinary") & train.state_from.eq("00") & train.week_to.ne(target)
    ]
    notes = [
        f"**早期预测。** 第 {int(first.prediction_week)} 周末起点的测试样本中，"
        f"{int(first.n_positive)}/{int(first.n_samples)} 在预测窗口内退课（{first.observed_rate:.2%}）。"
        f"A、B 平均预测为 {first.mean_predicted_A:.2%}、{first.mean_predicted_B:.2%}。"
    ]
    if not other_origins.empty:
        scores = (
            other_origins[["brier_A", "brier_B"]]
            .multiply(other_origins.n_samples, axis="index")
            .sum()
            / other_origins.n_samples.sum()
        )
        notes[0] += (
            f"只从测试评估中移除这个起点并固定原模型时，"
            f"A、B 的 Brier 分别为 {scores.brier_A:.8f}、{scores.brier_B:.8f}，"
            f"差值为 {scores.brier_B - scores.brier_A:+.8f}。"
        )
    if not ordinary_00.empty:
        early_phase = train.loc[train.week_to.eq(target), "phase_to"]
        if not early_phase.empty and early_phase.eq("ordinary").all():
            n_withdrawn = int(ordinary_00.state_to.eq(cfg["absorbing_state"]).sum())
            n_active = int((~ordinary_00.state_to.isin(["00", cfg["absorbing_state"]])).sum())
            n = len(ordinary_00)
            notes.append(
                f"**阶段差异。** 第 {target} 周属于普通周，训练数据中有 {early_withdrawals} 条转移进入退课态。"
                f"仅为检查阶段比例，从普通周计数中移除目标为第 {target} 周的转移后，"
                f"`00` 后下一周正式退课变为 {n_withdrawn:,}/{n:,}（{n_withdrawn / n:.2%}），"
                f"恢复访问为 {n_active:,}/{n:,}（{n_active / n:.2%}）。"
                "这项诊断保留原模型和主实验结果。"
            )
    return "\n\n".join(notes)


def write_report(output, cfg, calendar, tma, diagnostics, train, key, a, b, weekly, interval):
    h, origin = cfg["horizon_weeks"], cfg["prediction_week"]
    radius = cfg["deadline_window_weeks"]
    selected_week = weekly.loc[weekly.prediction_week.eq(origin)]
    tma = tma.sort_values("deadline_week")
    days = "、".join(str(int(d)) for d in tma.deadline_day)
    weeks = "、".join(str(int(w)) for w in tma.deadline_week)
    deadline_spans = week_spans(calendar.index[calendar.eq("deadline")])
    phase_label = {"deadline": "截止附近", "ordinary": "普通周"}
    phase_sequence = " → ".join(calendar.loc[origin + 1 : origin + h].map(phase_label))
    phase_totals = train.phase_to.value_counts().reindex(phase_label, fill_value=0)
    fallback_count = int(diagnostics.fallback_to_A.sum())
    result = (
        "本次测试中，B 的 Brier 分数更低。"
        if b["delta_brier"] < 0
        else "本次测试中，B 的 Brier 分数更高。"
        if b["delta_brier"] > 0
        else "本次测试中，两者的 Brier 分数相同。"
    )
    if interval[0] <= 0 <= interval[1]:
        uncertainty = "区间跨过 0，本次测试无法确认分段模型改善了总体预测。"
    elif interval[1] < 0:
        uncertainty = "区间位于 0 以下，在这个固定学生划分上支持 B 的平均平方误差更低。"
    else:
        uncertainty = "区间位于 0 以上，在这个固定学生划分上支持 B 的平均平方误差更高。"

    events = {"restore_activity": "恢复访问", "withdraw": "正式退课", "to_inactive": "转为无访问"}
    key_rows = []
    pivot = key.set_index(["state_from", "event", "phase"]).sort_index()
    for state, event in key[["state_from", "event"]].drop_duplicates().itertuples(index=False):
        deadline, ordinary = (pivot.loc[state, event, phase] for phase in phase_label)
        p_d, p_o = deadline.probability, ordinary.probability
        key_rows.append(
            f"| `{state}` | {events[event]} | {transition_cell(deadline)}"
            f" | {transition_cell(ordinary)} | {100 * (p_d - p_o):+.2f} |"
        )
    key_rows_text = "\n".join(key_rows)
    resume = pivot.loc["00", "restore_activity"]
    withdraw = pivot.loc["00", "withdraw"]
    ordinary_ae = int(pivot.loc["AE", "withdraw", "ordinary"].n_origin)
    product = " ".join(rf"P_{{g(t+{step})}}" for step in range(1, h + 1))
    if selected_week.empty:
        origin_result = f"预设的第 {origin} 周末没有可评估的起点。"
    else:
        row = selected_week.iloc[0]
        origin_result = (
            f"以小组预设的第 {origin} 周末为例，测试样本有 **{int(row.n_samples)}** 个起点，"
            f"随后 {h} 周实际退课比例为 **{row.observed_rate:.2%}**，"
            f"A 和 B 的平均预测分别为 **{row.mean_predicted_A:.2%}** 与 **{row.mean_predicted_B:.2%}**。"
            f"对应 Brier 分数分别为 **{row.brier_A:.6f}** 与 **{row.brier_B:.6f}**。"
        )
    sensitivity = sensitivity_notes(train, weekly, cfg)

    report = f"""# B 扩展　作业截止节点与学生退课风险

## 研究问题

作业截止附近与普通教学周的学习状态转移有何区别？按作业日历切换转移矩阵后，能否更准确预测未来 {h} 周内的正式退课？原论文在讨论中提到转移概率可能随时间变化。这里将该思路落实为以作业截止日历为依据的分段模型，并验证短期预测表现。

## 数据与模型

沿用 A 同学对 OULAD 中 `{cfg["code_module"]} / {cfg["code_presentation"]}` 的处理、五状态定义和固定学生划分。分析窗口为第 {cfg["week_min"]}–{cfg["week_max"]} 周，预测起点为第 {cfg["prediction_week_min"]}–{cfg["prediction_week_max"]} 周。每个预测时点使用当周末仍在读学生的当前状态，真实标签为随后 {h} 周内是否正式退课。作业日历事先可知。

有效 TMA 截止日是开课后的第 {days} 天，对应第 {weeks} 周。任一截止周前后各 {radius} 周连同截止周本身归为截止附近，即第 {deadline_spans} 周。以转移的**目标周**判定阶段。以第 {origin} 周末为例，依次使用第 {origin + 1}–{origin + h} 周的矩阵，顺序为 **{phase_sequence}**。

训练集共有 **{len(train):,}** 次合法相邻转移，其中截止附近 **{phase_totals["deadline"]:,}** 次，普通周 **{phase_totals["ordinary"]:,}** 次。分别按行对计数归一化得到两个矩阵，退课态固定为吸收态。指定的零行规则是用 A 的同状态训练行回退，本次回退 **{fallback_count}** 行。

令 g(w) 表示第 w 周的阶段，eₛ 为当前状态的单位行向量，eᵂ 为退课态的单位列向量。第 t 周末起算的 {h} 周退课概率为

$$
\\widehat p_B(s,t) = e_s {product} e_W .
$$

由于退课态为吸收态，乘积的退课列即为截至预测期末的累计退课概率。

## 两类周的转移

![两类周转移矩阵](phase_matrix_heatmaps.png)

| 当前状态 | 下一周事件 | 截止附近 | 普通周 | 差值（百分点） |
|---|---|---:|---:|---:|
{key_rows_text}

分母为对应阶段与起始状态的训练转移数。未来 {h} 周退课风险综合了中间状态变化和各周的阶段，表中比例描述单周转移。

从 `00` 出发，下一周恢复访问的比例在截止附近为 **{resume.loc["deadline"].probability:.2%}**，普通周为 **{resume.loc["ordinary"].probability:.2%}**，直接进入正式退课的比例分别为 **{withdraw.loc["deadline"].probability:.2%}** 和 **{withdraw.loc["ordinary"].probability:.2%}**。普通周从 `AE` 出发的转移仅 **{ordinary_ae}** 条，该行比例需结合分母阅读。

![关键转移事件](key_transitions.png)

## 留出学生预测

两个模型在相同的 **{b["n_students"]:,}** 名测试学生及 **{b["n_samples"]:,}** 个学生周预测起点上比较，其中 **{b["n_positive"]:,}** 个起点的未来 {h} 周窗口内观察到退课，实际比例 **{b["observed_rate"]:.2%}**。同一学生的预测窗口可以重叠，阳性起点数按学生周计。

| 模型 | 平均预测风险 | Brier 分数 | 学生等权 Brier | 相对 A 的 Brier 差值 |
|---|---:|---:|---:|---:|
| A 齐次模型 | {a["mean_predicted_risk"]:.4%} | {a["brier_score"]:.8f} | {a["student_weighted_brier"]:.8f} | 0 |
| B 作业截止分段模型 | {b["mean_predicted_risk"]:.4%} | {b["brier_score"]:.8f} | {b["student_weighted_brier"]:.8f} | {b["delta_brier"]:+.8f} |

Brier 分数为所有起点的概率预测均方误差，越低越好。学生等权版本先在每名学生内部取平均，再对学生平均。{result}以学生为单位配对重抽样，固定两个已拟合的模型，得到差值的 95% 区间 **[{interval[0]:+.8f}, {interval[1]:+.8f}]**。{uncertainty}

![留出学生实际与预测退课比例](weekly_risk.png)

{origin_result}逐周结果在 `weekly_comparison.csv`。图中每个点是从该周末起算的滚动风险，竖线标记横轴范围内的 TMA 截止周。

## 补充核验

{sensitivity}

## 解释范围

截止附近的周与普通周同时对应不同的课程进度和资源安排，组别比例反映观察关联。普通周 `AE` 行中观察到 0 次退课，整行样本量为 {ordinary_ae}，因此不能把经验零频率视为真实风险为零。验证使用同一门课留出的学生，训练学生可以贡献完整分析窗口内的转移，因此这里评估同课程内的回顾性预测。区间描述固定模型下测试学生重抽样的不确定性。

来源：[Kuzilek 等原论文](https://doi.org/10.1007/978-3-319-98572-5_13) · [作者 R 分析与作业日历](https://people.ciirc.cvut.cz/~kuziljak/post/2018_04_12_student_behaviour_analysis/) · [OULAD 数据说明](https://doi.org/10.1038/sdata.2017.171)
"""
    (output / "B_创新扩展报告.md").write_text(report, encoding="utf-8")
