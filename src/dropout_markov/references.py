"""Reference numbers are parsed from local author HTML; never feed the estimators."""

import re
import numpy as np
import pandas as pd
from bs4 import BeautifulSoup
from .common import save_csv, save_json


def author_references(root):
    soup = BeautifulSoup(
        (root / "references/private/original_R_analysis.html").read_text(encoding="utf-8"),
        "html.parser",
    )
    blocks = [p.get_text() for p in soup.select("pre")]
    refs = {}
    # Output block positions, retained as source locators; numerical values are parsed.
    for model, pi, ni in [("P1", 33, 37), ("P2", 49, 55), ("P3", 52, 57)]:
        lines = [re.sub(r"^##\s?", "", x).strip() for x in blocks[pi].splitlines()]
        states = lines[0].split()
        p = np.array([[float(x) for x in line.split()[1:]] for line in lines[1:] if line]) / 100
        ntext, ttext, btext = re.split(r"\$absorption_time|\$prob_of_absorption", blocks[ni])

        def matrix_tokens(text):
            return [
                re.split(r"\[\d+,\]\s*", line)[1].split()
                for line in text.splitlines()
                if re.search(r"\[\d+,\]", line)
            ]

        refs[model] = dict(
            states=states,
            p=p,
            n_tokens=matrix_tokens(ntext),
            t_tokens=matrix_tokens(ttext),
            b_tokens=matrix_tokens(btext),
            source=f"original_R_analysis.html pre[{pi}], pre[{ni}]",
        )
    freqs = {}
    for group, i in [("before_rare_filter", 29), ("P2", 45), ("P3", 47)]:
        freqs[group] = {}
        for line in blocks[i].splitlines():
            match = re.match(r"##\s*\d+\s+(\S+)\s+(\d+)\s*$", line)
            if match:
                freqs[group][match[1]] = int(match[2])
    return refs, freqs


def compare_all(models, stats, root):
    required = [
        root / "references/private" / name
        for name in ("original_R_analysis.html", "original_slides.html")
    ]
    if not all(p.is_file() for p in required):
        columns = [
            "source",
            "model",
            "quantity",
            "row",
            "column",
            "reference",
            "python_unrounded",
            "python_display",
            "difference",
            "tolerance",
            "match",
            "locator",
        ]
        result = pd.DataFrame(columns=columns).astype({"match": bool})
        save_csv(result, root / "outputs/reproduction/numeric_comparison.csv")
        save_csv(
            pd.DataFrame(
                columns=["source", "model", "quantity", "checks", "matches", "max_abs_difference"]
            ),
            root / "outputs/reproduction/comparison_summary.csv",
        )
        save_csv(
            pd.DataFrame(
                [
                    {
                        "status": "NOT_RUN",
                        "reason": "Optional private author HTML files are absent; see references/README.md",
                    }
                ]
            ),
            root / "outputs/reproduction/reference_availability.csv",
        )
        return result
    refs, freqs = author_references(root)
    # Literal transcription from paper.pdf p4, visually inspected. Apparent typo is NOT repaired.
    paper = {
        "P1": {
            "p": [
                [0.66, 0.29, 0.02, 0, 0.02],
                [0.13, 0.75, 0.09, 0.01, 0.01],
                [0.05, 0.45, 0.37, 0.11, 0.01],
                [0.03, 0.24, 0.63, 0.09, 0],
                [0, 0, 0, 0, 1],
            ],
            "t": [78, 81, 81, 82],
        },
        "P2": {
            "p": [
                [0.62, 0.35, 0.02, 0, 0.01],
                [0.13, 0.77, 0.08, 0.01, 0],
                [0.06, 0.59, 0.33, 0.01, 0],
                [0.01, 0.031, 0.59, 0.07, 0],
                [0, 0, 0, 0, 1],
            ],
            "t": [142, 145, 146, 146],
        },
        "P3": {
            "p": [
                [0.95, 0.03, 0, 0.02],
                [0.51, 0.41, 0.03, 0.05],
                [0.38, 0.38, 0, 0.25],
                [0, 0, 0, 1],
            ],
            "t": [50, 47, 37],
        },
    }
    save_json(
        {
            "source": "Kuzilek et al. (2018), accepted manuscript p.4; factual numeric comparison; see references/sources.json",
            "models": paper,
        },
        root / "outputs/reproduction/paper_numeric_reference.json",
    )
    rows = []

    def add(source, model, kind, row, col, expected, actual, tol, locator, display=None):
        rows.append(
            dict(
                source=source,
                model=model,
                quantity=kind,
                row=row,
                column=col,
                reference=float(expected),
                python_unrounded=float(actual),
                python_display=float(display) if display is not None else float(actual),
                difference=float(actual) - float(expected),
                tolerance=tol,
                match=bool(abs(actual - expected) <= tol + 1e-11),
                locator=locator,
            )
        )

    for name, m in models.items():
        ref = refs[name]
        for i, s in enumerate(ref["states"]):
            for j, z in enumerate(ref["states"]):
                a = m["p"].iloc[i, j]
                add(
                    "author_web",
                    name,
                    "P",
                    s,
                    z,
                    ref["p"][i, j],
                    a,
                    0.005,
                    ref["source"],
                    np.round(a, 2),
                )
                add(
                    "paper",
                    name,
                    "P",
                    s,
                    z,
                    paper[name]["p"][i][j],
                    a,
                    0.005,
                    "paper.pdf page 4",
                    np.round(a, 2),
                )
        for key, tokens in [
            ("N", "n_tokens"),
            ("time", "t_tokens"),
            ("absorption_probability", "b_tokens"),
        ]:
            actual = {"N": m["n"], "time": m["t"].reshape(-1, 1), "absorption_probability": m["b"]}[
                key
            ]
            for i, line in enumerate(ref[tokens]):
                for j, token in enumerate(line):
                    tol = 0.5 * 10 ** (-len(token.partition(".")[2])) if "." in token else 1e-9
                    add(
                        "author_web",
                        name,
                        key,
                        ref["states"][i],
                        ref["states"][j] if key == "N" else key,
                        float(token),
                        actual[i, j],
                        tol,
                        ref["source"],
                    )
        for i, t in enumerate(paper[name]["t"]):
            add(
                "paper",
                name,
                "time",
                ref["states"][i],
                "time",
                t,
                m["t"][i],
                1.0,
                "paper.pdf page 4 (integer display)",
                np.floor(m["t"][i]),
            )
    actual_freq = pd.read_csv(
        root / "outputs/reproduction/state_frequencies.csv", dtype={"state": str}
    )
    for group, counts in freqs.items():
        for state, n in counts.items():
            a = actual_freq.loc[
                actual_freq.group.eq(group) & actual_freq.state.eq(state), "count"
            ].iloc[0]
            add(
                "author_web",
                group,
                "state_frequency",
                state,
                "count",
                n,
                a,
                0,
                "R outputs pre[29,45,47]",
            )
    for key, n in [("resources", 452), ("raw_logs", 1210359), ("first_assessment_id", 34899)]:
        add(
            "author_web",
            "cohort",
            "data_count",
            key,
            "count",
            n,
            stats[key],
            0,
            "R outputs pre[6,8,10]",
        )
    soup = BeautifulSoup(
        (root / "references/private/original_R_analysis.html").read_text(encoding="utf-8"),
        "html.parser",
    )
    blocks = [p.get_text() for p in soup.select("pre")]
    plan = (
        pd.read_csv(
            root / "outputs/data/student_weekly_states.csv", usecols=["week", "planned_resources"]
        )
        .drop_duplicates("week")
        .set_index("week")
    )
    for line in blocks[17].splitlines():
        match = re.match(r"##\s*\d+\s+(\d+)\s+(\d+)\s*$", line)
        if match:
            week, count = map(int, match.groups())
            add(
                "author_web",
                "cohort",
                "planned_resources",
                str(week),
                "count",
                count,
                plan.loc[week, "planned_resources"],
                0,
                "R output pre[17]",
            )
    schedule = pd.read_csv(root / "outputs/data/assessment_schedule.csv").set_index("id_assessment")
    for line in blocks[10].splitlines():
        match = re.match(r"##\s*\d+\s+(\d+)\s+(\d+)\s+(\d+)\s*$", line)
        if match:
            assessment, day, week = map(int, match.groups())
            for col, value in [("deadline_day", day), ("deadline_week", week)]:
                add(
                    "author_web",
                    "cohort",
                    "assessment_schedule",
                    str(assessment),
                    col,
                    value,
                    schedule.loc[assessment, col],
                    0,
                    "R output pre[10]",
                )
    for group in ["P2", "P3"]:
        derived = sum(freqs[group].values()) / 25
        add(
            "author_web",
            group,
            "derived_student_count",
            "students",
            "count",
            derived,
            stats[group + "_students"],
            0,
            "derived: sum(pre[45/47] counts) / 25 weeks",
        )
    # Slides contain raw Markdown tables inside textarea, not DOM table elements.
    slide_soup = BeautifulSoup(
        (root / "references/private/original_slides.html").read_text(encoding="utf-8"),
        "html.parser",
    )
    area = slide_soup.find("textarea")
    slide_tables = BeautifulSoup(
        area.get_text() if area else str(slide_soup), "html.parser"
    ).find_all("table")
    for name, table in zip(["P1", "P2", "P3"], slide_tables):
        vals = [
            [float(td.get_text()) / 100 for td in tr.find_all("td")[1:]]
            for tr in table.find_all("tr")
            if tr.find_all("td")
        ]
        for i, line in enumerate(vals):
            for j, v in enumerate(line):
                add(
                    "slides",
                    name,
                    "P",
                    refs[name]["states"][i],
                    refs[name]["states"][j],
                    v,
                    models[name]["p"].iloc[i, j],
                    0.005,
                    "original_slides.html Results tables",
                )
    result = pd.DataFrame(rows)
    save_csv(result, root / "outputs/reproduction/numeric_comparison.csv")
    save_csv(
        result.groupby(["source", "model", "quantity"], sort=False)
        .agg(
            checks=("match", "size"),
            matches=("match", "sum"),
            max_abs_difference=("difference", lambda s: s.abs().max()),
        )
        .reset_index(),
        root / "outputs/reproduction/comparison_summary.csv",
    )
    # Explicit absence is preferable to inventing reference counts or matrices.
    save_csv(
        pd.DataFrame(
            [
                {
                    "source": "paper",
                    "quantity": "N, absorption probabilities, counts, stage sizes",
                    "availability": "not numerically reported",
                },
                {
                    "source": "author_web",
                    "quantity": "transition counts, most intermediate stage sizes, number of excluded unique students",
                    "availability": "not explicitly reported; compute locally only",
                },
            ]
        ),
        root / "outputs/reproduction/reference_availability.csv",
    )
    return result
