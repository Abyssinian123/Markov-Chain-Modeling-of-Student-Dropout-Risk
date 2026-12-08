import numpy as np
import pandas as pd
from scipy.linalg import solve
from .common import save_csv, save_json


def adjacent_transitions(df, state_col):
    x = df.sort_values(["id_student", "week"]).copy()
    g = x.groupby("id_student", sort=False)
    x["week_to"] = g.week.shift(-1)
    x["state_to"] = g[state_col].shift(-1)
    x = x.loc[x.week_to.eq(x.week + 1)]
    return x.rename(columns={"week": "week_from", state_col: "state_from"})


def r_shift_transitions(df, state_col="state_raw"):
    """Preserve author's global circular shift plus global last-week removal."""
    x = df.sort_values(["id_student", "week"]).copy()
    x["state_to"] = np.roll(x[state_col].to_numpy(), -1)
    x["target_id"] = np.roll(x.id_student.to_numpy(), -1)
    x = x.loc[x.week.ne(x.week.max())]
    if not x.id_student.eq(x.target_id).all():
        raise ValueError("R global shift created cross-student transitions")
    return x.rename(columns={"week": "week_from", state_col: "state_from"})


def count_transitions(transitions, states):
    if not set(transitions.state_from).union(transitions.state_to).issubset(states):
        raise ValueError("states omitted from transition matrix")
    return (
        pd.crosstab(transitions.state_from, transitions.state_to)
        .reindex(index=states, columns=states, fill_value=0)
        .astype(int)
    )


def estimate(counts, pooled_fallback=False):
    a = counts.to_numpy(dtype=float)
    sums = a.sum(axis=1)
    p = np.zeros_like(a)
    flags = []
    if pooled_fallback and sums[:-1].sum() == 0:
        raise ValueError("no legal training transitions")
    for i in range(len(a) - 1):
        if sums[i]:
            p[i] = a[i] / sums[i]
        elif pooled_fallback:
            p[i] = a[:-1].sum(axis=0) / a[:-1].sum()
            flags.append(counts.index[i])
        else:
            raise ValueError("zero observed row in strict reproduction")
    if pooled_fallback:
        p[-1, -1] = 1
    else:
        if not sums[-1]:
            raise ValueError("no absorbing observations in strict REPRO")
        p[-1] = a[-1] / sums[-1]
    return pd.DataFrame(p, index=counts.index, columns=counts.columns), flags


def absorption(p):
    q = p.iloc[:-1, :-1].to_numpy()
    r = p.iloc[:-1, -1:].to_numpy()
    rho = float(max(abs(np.linalg.eigvals(q))))
    if rho >= 1 - 1e-12:
        raise ValueError("nonabsorbing closed class: fundamental matrix undefined")
    n = solve(np.eye(len(q)) - q, np.eye(len(q)))
    return q, r, n, n.sum(axis=1), n @ r, rho


def save_model(counts, p, out):
    out.mkdir(parents=True, exist_ok=True)
    states = list(p.index)
    for name, frame in [("transition_counts", counts), ("transition_probabilities", p)]:
        save_csv(frame.rename_axis("state_from"), out / f"{name}.csv", index=True)
    q, r, n, t, b, rho = absorption(p)
    for name, a, cols in [
        ("Q", q, states[:-1]),
        ("R", r, [states[-1]]),
        ("N", n, states[:-1]),
        ("absorption_probabilities", b, [states[-1]]),
    ]:
        save_csv(
            pd.DataFrame(a, index=states[:-1], columns=cols).rename_axis("state_from"),
            out / f"{name}.csv",
            index=True,
        )
    save_csv(
        pd.DataFrame({"state": states[:-1], "expected_weeks": t}),
        out / "expected_absorption_time.csv",
    )
    save_json(
        {
            "spectral_radius_Q": rho,
            "inverse_residual_max": float(abs((np.eye(len(q)) - q) @ n - np.eye(len(q))).max()),
            "condition_number": float(np.linalg.cond(np.eye(len(q)) - q)),
        },
        out / "matrix_diagnostics.json",
    )
    return dict(p=p, counts=counts, q=q, r=r, n=n, t=t, b=b)


def reproduce(weekly, root, stats):
    out = root / "outputs/reproduction"
    rare = weekly.loc[weekly.state_raw.isin(["E0", "A0"]), "id_student"].drop_duplicates()
    save_csv(rare.to_frame(), out / "excluded_rare_state_students.csv")
    x = weekly.loc[~weekly.id_student.isin(rare)].copy()
    x["final_result_repro"] = x.final_result.replace({"Distinction": "Pass"})
    # Reconstruct this REPRO subset from the canonical weekly table + excluded IDs when needed.
    stats.update(
        students_excluded_rare=len(rare),
        students_after_rare_filter=x.id_student.nunique(),
        weekly_rows_after_rare_filter=len(x),
    )
    states = ["00", "0E", "EE", "AE", "Withdrawn"]
    models = {}
    freq = []
    for name, frame, ss in [
        ("before_rare_filter", weekly, ["00", "0E", "EE", "AE", "E0", "A0", "Withdrawn"]),
        ("P1", x, states),
        ("P2", x.loc[x.first_assessment_submitted.eq(1) & x.week.ge(5)], states),
        (
            "P3",
            x.loc[x.first_assessment_submitted.eq(0) & x.week.ge(5)],
            states[:3] + ["Withdrawn"],
        ),
    ]:
        for s in ss:
            freq.append(dict(group=name, state=s, count=int(frame.state_raw.eq(s).sum())))
        if name == "before_rare_filter":
            continue
        rt = r_shift_transitions(frame)
        safe = adjacent_transitions(frame, "state_raw")
        counts = count_transitions(rt, ss)
        pd.testing.assert_frame_equal(counts, count_transitions(safe, ss))
        p, _ = estimate(counts)
        models[name] = save_model(counts, p, out / name)
        stats[name + "_students"] = frame.id_student.nunique()
        stats[name + "_weekly_rows"] = len(frame)
        stats[name + "_transitions"] = len(rt)
    save_csv(pd.DataFrame(freq), out / "state_frequencies.csv")
    return models
