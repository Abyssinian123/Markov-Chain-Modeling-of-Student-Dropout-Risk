"""Read-only audit of all seven tables, chunking the large activity log."""

import numpy as np
import pandas as pd
from .common import save_csv, save_json

COURSE = ["code_module", "code_presentation"]
STUDENT = COURSE + ["id_student"]
SITE = COURSE + ["id_site"]
KEYS = {
    "courses": COURSE,
    "assessments": ["id_assessment"],
    "vle": SITE,
    "studentInfo": STUDENT,
    "studentRegistration": STUDENT,
    "studentAssessment": ["id_assessment", "id_student"],
    "studentVle": STUDENT + ["id_site", "date"],
}


def select_course(df, cfg):
    return df.loc[
        (df.code_module == cfg["code_module"]) & (df.code_presentation == cfg["code_presentation"])
    ].copy()


def read_and_audit(root, cfg):
    raw = root / "data/raw"
    out = root / "outputs/reproduction/audit"
    tables, schema, counts, relations = {}, [], [], []
    for name in KEYS:
        if name != "studentVle":
            # Accept the official '?' sentinel as well as empty missing fields.
            df = pd.read_csv(raw / f"{name}.csv", na_values=["?"])
            tables[name] = df
            for col in df:
                schema.append(
                    dict(
                        table=name,
                        field=col,
                        dtype=str(df[col].dtype),
                        nulls=int(df[col].isna().sum()),
                    )
                )
            counts.append(
                dict(
                    table=name,
                    rows=len(df),
                    columns=len(df.columns),
                    key=" + ".join(KEYS[name]),
                    duplicate_key_rows=int(df.duplicated(KEYS[name]).sum()),
                )
            )

    def fk(child, parent, keys, label):
        n = len(
            child.merge(parent[keys].drop_duplicates(), on=keys, how="left", indicator=True).query(
                '_merge == "left_only"'
            )
        )
        relations.append(dict(relation=label, keys=" + ".join(keys), orphan_rows=n))

    for name in ["assessments", "vle", "studentInfo", "studentRegistration"]:
        fk(tables[name], tables["courses"], COURSE, name + " -> courses")
    fk(
        tables["studentRegistration"],
        tables["studentInfo"],
        STUDENT,
        "studentRegistration -> studentInfo",
    )
    fk(
        tables["studentAssessment"],
        tables["assessments"],
        ["id_assessment"],
        "studentAssessment -> assessments",
    )
    assessed = tables["studentAssessment"].merge(
        tables["assessments"][["id_assessment"] + COURSE],
        on="id_assessment",
        validate="many_to_one",
    )
    fk(
        assessed,
        tables["studentInfo"],
        STUDENT,
        "studentAssessment (assessment course) -> studentInfo",
    )

    selected, hashes, log_nulls, nrows = [], [], None, 0
    orphans = {"student": 0, "site": 0, "course": 0}
    dtypes = {}
    for chunk in pd.read_csv(raw / "studentVle.csv", chunksize=500_000, na_values=["?"]):
        nrows += len(chunk)
        log_nulls = chunk.isna().sum() if log_nulls is None else log_nulls + chunk.isna().sum()
        dtypes.update({c: str(chunk[c].dtype) for c in chunk})
        hashes.append(pd.util.hash_pandas_object(chunk[KEYS["studentVle"]], index=False).to_numpy())
        for label, parent, keys in [
            ("student", tables["studentInfo"], STUDENT),
            ("site", tables["vle"], SITE),
            ("course", tables["courses"], COURSE),
        ]:
            chk = chunk[keys].merge(
                parent[keys].drop_duplicates(), on=keys, how="left", indicator=True
            )
            orphans[label] += int((chk._merge == "left_only").sum())
        selected.append(select_course(chunk, cfg))
    # Hash duplicate diagnostic (64-bit collision theoretically possible); no row is deleted by this audit.
    all_hash = np.concatenate(hashes)
    counts.append(
        dict(
            table="studentVle",
            rows=nrows,
            columns=len(dtypes),
            key=" + ".join(KEYS["studentVle"]),
            duplicate_key_rows=nrows - len(np.unique(all_hash)),
        )
    )
    for c in dtypes:
        schema.append(dict(table="studentVle", field=c, dtype=dtypes[c], nulls=int(log_nulls[c])))
    for label, value in orphans.items():
        relations.append(
            dict(relation="studentVle -> " + label, keys="composite course keys", orphan_rows=value)
        )
    save_csv(pd.DataFrame(schema), out / "raw_table_schema.csv")
    save_csv(pd.DataFrame(counts), out / "raw_table_audit.csv")
    save_csv(pd.DataFrame(relations), out / "foreign_key_audit.csv")
    selected_tables = {k: select_course(v, cfg) for k, v in tables.items() if "code_module" in v}
    selected_tables["studentAssessment"] = (
        tables["studentAssessment"]
        .loc[
            tables["studentAssessment"].id_assessment.isin(
                selected_tables["assessments"].id_assessment
            )
        ]
        .copy()
    )
    selected_tables["studentVle"] = pd.concat(selected, ignore_index=True)
    save_csv(
        pd.DataFrame([dict(table=k, rows=len(v)) for k, v in selected_tables.items()]),
        out / "selected_table_counts.csv",
    )
    save_json(
        {
            "log_duplicate_check": "64-bit pandas row hashes; diagnostic only",
            "foreign_key_results_file": "foreign_key_audit.csv",
        },
        out / "audit_notes.json",
    )
    return selected_tables
