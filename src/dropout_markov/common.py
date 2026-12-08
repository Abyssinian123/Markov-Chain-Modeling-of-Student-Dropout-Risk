import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_csv(frame, path, index=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=index, encoding="utf-8", float_format="%.17g")


def save_json(obj, path):
    Path(path).write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, default=_json), encoding="utf-8"
    )


def _json(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(type(obj))


def fingerprints(paths):
    result = {}
    for p in sorted(paths):
        with p.open("rb") as f:
            result[p.name] = hashlib.file_digest(f, "sha256").hexdigest()
    return result


def source_fingerprints(root):
    """Use repository-relative keys so repeated module names cannot collide."""
    paths = list((root / "src").rglob("*.py")) + list((root / "tests").glob("*.py"))
    paths += list((root / "scripts").glob("*.py"))
    paths += list((root / "configs").glob("*.json")) + [
        root / "run.py",
        root / "requirements.txt",
        root / "pyproject.toml",
    ]
    result = {}
    for path in sorted(paths):
        with path.open("rb") as stream:
            result[path.relative_to(root).as_posix()] = hashlib.file_digest(
                stream, "sha256"
            ).hexdigest()
    return result


def activity_week(days):
    """R: exclude negative dates BEFORE calling; if_else(date==0,1,date)."""
    return np.ceil(np.maximum(days, 1) / 7).astype(int)


def date_week(days):
    """R ceiling, including day zero, negative dates and missing values."""
    return np.ceil(days / 7).astype("Int64")


def markdown_table(df):
    def fmt(x):
        if pd.isna(x):
            return "—"
        return f"{x:.8g}" if isinstance(x, float) else str(x)

    return (
        "| "
        + " | ".join(df.columns)
        + " |\n| "
        + " | ".join(["---"] * len(df.columns))
        + " |\n"
        + "\n".join(
            "| " + " | ".join(fmt(x) for x in row) + " |"
            for row in df.itertuples(index=False, name=None)
        )
    )
