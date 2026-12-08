"""Obtain the official OULAD archive; never overwrite existing inputs implicitly."""

import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

DATA_URL = "https://archive.ics.uci.edu/static/public/349/open%2Buniversity%2Blearning%2Banalytics%2Bdataset.zip"


def verify_data(root, strict=True):
    root = Path(root)
    manifest = json.loads((root / "data/checksums.json").read_text(encoding="utf-8"))
    expected = manifest["sha256"]
    missing = [name for name in expected if not (root / "data/raw" / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing OULAD files: {', '.join(missing)}. Run python scripts/prepare_data.py --download"
        )
    actual = {}
    for name in expected:
        with (root / "data/raw" / name).open("rb") as stream:
            actual[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    mismatches = [name for name in expected if actual[name] != expected[name]]
    known = manifest.get("accepted_snapshots", {"default": expected})
    if strict and mismatches and actual not in known.values():
        raise ValueError(
            f"Input snapshot checksum mismatch: {mismatches}. See data/README.md; inputs were not modified."
        )
    return actual


def download_data(root):
    root = Path(root)
    raw = root / "data/raw"
    expected = json.loads((root / "data/checksums.json").read_text(encoding="utf-8"))["sha256"]
    if any((raw / name).exists() for name in expected):
        raise FileExistsError(
            "Existing CSV inputs found; run --check or use an empty data/raw directory."
        )
    raw.mkdir(parents=True, exist_ok=True)
    # Stage outside data/raw; only seven exact, validated CSV names are installed.
    with tempfile.TemporaryDirectory(prefix="oulad-") as temp:
        stage = Path(temp)
        archive = stage / "oulad.zip"
        with urlopen(DATA_URL, timeout=120) as response, archive.open("wb") as target:
            shutil.copyfileobj(response, target)
        with ZipFile(archive) as source:
            for name, digest in expected.items():
                members = [x for x in source.namelist() if Path(x).name == name]
                if len(members) != 1:
                    raise ValueError(f"Archive does not contain exactly one {name}")
                target = stage / name
                with source.open(members[0]) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                with target.open("rb") as stream:
                    actual = hashlib.file_digest(stream, "sha256").hexdigest()
                if actual != digest:
                    raise ValueError(
                        f"Official archive snapshot differs at {name}; no CSV files installed."
                    )
        for name in expected:
            shutil.copy2(stage / name, raw / name)
    return verify_data(root)
