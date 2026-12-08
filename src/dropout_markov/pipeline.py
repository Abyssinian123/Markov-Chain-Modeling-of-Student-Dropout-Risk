"""One command: audit, reconstruct, reproduce, predict, validate, plot and report."""

import argparse
import sys

sys.dont_write_bytecode = True
import importlib.metadata
import json
import platform
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path

from .audit import read_and_audit
from .common import fingerprints, save_json, source_fingerprints
from .preprocess import build_weekly
from .markov import reproduce
from .prediction import baseline
from .references import compare_all
from .validation import validate
from .figures import make_figures
from .reporting import write_reports


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/reproduction.json")
    parser.add_argument("--test-size", type=float)
    parser.add_argument("--random-state", type=int)
    parser.add_argument("--prediction-week", type=int)
    parser.add_argument("--prediction-week-min", type=int)
    parser.add_argument("--prediction-week-max", type=int)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    root = args.root.resolve()
    config = Path(args.config)
    if not config.is_absolute():
        config = root / config
    cfg = json.loads(config.read_text(encoding="utf-8"))
    for key in [
        "test_size",
        "random_state",
        "prediction_week",
        "prediction_week_min",
        "prediction_week_max",
    ]:
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    if not (
        0 < cfg["test_size"] < 1
        and 1
        <= cfg["prediction_week_min"]
        <= cfg["prediction_week"]
        <= cfg["prediction_week_max"]
        <= cfg["week_max"] - cfg["horizon_weeks"]
    ):
        raise ValueError("invalid split or forecast origin/window")
    if cfg["assessment_type"] != "TMA" or cfg["smoothing_alpha"] != 0 or cfg["week_min"] != 1:
        raise ValueError("current strict reproduction requires TMA, week_min=1, no smoothing")
    for directory in [
        "outputs/data",
        "outputs/reproduction/audit",
        "outputs/baseline",
        "outputs/figures",
        "outputs/run",
        "outputs/reports",
    ]:
        (root / directory).mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    log = []

    def note(message):
        print(message, flush=True)
        log.append(message)
        (root / "outputs/run/run_log.txt").write_text("\n".join(log) + "\n", encoding="utf-8")

    from .data import verify_data

    verify_data(root, strict=True)
    note("1/8 Fingerprint raw files and run boundary unit tests")
    raw_before = fingerprints((root / "data/raw").glob("*.csv"))
    suite = unittest.defaultTestLoader.discover(str(root / "tests"))
    with (root / "outputs/run/unit_test_log.txt").open("w", encoding="utf-8") as f:
        result = unittest.TextTestRunner(stream=f, verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise AssertionError("boundary unit tests failed; see outputs/run/unit_test_log.txt")
    note("2/8 Audit all seven tables, chunking studentVle")
    tables = read_and_audit(root, cfg)
    note("3/8 Reconstruct complete weekly states")
    weekly, students, visits, schedule, stats = build_weekly(tables, cfg, root)
    note("4/8 Strict R-equivalent reproduction P1/P2/P3")
    models = reproduce(weekly, root, stats)
    note("5/8 Student split, unified samples, training-only baseline")
    weekly, transitions, samples, pred, p, metrics = baseline(weekly, students, schedule, cfg, root)
    note("6/8 Compare local author references and validate leakage/math")
    comparison = compare_all(models, stats, root)
    qc = validate(
        weekly,
        students,
        visits,
        tables,
        transitions,
        samples,
        pred,
        p,
        models,
        cfg,
        root,
        raw_before,
    )
    save_json(stats, root / "outputs/reproduction/stage_counts.json")
    note("7/8 Generate publication-style figures (PNG)")
    make_figures(models, pred, samples, cfg, root)
    note("8/8 Generate run-specific bilingual reproduction report")
    write_reports(root, cfg, stats, models, metrics, comparison, qc, weekly, samples, transitions)
    packages = [
        "pandas",
        "numpy",
        "scipy",
        "matplotlib",
        "seaborn",
        "scikit-learn",
        "beautifulsoup4",
    ]
    versions = {p: importlib.metadata.version(p) for p in packages}
    save_json(
        {
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": time.perf_counter() - started,
            "python": sys.version,
            "platform": platform.platform(),
            "package_versions": versions,
            "config": cfg,
            "raw_sha256": raw_before,
            "reference_sha256": fingerprints((root / "references/private").glob("*")),
            "source_sha256": source_fingerprints(root),
            "quality_checks_passed": int(qc.passed.sum()),
            "boundary_unit_tests_passed": result.testsRun,
        },
        root / "outputs/run/run_manifest.json",
    )
    note(
        f"COMPLETED: {len(qc)} quality checks + {result.testsRun} unit tests passed; {time.perf_counter() - started:.1f}s"
    )
    note(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
