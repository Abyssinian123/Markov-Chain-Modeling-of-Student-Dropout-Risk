"""Publish allowlisted aggregates only; never copy arbitrary output directories."""

import json
import shutil
from pathlib import Path
import pandas as pd
from dropout_markov.common import file_sha256

ROOT = Path(__file__).resolve().parents[1]
TABLES = {
    "baseline": [
        "metrics_A_BASE",
        "metrics_by_week",
        "calibration_by_state",
        "transition_counts",
        "transition_probabilities",
        "row_diagnostics",
    ],
    "deadline": [
        "metrics_B_DEADLINE",
        "weekly_comparison",
        "key_transitions",
        "row_diagnostics",
        "transition_counts_deadline",
        "transition_counts_ordinary",
        "transition_probabilities_deadline",
        "transition_probabilities_ordinary",
    ],
    "inactivity": [
        "metrics_INACTIVITY",
        "metrics_by_week",
        "robustness_by_group",
        "recovery_withdrawal_by_inactivity",
        "subgroup_00_risk_by_inactivity",
        "transition_counts",
        "transition_probabilities",
        "row_diagnostics",
    ],
    "hazard": [
        "metrics",
        "fold_metrics",
        "weekly_metrics",
        "paired_comparisons_2013J",
        "hazard_coefficients",
        "conditional_activity_matrix",
        "weekly_hazards_2013J",
    ],
    "transfer": ["metrics", "weekly_metrics", "paired_comparisons"],
    "multicohort": [
        "metrics_2014J",
        "weekly_metrics_2014J",
        "validation_metrics",
        "validation_by_cohort",
        "cohort_audit",
    ],
    "reproduction": [
        "state_frequencies",
        "numeric_comparison",
        "comparison_summary",
        "reference_availability",
    ],
    "reproduction/audit": ["raw_table_audit", "foreign_key_audit", "selected_table_counts"],
    "run": ["quality_checks"],
}
JSON_FILES = [
    "run/run_manifest.json",
    "run/experiment_manifest.json",
    "reproduction/stage_counts.json",
    "deadline/run_manifest_B.json",
    "inactivity/structural_checks.json",
    "inactivity/model_provenance.json",
    "hazard/manifest.json",
    "hazard/external_cohort_audit.json",
    "transfer/run_manifest.json",
    "multicohort/run_manifest.json",
    "multicohort/locked_selection.json",
]
FIGURES = {
    "figures": [
        "P1_heatmap.png",
        "P2_heatmap.png",
        "P3_heatmap.png",
        "expected_absorption_times.png",
        "baseline_calibration_distribution.png",
        "inactivity_heatmap.png",
        "risk_vs_observed_by_inactivity.png",
        "recovery_by_inactivity.png",
    ],
    "deadline": ["phase_matrix_heatmaps.png", "key_transitions.png", "weekly_risk.png"],
    "hazard": ["model_comparison.png", "weekly_transfer_risk.png"],
    "transfer": ["跨批次_Brier对比.png", "跨批次_逐周风险.png"],
    "multicohort": ["多批次_分模块结果.png", "多批次_验证选模.png"],
}


def export(root=ROOT):
    root = Path(root)
    source, destination = root / "outputs", root / "results"
    files = [f"{folder}/{name}.csv" for folder, names in TABLES.items() for name in names]
    for model in ["P1", "P2", "P3"]:
        files += [
            f"reproduction/{model}/{name}.csv"
            for name in [
                "transition_counts",
                "transition_probabilities",
                "Q",
                "R",
                "N",
                "absorption_probabilities",
                "expected_absorption_time",
            ]
        ]
    files += JSON_FILES
    files += [f"{folder}/{name}" for folder, names in FIGURES.items() for name in names]
    # Validate the complete selection before writing any public files.
    for relative in files:
        path = source / relative
        if not path.is_file():
            raise FileNotFoundError(f"Missing aggregate {relative}; run all experiments first")
        if path.suffix == ".csv":
            columns = set(pd.read_csv(path, nrows=0).columns.str.lower())
            if columns.intersection({"id_student", "student_id", "p_pred", "y_true"}):
                raise ValueError(f"Student-level fields in {relative}; export refused")
        if path.suffix == ".json":
            text = path.read_text(encoding="utf-8")
            if ":\\" in text or "/Users/" in text:
                raise ValueError(f"Absolute local path in {relative}; export refused")
    for relative in files:
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.suffix in {".csv", ".json"}:
            # Stable published hashes across Windows and Unix Git checkouts.
            target.write_bytes((source / relative).read_bytes().replace(b"\r\n", b"\n"))
        else:
            shutil.copy2(source / relative, target)
    manifest = {
        "description": "Aggregate-only outputs; OULAD-derived tables/charts: CC BY 4.0, see NOTICE.md.",
        "files_sha256": {
            relative: file_sha256(destination / relative) for relative in sorted(files)
        },
    }
    (destination / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Exported {len(files)} aggregate files; no student records or individual predictions.")


if __name__ == "__main__":
    export()
