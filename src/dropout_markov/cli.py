"""One command line for the reproduction and all extension experiments."""

import argparse
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment",
        choices=[
            "all",
            "reproduction",
            "deadline",
            "inactivity",
            "hazard",
            "transfer",
            "multicohort",
        ],
        default="all",
    )
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Repository checkout root")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if not (root / "configs/reproduction.json").is_file():
        parser.error("Run from the repository root, or supply --root PATH")
    from .data import verify_data

    verify_data(root, strict=True)
    selected = args.experiment
    if selected in {"all", "reproduction"}:
        from .pipeline import main as reproduce

        reproduce(["--root", str(root)])
    elif selected != "multicohort" and not (root / "outputs/run/run_manifest.json").is_file():
        parser.error("First run: python run.py --experiment reproduction")
    if selected in {"all", "deadline"}:
        from .experiments.deadline import run

        run(root, root / "outputs/deadline")
    if selected in {"all", "inactivity"}:
        from .inactivity import run
        from .inactivity_figures import make_figures

        result = run(root)
        make_figures(result["p"], result["recovery"], result["subgroup"], root / "outputs/figures")
    if selected in {"all", "hazard"}:
        from .experiments.hazard import run

        run(root, root / "outputs/hazard", root / "configs/hazard.json")
    if selected in {"all", "transfer"}:
        if not (root / "outputs/hazard/hazard_coefficients.csv").is_file():
            parser.error("First run: python run.py --experiment hazard")
        from .experiments.transfer import run

        run(
            root, root / "outputs/hazard", root / "outputs/transfer", root / "configs/transfer.json"
        )
    if selected in {"all", "multicohort"}:
        from .experiments.multicohort import run

        run(root, root / "outputs/multicohort", root / "configs/multicohort.json")
    from datetime import datetime, timezone
    from .common import save_json, source_fingerprints

    out = root / "outputs/run"
    out.mkdir(parents=True, exist_ok=True)
    save_json(
        {
            "requested_experiment": selected,
            "status": "COMPLETED",
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_sha256": source_fingerprints(root),
            "raw_sha256": verify_data(root),
        },
        out / "experiment_manifest.json",
    )


if __name__ == "__main__":
    main()
