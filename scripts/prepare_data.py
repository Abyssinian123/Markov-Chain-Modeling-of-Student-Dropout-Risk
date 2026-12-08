"""Download or check the seven original OULAD tables."""

import argparse
from pathlib import Path
from dropout_markov.data import download_data, verify_data

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--download", action="store_true")
    group.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    hashes = download_data(root) if args.download else verify_data(root)
    print(f"Verified {len(hashes)} OULAD CSV files (SHA-256).")
