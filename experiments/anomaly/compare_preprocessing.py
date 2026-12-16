"""Compare original Unsup03 outputs against reconstructed 18-feature outputs LOCALLY.

No raw data or row identifiers are printed or exported. Does not declare model
reproduction; only verifies preprocessed matrices, labels, metadata and schema.
Run from repository root:
  python experiments/anomaly/compare_preprocessing.py \
      --historical /secure/original_processed_data \
      --candidate /secure/reconstructed_processed_data
Exit code 0 means required checks passed for the two supplied directories;
it does NOT establish provenance of the purported historical directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for piece in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(piece)
    return h.hexdigest()


def run(historical, candidate, atol, rtol):
    checks = []
    if historical.resolve() == candidate.resolve():
        raise ValueError("Historical and candidate directories MUST differ")
    for split in ("train", "validation", "test"):
        for filename in (f"X_{split}.csv", f"y_{split}.csv", f"meta_{split}.csv"):
            a_path, b_path = historical / filename, candidate / filename
            if not a_path.is_file() or not b_path.is_file():
                checks.append((filename, "MISSING_FILE", None, None, None))
                continue
            # Read labels and metadata as text to preserve raw identifier forms\n            # (e.g. "000123" != "123") before any typed date conversion.\n            if filename.startswith("X_"):\n                a, b = pd.read_csv(a_path), pd.read_csv(b_path)\n            else:\n                a = pd.read_csv(a_path, dtype="string", keep_default_na=False)\n                b = pd.read_csv(b_path, dtype="string", keep_default_na=False)
            if a.shape != b.shape or list(a.columns) != list(b.columns):
                checks.append((filename, "SHAPE_OR_COLUMNS_DIFFER", None, None, None))
                continue
            if filename.startswith("X_"):
                aa = a.to_numpy(dtype="float64")
                bb = b.to_numpy(dtype="float64")
                if not np.isfinite(aa).all() or not np.isfinite(bb).all():
                    checks.append((filename, "NONFINITE", None, None, None))
                    continue
                delta = np.abs(aa - bb)
                max_delta = float(delta.max()) if delta.size else 0.
                same = bool(np.allclose(aa, bb, atol=atol, rtol=rtol))
                checks.append((filename, "MATCH" if same else "NUMERIC_MISMATCH",
                               len(a), len(a.columns), max_delta))
            else:
                # Preserve string representation for IDs and use datetime comparison for dates.
                for col in a.columns:
                    if "date" in col.lower():
                        a[col] = pd.to_datetime(a[col], errors="raise")
                        b[col] = pd.to_datetime(b[col], errors="raise")
                    else:
                        a[col] = a[col].astype("string")
                        b[col] = b[col].astype("string")
                same = a.equals(b)
                checks.append((filename, "MATCH" if same else "ROW_VALUES_DIFFER",
                               len(a), len(a.columns), None))

    original_cols = historical / "feature_columns.json"
    candidate_cols = candidate / "feature_columns.json"
    if original_cols.is_file() and candidate_cols.is_file():
        x = json.loads(original_cols.read_text(encoding="utf-8"))
        y = json.loads(candidate_cols.read_text(encoding="utf-8"))
        checks.append(("feature_columns.json", "MATCH" if x == y else "FEATURE_ORDER_DIFFER",
                       len(x), len(y), None))
    else:
        checks.append(("feature_columns.json", "MISSING_FILE", None, None, None))

    print("Local comparison (no row-level data or IDs displayed):")
    for name, result, rows, cols, max_delta in checks:
        summary = f"{name}: {result}"
        if rows is not None:
            summary += f" | rows={rows} columns={cols}"
        if max_delta is not None:
            summary += f" | max_abs_delta={max_delta:.9g}"
        print(summary)
    failures = [x for x in checks if x[1] != "MATCH"]
    print(f"Checked={len(checks)} Failed={len(failures)}")
    print("No claim of original-data provenance or historical model reproduction is made.")
    return 0 if not failures else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--atol", type=float, default=1e-6)
    parser.add_argument("--rtol", type=float, default=1e-6)
    args = parser.parse_args()
    if args.atol < 0 or args.rtol < 0:
        parser.error("Tolerances must be nonnegative")
    return run(args.historical, args.candidate, args.atol, args.rtol)


if __name__ == "__main__":
    sys.exit(main())
