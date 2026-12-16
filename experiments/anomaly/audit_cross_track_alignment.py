"""Data-private alignment audit: 18-feature candidate vs 29-feature supervised track.

Checks that local independently created matrices describe identical train,
validation, and test TRANSACTIONS, not merely equal row counts. Does NOT test
feature-matrix equality (feature sets differ), anomaly model performance, or
equivalence to historical Unsup03.py. Prints aggregated evidence only.

Run locally from repo root after both preprocessors:
    python experiments/anomaly/audit_cross_track_alignment.py
Override with --supervised DIR --anomaly DIR. No raw inputs committed.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PARTITIONS = ("train", "validation", "test")


def _load(folder: Path, part: str):
    required = {name: folder / f"{name}_{part}.csv"
                for name in ("X", "y", "meta")}
    missing = [str(p) for p in required.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing private input files: " + ", ".join(missing))
    features = pd.read_csv(required["X"])
    labels = pd.read_csv(required["y"])
    meta = pd.read_csv(required["meta"], dtype={"transaction_id": "string"})
    if "has_cbk" not in labels or not {"transaction_id", "transaction_date"}.issubset(meta):
        raise ValueError(f"Missing label/metadata columns for {part}")
    if not (len(features) == len(labels) == len(meta)):
        raise ValueError(f"Misaligned X/y/meta lengths in {part}: {folder}")
    if meta.transaction_id.isna().any() or meta.transaction_id.duplicated().any():
        raise ValueError(f"Missing or duplicated IDs in {part}: {folder}")
    meta["transaction_date"] = pd.to_datetime(meta.transaction_date, errors="raise")
    if meta.transaction_date.isna().any():
        raise ValueError(f"Null dates in {part}: {folder}")
    labels["has_cbk"] = pd.to_numeric(labels.has_cbk, errors="raise")
    if labels.has_cbk.isna().any() or (~labels.has_cbk.isin((0, 1))).any():
        raise ValueError(f"Nonbinary labels in {part}: {folder}")
    numeric = features.to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError(f"Nonfinite features in {part}: {folder}")
    return features, labels, meta


def verify(supervised: Path, anomaly: Path, expected=(1908, 533, 758)):
    if supervised.resolve() == anomaly.resolve():
        raise ValueError("Different track directories are required")
    details = []
    seen = {"supervised": set(), "anomaly": set()}
    for i, partition in enumerate(PARTITIONS):
        a_x, a_y, a_meta = _load(supervised, partition)
        b_x, b_y, b_meta = _load(anomaly, partition)
        if len(a_x.columns) != 29 or len(b_x.columns) != 18:
            raise ValueError(f"Wrong feature counts in {partition}")
        if len(a_meta) != len(b_meta) or len(a_meta) != expected[i]:
            raise AssertionError(f"Unexpected population in {partition}")
        # Compare as maps to detect both missing IDs and row-order discrepancies.
        ids_a = a_meta.transaction_id.tolist()
        ids_b = b_meta.transaction_id.tolist()
        if ids_a != ids_b:
            raise AssertionError(f"Transaction IDs or order disagree in {partition}")
        if not a_meta.transaction_date.equals(b_meta.transaction_date):
            raise AssertionError(f"Dates disagree in {partition}")
        if not a_y.has_cbk.reset_index(drop=True).equals(
            b_y.has_cbk.reset_index(drop=True)
        ):
            raise AssertionError(f"Labels disagree in {partition}")
        for name, ids in (("supervised", ids_a), ("anomaly", ids_b)):
            overlap = seen[name].intersection(ids)
            if overlap:
                raise AssertionError("Transaction ID overlap across partitions")
            seen[name].update(ids)
        details.append({
            "partition": partition, "rows": len(a_meta),
            "chargebacks": int(a_y.has_cbk.sum()),
            "supervised_features": a_x.shape[1], "anomaly_features": b_x.shape[1],
            "identity_date_label_order": "MATCH",
        })
    return pd.DataFrame(details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--supervised", type=Path, default=ROOT / "artifacts" / "processed")
    parser.add_argument("--anomaly", type=Path, default=ROOT / "processed_data")
    args = parser.parse_args()
    report = verify(args.supervised, args.anomaly)
    print(report.to_string(index=False))
    print("Source population matches on all three partitions. "
          "This does NOT establish original Unsup03 numerical equivalence.")


if __name__ == "__main__":
    main()
