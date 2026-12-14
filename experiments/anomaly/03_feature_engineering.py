# -*- coding: utf-8 -*-
"""Reconstructed 18-feature anomaly preprocessing (NOT recovered original Unsup03.py).

Based on the audited description of Unsup03.py and the verified, causal history
function from the 29-feature supervised implementation. This is a candidate
reconstruction. Equality to the original historical matrices / model scores
remains UNVERIFIED until compared against original artifacts and retrained.

Run from anywhere:
    python experiments/anomaly/03_feature_engineering.py --input /secure/df1.csv

The original payment records and row-level outputs must stay local/private.
"""
from __future__ import annotations

import argparse
import ast
from collections import defaultdict, deque
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "experiments" / "supervised" / "02_feature_engineering.py"
TRAIN_END = pd.Timestamp("2019-11-25")
VALIDATION_END = pd.Timestamp("2019-11-29")

FEATURE_COLUMNS = [
    "log_transaction_amount",
    "device_missing",
    "hour_sin", "hour_cos", "weekday_sin", "weekday_cos",
    "log_user_prior_count", "log_user_prior_1h", "log_user_prior_24h",
    "log_card_prior_count", "log_card_prior_1h", "log_card_prior_24h",
    "log_device_prior_count", "log_device_prior_1h", "log_device_prior_24h",
    "log_merchant_prior_count", "log_merchant_prior_1h", "log_merchant_prior_24h",
]
ENTITIES = ("user", "card", "device", "merchant")
FORBIDDEN = {"has_cbk", "transaction_id", "merchant_id", "user_id", "card_number", "device_id"}
assert len(FEATURE_COLUMNS) == len(set(FEATURE_COLUMNS)) == 18
assert not FORBIDDEN.intersection(FEATURE_COLUMNS)


def causal_history_function():
    """Reuse reviewed 29-feature causal history code WITHOUT executing its IO."""
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
    node = next(
        (n for n in tree.body if isinstance(n, ast.FunctionDef)
         and n.name == "build_causal_behavioral_features"),
        None,
    )
    if node is None:
        raise RuntimeError("Audited causal-history function missing: " + str(SOURCE))
    unit = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
    env = {"np": np, "pd": pd, "defaultdict": defaultdict, "deque": deque}
    exec(compile(unit, str(SOURCE), "exec"), env)
    return env[node.name]


def engineer_18(data):
    required = {
        "transaction_id", "transaction_date", "transaction_amount",
        "user_id", "card_number", "device_id", "merchant_id", "has_cbk",
    }
    missing = required - set(data.columns)
    if missing:
        raise ValueError("Missing columns: " + ", ".join(sorted(missing)))
    if data["transaction_id"].isna().any() or data["transaction_id"].duplicated().any():
        raise ValueError("Transaction IDs must be present and unique")
    df = data.copy()
    df["transaction_date"] = pd.to_datetime(df["transaction_date"], errors="raise")
    df["transaction_amount"] = pd.to_numeric(df["transaction_amount"], errors="raise")
    df["has_cbk"] = pd.to_numeric(df["has_cbk"], errors="raise")
    if df["transaction_date"].isna().any() or df["transaction_amount"].isna().any():
        raise ValueError("Missing dates or amounts")
    if (~df["has_cbk"].isin([0, 1])).any() or df["has_cbk"].isna().any():
        raise ValueError("has_cbk must be binary with no missing values")
    if (df["transaction_amount"] < 0).any() or not np.isfinite(df["transaction_amount"]).all():
        raise ValueError("Amounts must be finite and nonnegative")
    df = df.sort_values(["transaction_date", "transaction_id"]).reset_index(drop=True)
    out = causal_history_function()(df)
    out["log_transaction_amount"] = np.log1p(out["transaction_amount"])
    out["device_missing"] = out["device_id"].isna().astype(np.int8)
    hour = (
        out["transaction_date"].dt.hour
        + out["transaction_date"].dt.minute / 60
        + out["transaction_date"].dt.second / 3600
    )
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    weekday = out["transaction_date"].dt.dayofweek
    out["weekday_sin"] = np.sin(2 * np.pi * weekday / 7)
    out["weekday_cos"] = np.cos(2 * np.pi * weekday / 7)
    for entity in ENTITIES:
        for suffix in ("count", "1h", "24h"):
            name = f"{entity}_prior_{suffix}"
            out[f"log_{name}"] = np.log1p(out[name])
    matrix = out[FEATURE_COLUMNS]
    if not np.isfinite(matrix.to_numpy(dtype=float)).all():
        raise ValueError("Engineered predictors contain missing/invalid values")
    return out


def prepare(data):
    engineered = engineer_18(data)
    masks = {
        "train": engineered.transaction_date < TRAIN_END,
        "validation": (engineered.transaction_date >= TRAIN_END) &
                      (engineered.transaction_date < VALIDATION_END),
        "test": engineered.transaction_date >= VALIDATION_END,
    }
    scaler = StandardScaler()
    result = {}
    for name, mask in masks.items():
        part = engineered.loc[mask].reset_index(drop=True)
        if part.empty:
            raise ValueError(f"Empty chronological partition: {name}")
        result[name] = {
            "X": part[FEATURE_COLUMNS].copy(),
            "y": part[["has_cbk"]].astype(int).copy(),
            "meta": part[["transaction_id", "transaction_date"]].copy(),
        }
    scaler.fit(result["train"]["X"])
    for name in result:
        x = result[name]["X"]
        result[name]["X_scaled"] = pd.DataFrame(scaler.transform(x), columns=FEATURE_COLUMNS)
    return result, scaler


def export(result, scaler, destination):
    destination.mkdir(parents=True, exist_ok=True)
    # The historical anomaly benchmark consumes scaled matrices named X_*.csv.
    for name, parts in result.items():
        for key, filename in (
            ("X_scaled", f"X_{name}.csv"),
            ("y", f"y_{name}.csv"),
            ("meta", f"meta_{name}.csv"),
        ):
            parts[key].to_csv(destination / filename, index=False)
    (destination / "feature_columns.json").write_text(
        json.dumps(FEATURE_COLUMNS, indent=2), encoding="utf-8"
    )
    joblib.dump(scaler, destination / "standard_scaler.joblib")
    summary = pd.DataFrame([
        {"split": name, "transactions": len(parts["y"]),
         "chargebacks": int(parts["y"]["has_cbk"].sum())}
        for name, parts in result.items()
    ])
    summary.to_csv(destination / "split_summary.csv", index=False)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "df1.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "processed_data")
    args = parser.parse_args()
    df = pd.read_csv(
        args.input, sep=";", dtype={"card_number": "string"},
        parse_dates=["transaction_date"],
    )
    result, scaler = prepare(df)
    summary = export(result, scaler, args.output)
    print(summary.to_string(index=False))
    print("RECONSTRUCTED candidate only: historical numerical equivalence NOT verified.")
    print("Keep all exported matrices, IDs and scaler PRIVATE.")


if __name__ == "__main__":
    main()
