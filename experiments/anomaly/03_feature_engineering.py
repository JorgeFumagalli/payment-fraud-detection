# -*- coding: utf-8 -*-
"""Independent RECONSTRUCTED 18-feature anomaly preprocessing.

Not the historical Unsup03.py; historical feature-matrix and model-score
equivalence is UNVERIFIED. The method follows the previously audited schema:
12 strictly prior entity-velocity counts (total, 1h and 24h); log amount;
4 cyclic time encodings; missing-device indicator.

This self-contained implementation does not import or execute the supervised
preprocessor. Do not upload raw or derived transaction-level files to GitHub.

From repository root:
    python experiments/anomaly/03_feature_engineering.py --input /secure/df1.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
TRAIN_END = pd.Timestamp("2019-11-25")
VALIDATION_END = pd.Timestamp("2019-11-29")

FEATURE_COLUMNS = [
    "log_transaction_amount", "device_missing",
    "hour_sin", "hour_cos", "weekday_sin", "weekday_cos",
    "log_user_prior_count", "log_user_prior_1h", "log_user_prior_24h",
    "log_card_prior_count", "log_card_prior_1h", "log_card_prior_24h",
    "log_device_prior_count", "log_device_prior_1h", "log_device_prior_24h",
    "log_merchant_prior_count", "log_merchant_prior_1h", "log_merchant_prior_24h",
]
ENTITIES = {"user": "user_id", "card": "card_number",
            "device": "device_id", "merchant": "merchant_id"}
FORBIDDEN = {"has_cbk", "transaction_id", "user_id", "card_number",
             "device_id", "merchant_id"}
assert len(set(FEATURE_COLUMNS)) == len(FEATURE_COLUMNS) == 18
assert not FORBIDDEN.intersection(FEATURE_COLUMNS)


def engineer_18(data: pd.DataFrame) -> pd.DataFrame:
    """Use only events with timestamp strictly earlier than the current row.

    Each entity is processed independently. With sorted timestamps t, the
    interval is [t - window, t) for both 1h and 24h. Equal timestamps never
    contribute to one another, even if transaction IDs sort differently.
    """
    required = {
        "transaction_id", "transaction_date", "transaction_amount",
        "user_id", "card_number", "device_id", "merchant_id", "has_cbk",
    }
    missing = required.difference(data.columns)
    if missing:
        raise ValueError("Missing input columns: " + ", ".join(sorted(missing)))
    df = data.copy()
    if df.transaction_id.isna().any() or df.transaction_id.duplicated().any():
        raise ValueError("transaction_id must be unique and not missing")
    df["transaction_date"] = pd.to_datetime(df.transaction_date, errors="raise")
    df["transaction_amount"] = pd.to_numeric(df.transaction_amount, errors="raise")
    df["has_cbk"] = pd.to_numeric(df.has_cbk, errors="raise")
    if df.transaction_date.isna().any():
        raise ValueError("transaction_date contains missing values")
    if df.transaction_amount.isna().any() or not np.isfinite(df.transaction_amount).all():
        raise ValueError("transaction_amount must be finite and nonmissing")
    if (df.transaction_amount < 0).any():
        raise ValueError("transaction_amount cannot be negative")
    if df.has_cbk.isna().any() or (~df.has_cbk.isin([0, 1])).any():
        raise ValueError("has_cbk must contain only binary nonmissing labels")
    if df.empty:
        raise ValueError("Empty input dataset")

    df = df.sort_values(["transaction_date", "transaction_id"]).reset_index(drop=True)
    n = len(df)

    for prefix, column in ENTITIES.items():
        counts = np.zeros(n, dtype=np.int64)
        last_1h = np.zeros(n, dtype=np.int64)
        last_24h = np.zeros(n, dtype=np.int64)
        # pandas groupby excludes missing entity identifiers by default. Missing
        # identifiers have no trackable history and receive zero counts.
        for _, group in df.groupby(column, sort=False, dropna=True):
            idx = group.index.to_numpy(dtype=np.int64)
            timestamps = group.transaction_date.to_numpy(dtype="datetime64[ns]")
            previous = np.searchsorted(timestamps, timestamps, side="left")
            start_1h = np.searchsorted(
                timestamps, timestamps - np.timedelta64(1, "h"), side="left"
            )
            start_24h = np.searchsorted(
                timestamps, timestamps - np.timedelta64(24, "h"), side="left"
            )
            counts[idx] = previous
            last_1h[idx] = previous - start_1h
            last_24h[idx] = previous - start_24h

        for suffix, values in (("count", counts), ("1h", last_1h),
                               ("24h", last_24h)):
            df[f"log_{prefix}_prior_{suffix}"] = np.log1p(values)

    df["log_transaction_amount"] = np.log1p(df.transaction_amount)
    df["device_missing"] = df.device_id.isna().astype(np.int8)
    hour = (
        df.transaction_date.dt.hour
        + df.transaction_date.dt.minute / 60
        + df.transaction_date.dt.second / 3600
    )
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    weekday = df.transaction_date.dt.dayofweek
    df["weekday_sin"] = np.sin(2 * np.pi * weekday / 7)
    df["weekday_cos"] = np.cos(2 * np.pi * weekday / 7)

    if not np.isfinite(df[FEATURE_COLUMNS].to_numpy(dtype=float)).all():
        raise ValueError("18-feature matrix contains missing or infinite values")
    return df


def prepare(data: pd.DataFrame):
    """Fit all transformations requiring learned parameters on train only."""
    frame = engineer_18(data)
    masks = {
        "train": frame.transaction_date < TRAIN_END,
        "validation": (frame.transaction_date >= TRAIN_END)
                      & (frame.transaction_date < VALIDATION_END),
        "test": frame.transaction_date >= VALIDATION_END,
    }
    result = {}
    for name, mask in masks.items():
        part = frame.loc[mask].reset_index(drop=True)
        if part.empty:
            raise ValueError(f"Chronological split {name} is empty")
        result[name] = {
            "X": part[FEATURE_COLUMNS].copy(),
            "y": part[["has_cbk"]].astype(int).copy(),
            "meta": part[["transaction_id", "transaction_date"]].copy(),
        }

    scaler = StandardScaler()
    scaler.fit(result["train"]["X"])
    for name, part in result.items():
        part["X_scaled"] = pd.DataFrame(
            scaler.transform(part["X"]), columns=FEATURE_COLUMNS
        )
    return result, scaler


def export(result, scaler, destination: Path):
    """Write local private artifacts expected by the anomaly modeling script."""
    destination.mkdir(parents=True, exist_ok=True)
    for name, split in result.items():
        for key, filename in (
            ("X_scaled", f"X_{name}.csv"),
            ("y", f"y_{name}.csv"),
            ("meta", f"meta_{name}.csv"),
        ):
            split[key].to_csv(destination / filename, index=False)
    (destination / "feature_columns.json").write_text(
        json.dumps(FEATURE_COLUMNS, indent=2), encoding="utf-8"
    )
    joblib.dump(scaler, destination / "standard_scaler.joblib")
    summary = pd.DataFrame([
        {"split": name, "transactions": len(split["y"]),
         "chargebacks": int(split["y"]["has_cbk"].sum())}
        for name, split in result.items()
    ])
    summary.to_csv(destination / "split_summary.csv", index=False)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "df1.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "processed_data")
    args = parser.parse_args()
    raw = pd.read_csv(
        args.input, sep=";", dtype={"card_number": "string"},
        parse_dates=["transaction_date"]
    )
    result, scaler = prepare(raw)
    summary = export(result, scaler, args.output)
    print(summary.to_string(index=False))
    print("RECONSTRUCTED research candidate: historical equivalence UNVERIFIED.")
    print("All generated matrices and IDs must remain private.")


if __name__ == "__main__":
    main()
