# -*- coding: utf-8 -*-
"""
====================================================================
PAYMENT FRAUD DETECTION — SCRIPT 02
Causal Feature Engineering and Temporal Preprocessing
====================================================================
Responsibility:
- Sort transactions chronologically;
- Build strictly causal behavioral features;
- Create temporal train/validation/test splits;
- Fit preprocessing on train only;
- Export model-ready datasets and preprocessing artifacts.

No EDA, model fitting or model evaluation is performed here.
====================================================================
"""

#%% 1. Imports and paths

from collections import defaultdict, deque
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path("df1.csv")
PROCESSED_DIR = Path("artifacts") / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


#%% 2. Data loading and chronological ordering

df = pd.read_csv(
    DATA_PATH,
    sep=";",
    parse_dates=["transaction_date"],
    dtype={"card_number": "string"}
)

df["has_cbk"] = df["has_cbk"].astype(int)

if df["transaction_date"].isna().any():
    raise ValueError("transaction_date contains missing values.")

if df["transaction_amount"].isna().any():
    raise ValueError("transaction_amount contains missing values.")

if (df["transaction_amount"] < 0).any():
    raise ValueError("transaction_amount contains negative values.")

if df["has_cbk"].isna().any():
    raise ValueError("has_cbk contains missing values.")

df = (
    df.sort_values(
        ["transaction_date", "transaction_id"],
        ascending=True
    )
    .reset_index(drop=True)
)

assert df["transaction_date"].is_monotonic_increasing

print("Dataset ordered chronologically.")
print(f"Shape: {df.shape}")
print(f"Period: {df['transaction_date'].min()} -> {df['transaction_date'].max()}")


#%% 3. Causal feature engineering function

def build_causal_behavioral_features(data):
    """
    Build transaction-level features using only information available
    strictly before the current transaction timestamp.

    Transactions sharing the exact same timestamp do not see one another.
    This prevents same-timestamp leakage and preserves t_history < t_current.
    """

    result = data.copy()

    entity_columns = {
        "user": "user_id",
        "card": "card_number",
        "device": "device_id",
        "merchant": "merchant_id",
    }

    states = {}

    for entity_name in entity_columns:
        states[entity_name] = {
            "count": defaultdict(int),
            "sum_amount": defaultdict(float),
            "last_time": {},
            "times_1h": defaultdict(deque),
            "times_24h": defaultdict(deque),
        }

    user_devices = defaultdict(set)
    user_merchants = defaultdict(set)

    generated = {}

    for entity_name in entity_columns:
        generated[f"{entity_name}_prior_count"] = np.zeros(len(result), dtype=np.int32)
        generated[f"{entity_name}_prior_1h"] = np.zeros(len(result), dtype=np.int32)
        generated[f"{entity_name}_prior_24h"] = np.zeros(len(result), dtype=np.int32)
        generated[f"{entity_name}_prior_avg_amount"] = np.zeros(len(result), dtype=np.float64)

    for entity_name in ["user", "card", "device"]:
        generated[f"{entity_name}_time_since_last_tx_hours"] = np.zeros(
            len(result), dtype=np.float64
        )

    generated["user_prior_unique_devices"] = np.zeros(len(result), dtype=np.int32)
    generated["user_prior_unique_merchants"] = np.zeros(len(result), dtype=np.int32)
    generated["user_log_amount_ratio"] = np.zeros(len(result), dtype=np.float64)
    generated["card_log_amount_ratio"] = np.zeros(len(result), dtype=np.float64)

    grouped_indices = result.groupby("transaction_date", sort=True).groups

    for timestamp, indices in grouped_indices.items():
        timestamp = pd.Timestamp(timestamp)
        current_indices = list(indices)

        cutoff_1h = timestamp - pd.Timedelta(hours=1)
        cutoff_24h = timestamp - pd.Timedelta(hours=24)

        # ------------------------------------------------------------
        # Phase A: calculate features from history only.
        # ------------------------------------------------------------
        for idx in current_indices:
            row = result.loc[idx]
            amount = float(row["transaction_amount"])

            prior_averages = {}

            for entity_name, column in entity_columns.items():
                key = row[column]

                if pd.isna(key):
                    continue

                state = states[entity_name]

                queue_1h = state["times_1h"][key]
                queue_24h = state["times_24h"][key]

                while queue_1h and queue_1h[0] < cutoff_1h:
                    queue_1h.popleft()

                while queue_24h and queue_24h[0] < cutoff_24h:
                    queue_24h.popleft()

                prior_count = state["count"][key]

                generated[f"{entity_name}_prior_count"][idx] = prior_count
                generated[f"{entity_name}_prior_1h"][idx] = len(queue_1h)
                generated[f"{entity_name}_prior_24h"][idx] = len(queue_24h)

                prior_avg = (
                    state["sum_amount"][key] / prior_count
                    if prior_count > 0
                    else 0.0
                )

                generated[f"{entity_name}_prior_avg_amount"][idx] = prior_avg
                prior_averages[entity_name] = prior_avg

                if (
                    entity_name in {"user", "card", "device"}
                    and key in state["last_time"]
                ):
                    recency_hours = (
                        timestamp - state["last_time"][key]
                    ).total_seconds() / 3600.0

                    generated[
                        f"{entity_name}_time_since_last_tx_hours"
                    ][idx] = recency_hours

            user_key = row["user_id"]

            if not pd.isna(user_key):
                generated["user_prior_unique_devices"][idx] = len(
                    user_devices[user_key]
                )
                generated["user_prior_unique_merchants"][idx] = len(
                    user_merchants[user_key]
                )

            user_count = generated["user_prior_count"][idx]
            card_count = generated["card_prior_count"][idx]

            if user_count > 0:
                user_avg = prior_averages.get("user", 0.0)
                generated["user_log_amount_ratio"][idx] = np.log(
                    (amount + 1.0) / (user_avg + 1.0)
                )

            if card_count > 0:
                card_avg = prior_averages.get("card", 0.0)
                generated["card_log_amount_ratio"][idx] = np.log(
                    (amount + 1.0) / (card_avg + 1.0)
                )

        # ------------------------------------------------------------
        # Phase B: update history after every row at this timestamp
        # has already received its features.
        # ------------------------------------------------------------
        for idx in current_indices:
            row = result.loc[idx]
            amount = float(row["transaction_amount"])

            for entity_name, column in entity_columns.items():
                key = row[column]

                if pd.isna(key):
                    continue

                state = states[entity_name]

                state["count"][key] += 1
                state["sum_amount"][key] += amount
                state["last_time"][key] = timestamp
                state["times_1h"][key].append(timestamp)
                state["times_24h"][key].append(timestamp)

            user_key = row["user_id"]

            if not pd.isna(user_key):
                device_key = row["device_id"]
                merchant_key = row["merchant_id"]

                if not pd.isna(device_key):
                    user_devices[user_key].add(device_key)

                if not pd.isna(merchant_key):
                    user_merchants[user_key].add(merchant_key)

    for column, values in generated.items():
        result[column] = values

    return result


#%% 4. Build causal behavioral history

feature_df = build_causal_behavioral_features(df)

print("Causal behavioral features created successfully.")


#%% 5. Transaction and cyclical time features

feature_df["log_transaction_amount"] = np.log1p(
    feature_df["transaction_amount"]
)

hour_decimal = (
    feature_df["transaction_date"].dt.hour
    + feature_df["transaction_date"].dt.minute / 60.0
    + feature_df["transaction_date"].dt.second / 3600.0
)

feature_df["hour_sin"] = np.sin(2 * np.pi * hour_decimal / 24.0)
feature_df["hour_cos"] = np.cos(2 * np.pi * hour_decimal / 24.0)

weekday = feature_df["transaction_date"].dt.dayofweek

feature_df["weekday_sin"] = np.sin(2 * np.pi * weekday / 7.0)
feature_df["weekday_cos"] = np.cos(2 * np.pi * weekday / 7.0)

feature_df["device_missing"] = (
    feature_df["device_id"].isna().astype(np.int8)
)

print("Transaction-level and cyclical time features created.")


#%% 6. Transform skewed behavioral features

COUNT_COLUMNS = [
    "user_prior_count",
    "user_prior_1h",
    "user_prior_24h",
    "card_prior_count",
    "card_prior_1h",
    "card_prior_24h",
    "device_prior_count",
    "device_prior_1h",
    "device_prior_24h",
    "merchant_prior_count",
    "merchant_prior_1h",
    "merchant_prior_24h",
    "user_prior_unique_devices",
    "user_prior_unique_merchants",
]

RECENCY_COLUMNS = [
    "user_time_since_last_tx_hours",
    "card_time_since_last_tx_hours",
    "device_time_since_last_tx_hours",
]

PRIOR_AMOUNT_COLUMNS = [
    "user_prior_avg_amount",
    "card_prior_avg_amount",
    "device_prior_avg_amount",
    "merchant_prior_avg_amount",
]

for column in COUNT_COLUMNS:
    feature_df[f"log_{column}"] = np.log1p(feature_df[column])

for column in RECENCY_COLUMNS:
    feature_df[f"log_{column}"] = np.log1p(feature_df[column])

for column in PRIOR_AMOUNT_COLUMNS:
    feature_df[f"log_{column}"] = np.log1p(feature_df[column])

print("Log transformations completed.")


#%% 7. Define the final leakage-free feature set

FEATURE_COLUMNS = [
    # Transaction
    "log_transaction_amount",
    "device_missing",

    # Cyclical time
    "hour_sin",
    "hour_cos",
    "weekday_sin",
    "weekday_cos",

    # Velocity — user
    "log_user_prior_count",
    "log_user_prior_1h",
    "log_user_prior_24h",

    # Velocity — card
    "log_card_prior_count",
    "log_card_prior_1h",
    "log_card_prior_24h",

    # Velocity — device
    "log_device_prior_count",
    "log_device_prior_1h",
    "log_device_prior_24h",

    # Velocity — merchant
    "log_merchant_prior_count",
    "log_merchant_prior_1h",
    "log_merchant_prior_24h",

    # Recency
    "log_user_time_since_last_tx_hours",
    "log_card_time_since_last_tx_hours",
    "log_device_time_since_last_tx_hours",

    # User diversity
    "log_user_prior_unique_devices",
    "log_user_prior_unique_merchants",

    # Historical amount behavior
    "log_user_prior_avg_amount",
    "log_card_prior_avg_amount",
    "log_device_prior_avg_amount",
    "log_merchant_prior_avg_amount",
    "user_log_amount_ratio",
    "card_log_amount_ratio",
]

TARGET = "has_cbk"

FORBIDDEN_FEATURES = {
    "has_cbk",
    "transaction_id",
    "merchant_id",
    "user_id",
    "card_number",
    "device_id",
}

assert not FORBIDDEN_FEATURES.intersection(FEATURE_COLUMNS)
assert len(FEATURE_COLUMNS) == 29

print(f"Final feature set: {len(FEATURE_COLUMNS)} features")

for number, feature in enumerate(FEATURE_COLUMNS, start=1):
    print(f"{number:02d}. {feature}")


#%% 8. Validate engineered feature matrix

X_all = feature_df[FEATURE_COLUMNS].copy()

missing_values = int(X_all.isna().sum().sum())
infinite_values = int(np.isinf(X_all.to_numpy(dtype=float)).sum())

if missing_values > 0:
    raise ValueError(f"Engineered features contain {missing_values} missing values.")

if infinite_values > 0:
    raise ValueError(f"Engineered features contain {infinite_values} infinite values.")

print("Engineered feature matrix validated successfully.")


#%% 9. Temporal train / validation / test split

TRAIN_END = pd.Timestamp("2019-11-25")
VALIDATION_END = pd.Timestamp("2019-11-29")

train_mask = feature_df["transaction_date"] < TRAIN_END
validation_mask = (
    (feature_df["transaction_date"] >= TRAIN_END)
    & (feature_df["transaction_date"] < VALIDATION_END)
)
test_mask = feature_df["transaction_date"] >= VALIDATION_END

X_train = feature_df.loc[train_mask, FEATURE_COLUMNS].copy()
X_validation = feature_df.loc[validation_mask, FEATURE_COLUMNS].copy()
X_test = feature_df.loc[test_mask, FEATURE_COLUMNS].copy()

y_train = feature_df.loc[train_mask, TARGET].astype(int).copy()
y_validation = feature_df.loc[validation_mask, TARGET].astype(int).copy()
y_test = feature_df.loc[test_mask, TARGET].astype(int).copy()

METADATA_COLUMNS = [
    "transaction_id",
    "transaction_date",
]

meta_train = feature_df.loc[train_mask, METADATA_COLUMNS].copy()
meta_validation = feature_df.loc[validation_mask, METADATA_COLUMNS].copy()
meta_test = feature_df.loc[test_mask, METADATA_COLUMNS].copy()

assert len(X_train) + len(X_validation) + len(X_test) == len(feature_df)
assert feature_df.loc[train_mask, "transaction_date"].max() < feature_df.loc[validation_mask, "transaction_date"].min()
assert feature_df.loc[validation_mask, "transaction_date"].max() < feature_df.loc[test_mask, "transaction_date"].min()

split_summary = pd.DataFrame({
    "split": ["train", "validation", "test"],
    "transactions": [len(y_train), len(y_validation), len(y_test)],
    "chargebacks": [int(y_train.sum()), int(y_validation.sum()), int(y_test.sum())],
})

split_summary["chargeback_rate"] = (
    split_summary["chargebacks"]
    / split_summary["transactions"]
    * 100
)

print("\nTEMPORAL SPLIT")
print(split_summary.to_string(index=False))


#%% 10. Standardization fitted on train only

scaler = StandardScaler()

X_train_scaled = pd.DataFrame(
    scaler.fit_transform(X_train),
    columns=FEATURE_COLUMNS,
    index=X_train.index
)

X_validation_scaled = pd.DataFrame(
    scaler.transform(X_validation),
    columns=FEATURE_COLUMNS,
    index=X_validation.index
)

X_test_scaled = pd.DataFrame(
    scaler.transform(X_test),
    columns=FEATURE_COLUMNS,
    index=X_test.index
)

print("StandardScaler fitted on train only.")


#%% 11. Reset aligned indices

objects_to_reset = [
    X_train,
    X_validation,
    X_test,
    X_train_scaled,
    X_validation_scaled,
    X_test_scaled,
    y_train,
    y_validation,
    y_test,
    meta_train,
    meta_validation,
    meta_test,
]

(
    X_train,
    X_validation,
    X_test,
    X_train_scaled,
    X_validation_scaled,
    X_test_scaled,
    y_train,
    y_validation,
    y_test,
    meta_train,
    meta_validation,
    meta_test,
) = [obj.reset_index(drop=True) for obj in objects_to_reset]

assert len(X_train) == len(X_train_scaled) == len(y_train) == len(meta_train)
assert len(X_validation) == len(X_validation_scaled) == len(y_validation) == len(meta_validation)
assert len(X_test) == len(X_test_scaled) == len(y_test) == len(meta_test)

print("Indices aligned successfully.")


#%% 12. Export model-ready artifacts

# Raw engineered matrices for tree-based models.
X_train.to_csv(PROCESSED_DIR / "X_train.csv", index=False)
X_validation.to_csv(PROCESSED_DIR / "X_validation.csv", index=False)
X_test.to_csv(PROCESSED_DIR / "X_test.csv", index=False)

# Standardized matrices for linear and neural models.
X_train_scaled.to_csv(PROCESSED_DIR / "X_train_scaled.csv", index=False)
X_validation_scaled.to_csv(PROCESSED_DIR / "X_validation_scaled.csv", index=False)
X_test_scaled.to_csv(PROCESSED_DIR / "X_test_scaled.csv", index=False)

# Labels.
y_train.rename(TARGET).to_csv(PROCESSED_DIR / "y_train.csv", index=False)
y_validation.rename(TARGET).to_csv(PROCESSED_DIR / "y_validation.csv", index=False)
y_test.rename(TARGET).to_csv(PROCESSED_DIR / "y_test.csv", index=False)

# Metadata.
meta_train.to_csv(PROCESSED_DIR / "meta_train.csv", index=False)
meta_validation.to_csv(PROCESSED_DIR / "meta_validation.csv", index=False)
meta_test.to_csv(PROCESSED_DIR / "meta_test.csv", index=False)

# Reusable preprocessing artifacts.
joblib.dump(scaler, PROCESSED_DIR / "standard_scaler.joblib")

with open(
    PROCESSED_DIR / "feature_columns.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(
        FEATURE_COLUMNS,
        file,
        indent=4,
        ensure_ascii=False
    )

split_summary.to_csv(
    PROCESSED_DIR / "split_summary.csv",
    index=False
)

print(f"Artifacts exported to: {PROCESSED_DIR.resolve()}")


#%% 13. Final preprocessing summary

print("\n" + "=" * 72)
print("FEATURE ENGINEERING COMPLETE")
print("=" * 72)
print(f"Final features:         {len(FEATURE_COLUMNS)}")
print(f"Train observations:     {len(X_train):,}")
print(f"Validation observations:{len(X_validation):,}")
print(f"Test observations:      {len(X_test):,}")
print(f"Train CBK rate:         {y_train.mean() * 100:.2f}%")
print(f"Validation CBK rate:    {y_validation.mean() * 100:.2f}%")
print(f"Test CBK rate:          {y_test.mean() * 100:.2f}%")
print("Target-derived features:0")
print("Scaler fitted on:       Train only")
print("=" * 72)