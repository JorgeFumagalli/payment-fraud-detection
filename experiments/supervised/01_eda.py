# -*- coding: utf-8 -*-
"""
====================================================================
PAYMENT FRAUD DETECTION — SCRIPT 01
Exploratory Data Analysis and Data Quality
====================================================================
Responsibility:
- Load the raw dataset;
- Audit structure and data quality;
- Explore target, amount, time, missingness and entity recurrence;
- Export EDA tables and figures.

No model features, splits, scaling or model training are created here.
====================================================================
"""

#%% 1. Imports and general settings

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

DATA_PATH = Path("df1.csv")
OUT_DIR = Path("outputs") / "eda"
TABLE_DIR = OUT_DIR / "tables"
FIGURE_DIR = OUT_DIR / "figures"

TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 140)
pd.set_option("display.float_format", lambda x: f"{x:,.4f}")


#%% 2. Data loading and schema validation

df = pd.read_csv(
    DATA_PATH,
    sep=";",
    parse_dates=["transaction_date"],
    dtype={"card_number": "string"}
)

REQUIRED_COLUMNS = [
    "transaction_id",
    "merchant_id",
    "user_id",
    "card_number",
    "transaction_date",
    "transaction_amount",
    "device_id",
    "has_cbk",
]

missing_columns = [
    column for column in REQUIRED_COLUMNS
    if column not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing required columns: {missing_columns}")

if df.empty:
    raise ValueError("The dataset is empty.")

df["has_cbk"] = df["has_cbk"].astype(int)

print("Dataset loaded successfully.")
print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
print(f"Period: {df['transaction_date'].min()} -> {df['transaction_date'].max()}")

#%% 3. Data quality audit

quality_summary = pd.DataFrame({
    "dtype": df.dtypes.astype(str),
    "missing_count": df.isna().sum(),
    "missing_pct": df.isna().mean() * 100,
    "unique_values": df.nunique(dropna=False),
    "unique_pct": df.nunique(dropna=False) / len(df) * 100,
})

print("\nDATA QUALITY SUMMARY")
print(quality_summary)

print("\nConsistency checks")
print(f"Complete duplicated rows: {df.duplicated().sum():,}")
print(f"Duplicated transaction_id: {df['transaction_id'].duplicated().sum():,}")
print(f"Missing target values: {df['has_cbk'].isna().sum():,}")
print(f"Missing dates: {df['transaction_date'].isna().sum():,}")
print(f"Transactions with amount <= 0: {(df['transaction_amount'] <= 0).sum():,}")

quality_summary.to_csv(
    TABLE_DIR / "data_quality_summary.csv",
    index=True
)


#%% 4. Target distribution

target_summary = (
    df["has_cbk"]
    .value_counts()
    .sort_index()
    .rename_axis("has_cbk")
    .reset_index(name="transactions")
)

target_summary["percentage"] = (
    target_summary["transactions"] / len(df) * 100
)

print("\nTARGET DISTRIBUTION")
print(target_summary)

target_summary.to_csv(
    TABLE_DIR / "target_distribution.csv",
    index=False
)

plt.figure(figsize=(7, 5))
plt.bar(
    target_summary["has_cbk"].astype(str),
    target_summary["transactions"]
)
plt.title("Chargeback Distribution")
plt.xlabel("has_cbk")
plt.ylabel("Transactions")
plt.tight_layout()
plt.savefig(
    FIGURE_DIR / "target_distribution.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()


#%% 5. Transaction amount analysis

amount_summary = df["transaction_amount"].describe(
    percentiles=[0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99]
)

amount_by_target = (
    df.groupby("has_cbk")["transaction_amount"]
    .agg(
        count="count",
        mean="mean",
        median="median",
        std="std",
        minimum="min",
        maximum="max"
    )
)

print("\nTRANSACTION AMOUNT SUMMARY")
print(amount_summary)

print("\nTRANSACTION AMOUNT BY TARGET")
print(amount_by_target)

amount_summary.to_csv(
    TABLE_DIR / "transaction_amount_summary.csv",
    header=["transaction_amount"]
)

amount_by_target.to_csv(
    TABLE_DIR / "transaction_amount_by_target.csv"
)

plt.figure(figsize=(9, 5))
plt.hist(df["transaction_amount"], bins=50)
plt.title("Transaction Amount Distribution")
plt.xlabel("Transaction Amount")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(
    FIGURE_DIR / "transaction_amount_distribution.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

plt.figure(figsize=(9, 5))
plt.hist(np.log1p(df["transaction_amount"]), bins=50)
plt.title("Log Transaction Amount Distribution")
plt.xlabel("log(1 + transaction_amount)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(
    FIGURE_DIR / "log_transaction_amount_distribution.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

normal_amount = df.loc[df["has_cbk"] == 0, "transaction_amount"]
chargeback_amount = df.loc[df["has_cbk"] == 1, "transaction_amount"]

plt.figure(figsize=(8, 5))
plt.boxplot(
    [normal_amount, chargeback_amount],
    tick_labels=["No chargeback", "Chargeback"],
    showfliers=False
)
plt.title("Transaction Amount by Chargeback Class")
plt.ylabel("Transaction Amount")
plt.tight_layout()
plt.savefig(
    FIGURE_DIR / "transaction_amount_by_target.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()


#%% 6. Daily transaction volume and chargeback rate

daily_summary = (
    df.set_index("transaction_date")
    .resample("D")
    .agg(
        transactions=("transaction_id", "count"),
        chargebacks=("has_cbk", "sum"),
        chargeback_rate=("has_cbk", "mean")
    )
)

daily_summary["chargeback_rate"] *= 100

daily_summary.to_csv(
    TABLE_DIR / "daily_summary.csv"
)

plt.figure(figsize=(11, 5))
plt.plot(
    daily_summary.index,
    daily_summary["transactions"],
    marker="o"
)
plt.title("Daily Transaction Volume")
plt.xlabel("Date")
plt.ylabel("Transactions")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(
    FIGURE_DIR / "daily_transaction_volume.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

plt.figure(figsize=(11, 5))
plt.plot(
    daily_summary.index,
    daily_summary["chargeback_rate"],
    marker="o"
)
plt.title("Daily Chargeback Rate")
plt.xlabel("Date")
plt.ylabel("Chargeback Rate (%)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(
    FIGURE_DIR / "daily_chargeback_rate.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()


#%% 7. Hour-of-day analysis

eda_df = df[["transaction_date", "has_cbk"]].copy()
eda_df["hour"] = eda_df["transaction_date"].dt.hour

hourly_summary = (
    eda_df.groupby("hour")
    .agg(
        transactions=("has_cbk", "size"),
        chargebacks=("has_cbk", "sum"),
        chargeback_rate=("has_cbk", "mean")
    )
    .reindex(range(24), fill_value=0)
)

hourly_summary["chargeback_rate"] *= 100

hourly_summary.to_csv(
    TABLE_DIR / "hourly_summary.csv"
)

plt.figure(figsize=(9, 5))
plt.bar(
    hourly_summary.index,
    hourly_summary["transactions"]
)
plt.title("Transaction Volume by Hour")
plt.xlabel("Hour")
plt.ylabel("Transactions")
plt.xticks(range(24))
plt.tight_layout()
plt.savefig(
    FIGURE_DIR / "transactions_by_hour.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

plt.figure(figsize=(9, 5))
plt.plot(
    hourly_summary.index,
    hourly_summary["chargeback_rate"],
    marker="o"
)
plt.title("Chargeback Rate by Hour")
plt.xlabel("Hour")
plt.ylabel("Chargeback Rate (%)")
plt.xticks(range(24))
plt.tight_layout()
plt.savefig(
    FIGURE_DIR / "chargeback_rate_by_hour.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()


#%% 8. Day-of-week analysis

weekday_names = {
    0: "Monday",
    1: "Tuesday",
    2: "Wednesday",
    3: "Thursday",
    4: "Friday",
    5: "Saturday",
    6: "Sunday",
}

eda_df["weekday"] = eda_df["transaction_date"].dt.dayofweek

weekday_summary = (
    eda_df.groupby("weekday")
    .agg(
        transactions=("has_cbk", "size"),
        chargebacks=("has_cbk", "sum"),
        chargeback_rate=("has_cbk", "mean")
    )
    .reindex(range(7), fill_value=0)
)

weekday_summary["weekday_name"] = weekday_summary.index.map(weekday_names)
weekday_summary["chargeback_rate"] *= 100

weekday_summary.to_csv(
    TABLE_DIR / "weekday_summary.csv",
    index=True
)

plt.figure(figsize=(9, 5))
plt.bar(
    weekday_summary["weekday_name"],
    weekday_summary["transactions"]
)
plt.title("Transaction Volume by Day of Week")
plt.xlabel("Day of Week")
plt.ylabel("Transactions")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(
    FIGURE_DIR / "transactions_by_weekday.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

plt.figure(figsize=(9, 5))
plt.bar(
    weekday_summary["weekday_name"],
    weekday_summary["chargeback_rate"]
)
plt.title("Chargeback Rate by Day of Week")
plt.xlabel("Day of Week")
plt.ylabel("Chargeback Rate (%)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(
    FIGURE_DIR / "chargeback_rate_by_weekday.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()


#%% 9. Device missingness analysis

device_missing_summary = (
    df.assign(device_missing=df["device_id"].isna())
    .groupby("device_missing")["has_cbk"]
    .agg(
        transactions="count",
        chargebacks="sum",
        chargeback_rate="mean"
    )
)

device_missing_summary["chargeback_rate"] *= 100

print("\nDEVICE MISSINGNESS")
print(device_missing_summary)

device_missing_summary.to_csv(
    TABLE_DIR / "device_missing_summary.csv"
)


#%% 10. Entity cardinality and recurrence

ENTITY_COLUMNS = [
    "merchant_id",
    "user_id",
    "card_number",
    "device_id",
]

entity_summary_rows = []

for column in ENTITY_COLUMNS:
    counts = df[column].value_counts(dropna=True)

    entity_summary_rows.append({
        "entity": column,
        "unique_entities": counts.size,
        "single_occurrence": int((counts == 1).sum()),
        "multiple_occurrences": int((counts > 1).sum()),
        "mean_transactions": counts.mean(),
        "median_transactions": counts.median(),
        "maximum_transactions": counts.max(),
        "missing_values": int(df[column].isna().sum()),
    })

entity_summary = pd.DataFrame(entity_summary_rows)

print("\nENTITY RECURRENCE SUMMARY")
print(entity_summary)

entity_summary.to_csv(
    TABLE_DIR / "entity_recurrence_summary.csv",
    index=False
)


#%% 11. User recurrence distribution

user_frequency = df["user_id"].value_counts(dropna=True)

plt.figure(figsize=(9, 5))
plt.hist(user_frequency, bins=30)
plt.title("Transactions per User")
plt.xlabel("Transactions per User")
plt.ylabel("Users")
plt.tight_layout()
plt.savefig(
    FIGURE_DIR / "transactions_per_user.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()


#%% 12. Final EDA summary

print("\n" + "=" * 70)
print("EDA COMPLETE")
print("=" * 70)
print(f"Transactions:          {len(df):,}")
print(f"Chargebacks:           {df['has_cbk'].sum():,}")
print(f"Chargeback rate:       {df['has_cbk'].mean() * 100:.2f}%")
print(f"Missing device_id:     {df['device_id'].isna().mean() * 100:.2f}%")
print(f"Complete duplicates:   {df.duplicated().sum():,}")
print(f"First transaction:     {df['transaction_date'].min()}")
print(f"Last transaction:      {df['transaction_date'].max()}")
print(f"Tables exported to:    {TABLE_DIR.resolve()}")
print(f"Figures exported to:   {FIGURE_DIR.resolve()}")
print("=" * 70)