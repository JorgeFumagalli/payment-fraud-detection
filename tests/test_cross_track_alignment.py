"""Entirely synthetic cross-track integrity checks; no transaction data included."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "experiments" / "anomaly" / "audit_cross_track_alignment.py"


def module():
    spec = importlib.util.spec_from_file_location("audit_cross_track_alignment", SCRIPT)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def create(folder, cols):
    folder.mkdir(parents=True, exist_ok=True)
    for part, n, off in (("train", 3, 0), ("validation", 2, 10), ("test", 2, 20)):
        pd.DataFrame(np.zeros((n, cols)), columns=[f"f{k}" for k in range(cols)]).to_csv(
            folder / f"X_{part}.csv", index=False
        )
        pd.DataFrame({"has_cbk": [0] * (n - 1) + [1]}).to_csv(
            folder / f"y_{part}.csv", index=False
        )
        pd.DataFrame({
            "transaction_id": [f"synthetic-{off+k}" for k in range(n)],
            "transaction_date": pd.date_range(
                "2019-11-20", periods=n, freq="h"
            ) + pd.Timedelta(days=off),
        }).to_csv(folder / f"meta_{part}.csv", index=False)


def test_cross_track_identity_and_counts(tmp_path):
    supervised, anomaly = tmp_path / "sup", tmp_path / "anomaly"
    create(supervised, 29)
    create(anomaly, 18)
    report = module().verify(supervised, anomaly, expected=(3, 2, 2))
    assert report.rows.tolist() == [3, 2, 2]
    assert report.chargebacks.tolist() == [1, 1, 1]


def test_cross_track_identifies_wrong_order_and_labels(tmp_path):
    supervised, anomaly = tmp_path / "sup", tmp_path / "anomaly"
    create(supervised, 29)
    create(anomaly, 18)
    path = anomaly / "meta_test.csv"
    meta = pd.read_csv(path)
    meta.iloc[[0, 1]] = meta.iloc[[1, 0]].to_numpy()
    meta.to_csv(path, index=False)
    with pytest.raises(AssertionError, match="IDs or order"):
        module().verify(supervised, anomaly, expected=(3, 2, 2))
    create(anomaly, 18)
    path = anomaly / "y_test.csv"
    labels = pd.read_csv(path)
    labels.iloc[0, 0] = 1
    labels.to_csv(path, index=False)
    with pytest.raises(AssertionError, match="Labels"):
        module().verify(supervised, anomaly, expected=(3, 2, 2))


def test_cross_track_rejects_mixed_entities_across_partitions(tmp_path):
    supervised, anomaly = tmp_path / "sup", tmp_path / "anomaly"
    create(supervised, 29)
    create(anomaly, 18)
    for directory in (supervised, anomaly):
        path = directory / "meta_validation.csv"
        meta = pd.read_csv(path)
        meta.loc[0, "transaction_id"] = "synthetic-0"
        meta.to_csv(path, index=False)
    with pytest.raises(AssertionError, match="overlap"):
        module().verify(supervised, anomaly, expected=(3, 2, 2))
