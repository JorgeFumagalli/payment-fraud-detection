"""Synthetic integrity tests for the RECONSTRUCTED 18-feature candidate; no private data."""
import ast
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "experiments" / "anomaly" / "03_feature_engineering.py"


def load_module():
    spec = importlib.util.spec_from_file_location("anomaly_fe_candidate", PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sample():
    t = pd.Timestamp("2019-11-24 00:00:00")
    times = [t, t + pd.Timedelta(minutes=30), t + pd.Timedelta(minutes=30),
             pd.Timestamp("2019-11-26"), pd.Timestamp("2019-11-30")]
    return pd.DataFrame({
        "transaction_id": [1, 2, 3, 4, 5],
        "transaction_date": times,
        "transaction_amount": [10.0, 20.0, 30.0, 40.0, 50.0],
        "merchant_id": [7] * 5,
        "user_id": [8] * 5,
        "card_number": ["synthetic"] * 5,
        "device_id": [9] * 5,
        "has_cbk": [0, 1, 0, 0, 1],
    })


def test_18_feature_schema_is_explicit():
    module = load_module()
    assert len(module.FEATURE_COLUMNS) == len(set(module.FEATURE_COLUMNS)) == 18
    assert "has_cbk" not in module.FEATURE_COLUMNS
    assert not {"transaction_id", "card_number", "user_id"}.intersection(module.FEATURE_COLUMNS)


def test_18_candidate_is_causal_under_same_timestamp_and_future_append():
    module = load_module()
    full = module.engineer_18(sample())
    assert full.loc[:3, "log_user_prior_count"].tolist() == list(np.log1p([0, 1, 1, 3]))
    before = module.engineer_18(sample().iloc[:4].copy())
    np.testing.assert_allclose(
        before[module.FEATURE_COLUMNS].to_numpy(dtype=float),
        full.iloc[:4][module.FEATURE_COLUMNS].to_numpy(dtype=float), rtol=0, atol=0,
    )


def test_anomaly_candidate_label_invariance_and_train_only_scaler():
    module = load_module()
    original = sample()
    flipped = original.copy()
    flipped["has_cbk"] = 1 - flipped["has_cbk"]
    a = module.engineer_18(original)
    b = module.engineer_18(flipped)
    pd.testing.assert_frame_equal(a[module.FEATURE_COLUMNS], b[module.FEATURE_COLUMNS])
    parts, scaler = module.prepare(original)
    assert [len(parts[k]["X"]) for k in ("train", "validation", "test")] == [3, 1, 1]
    np.testing.assert_allclose(
        scaler.mean_, parts["train"]["X"].mean(axis=0).to_numpy(), atol=1e-12
    )
    assert np.isfinite(parts["test"]["X_scaled"].to_numpy()).all()


def test_anomaly_legacy_preprocessing_not_misrepresented():
    text = PATH.read_text(encoding="utf-8").lower()
    assert "reconstructed" in text
    assert "unverified" in text
    ast.parse(text)
