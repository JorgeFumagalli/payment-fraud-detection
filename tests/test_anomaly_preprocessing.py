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


def test_exact_window_boundaries_and_timestamp_ties():
    module = load_module()
    t0 = pd.Timestamp("2019-11-24 01:00:00")
    offsets = [-1440, -60, 0, 0, 30, 60]
    base = sample().iloc[:1].copy()
    rows = pd.concat([base] * len(offsets), ignore_index=True)
    rows["transaction_id"] = np.arange(1000, 1000 + len(offsets))
    rows["transaction_date"] = [
        t0 + pd.Timedelta(minutes=k) for k in offsets
    ]
    values = module.engineer_18(rows)
    at_zero = values.loc[values.transaction_date == t0]
    # Exactly 1h/24h old events are included; same-time rows excluded.
    np.testing.assert_allclose(at_zero["log_user_prior_count"], np.log1p([2, 2]))
    np.testing.assert_allclose(at_zero["log_user_prior_1h"], np.log1p([1, 1]))
    np.testing.assert_allclose(at_zero["log_user_prior_24h"], np.log1p([2, 2]))


def test_missing_entity_is_not_shared_and_invalid_data_fails():
    module = load_module()
    df = sample()
    df.loc[:2, "device_id"] = np.nan
    out = module.engineer_18(df)
    assert (out.loc[:2, "log_device_prior_count"] == 0).all()
    assert (out.loc[:2, "device_missing"] == 1).all()
    import pytest
    broken = sample()
    broken.loc[0, "transaction_amount"] = -1
    with pytest.raises(ValueError, match="negative"):
        module.engineer_18(broken)
    broken = sample()
    broken.loc[0, "transaction_id"] = broken.loc[1, "transaction_id"]
    with pytest.raises(ValueError, match="unique"):
        module.engineer_18(broken)


def test_18_candidate_matches_29_causal_shared_features_on_synthetic_input():
    # This establishes equivalence of shared predictors in synthetic cases
    # only. It does not certify agreement with historic Unsup03.py matrices.
    from collections import defaultdict, deque
    sup_file = ROOT / "experiments" / "supervised" / "02_feature_engineering.py"
    tree = ast.parse(sup_file.read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                and n.name == "build_causal_behavioral_features")
    unit = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
    env = {"pd": pd, "np": np, "defaultdict": defaultdict, "deque": deque}
    exec(compile(unit, str(sup_file), "exec"), env)
    df = sample()
    reference = env["build_causal_behavioral_features"](
        df.sort_values(["transaction_date", "transaction_id"]).reset_index(drop=True)
    )
    candidate = load_module().engineer_18(df)
    for ent in ("user", "card", "device", "merchant"):
        for suffix in ("count", "1h", "24h"):
            col = f"log_{ent}_prior_{suffix}"
            reference_col = f"{ent}_prior_{suffix}"
            np.testing.assert_allclose(
                candidate[col].to_numpy(),
                np.log1p(reference[reference_col].to_numpy()),
                rtol=0, atol=0,
            )


def test_18_candidate_exports_model_script_contract(tmp_path):
    import json
    module = load_module()
    parts, scaler = module.prepare(sample())
    out = tmp_path / "processed_data"
    summary = module.export(parts, scaler, out)
    assert summary.transactions.tolist() == [3, 1, 1]
    assert json.loads((out / "feature_columns.json").read_text()) == module.FEATURE_COLUMNS
    for partition, expected_size in (("train", 3), ("validation", 1), ("test", 1)):
        X = pd.read_csv(out / f"X_{partition}.csv")
        y = pd.read_csv(out / f"y_{partition}.csv")
        meta = pd.read_csv(out / f"meta_{partition}.csv")
        assert X.shape == (expected_size, 18)
        assert y.columns.tolist() == ["has_cbk"]
        assert {"transaction_id", "transaction_date"}.issubset(meta.columns)
        assert len(y) == len(meta) == expected_size
