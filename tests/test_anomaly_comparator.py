"""Data-free, controlled integration tests of the historical matrix comparator."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "experiments" / "anomaly" / "compare_preprocessing.py"


def load():
    spec = importlib.util.spec_from_file_location("compare_preprocessing", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stage(folder):
    folder.mkdir(parents=True)
    columns = [f"f{i:02d}" for i in range(18)]
    (folder / "feature_columns.json").write_text(json.dumps(columns), encoding="utf-8")
    for split, count in (("train", 3), ("validation", 2), ("test", 2)):
        X = pd.DataFrame(np.arange(count * 18, dtype=float).reshape(count, 18) / 7, columns=columns)
        X.to_csv(folder / f"X_{split}.csv", index=False)
        pd.DataFrame({"has_cbk": [0] * (count - 1) + [1]}).to_csv(folder / f"y_{split}.csv", index=False)
        pd.DataFrame({
            "transaction_id": list(range(100, 100 + count)),
            "transaction_date": pd.date_range("2019-11-24", periods=count, freq="h"),
        }).to_csv(folder / f"meta_{split}.csv", index=False)


def test_comparison_accepts_equal_independent_directories(tmp_path):
    original, candidate = tmp_path / "original", tmp_path / "candidate"
    stage(original)
    stage(candidate)
    assert load().run(original, candidate, 1e-6, 1e-6) == 0


def test_comparison_rejects_modified_feature_and_label(tmp_path):
    original, candidate = tmp_path / "original", tmp_path / "candidate"
    stage(original)
    stage(candidate)
    path = candidate / "X_test.csv"
    X = pd.read_csv(path)
    X.iloc[0, 0] += 0.25
    X.to_csv(path, index=False)
    assert load().run(original, candidate, 1e-6, 1e-6) == 1
    X.iloc[0, 0] -= 0.25
    X.to_csv(path, index=False)
    y_path = candidate / "y_validation.csv"
    y = pd.read_csv(y_path)
    y.iloc[0, 0] = 1
    y.to_csv(y_path, index=False)
    assert load().run(original, candidate, 1e-6, 1e-6) == 1


def test_comparison_rejects_missing_original_and_same_folder(tmp_path):
    original, candidate = tmp_path / "original", tmp_path / "candidate"
    stage(original)
    stage(candidate)
    (candidate / "meta_test.csv").unlink()
    assert load().run(original, candidate, 1e-6, 1e-6) == 1
    import pytest
    with pytest.raises(ValueError, match="MUST differ"):
        load().run(original, original, 1e-6, 1e-6)


def test_comparison_rejects_identifier_leading_zero_mismatch(tmp_path):
    original, candidate = tmp_path / "original", tmp_path / "candidate"
    stage(original)
    stage(candidate)
    orig = original / "meta_test.csv"
    cand = candidate / "meta_test.csv"
    a = pd.read_csv(orig, dtype={"transaction_id": "string"})
    b = pd.read_csv(cand, dtype={"transaction_id": "string"})
    a.loc[0, "transaction_id"] = "000100"
    b.loc[0, "transaction_id"] = "100"
    a.to_csv(orig, index=False)
    b.to_csv(cand, index=False)
    assert load().run(original, candidate, 1e-6, 1e-6) == 1
