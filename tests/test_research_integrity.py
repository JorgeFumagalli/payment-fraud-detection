"""Data-free regression tests for the audited chargeback research pipeline.

These tests exercise only a source-extracted pure function. They never load the
private dataset, train models, or disclose transaction identifiers.
"""
from collections import defaultdict, deque
from pathlib import Path
import ast

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
FE_SOURCE = ROOT / 'experiments' / 'supervised' / '02_feature_engineering.py'
SUP_SOURCE = ROOT / 'experiments' / 'supervised' / '03_supervised_learning.py'
ANOM_SOURCE = ROOT / 'experiments' / 'anomaly' / '04_anomaly_detection.py'


def _extract_behavioral_function():
    """Do not run notebook-style top-level file operations on import."""
    tree = ast.parse(FE_SOURCE.read_text(encoding='utf-8'))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                and n.name == 'build_causal_behavioral_features')
    unit = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
    namespace = {'defaultdict': defaultdict, 'deque': deque, 'pd': pd, 'np': np}
    exec(compile(unit, str(FE_SOURCE), 'exec'), namespace)
    return namespace['build_causal_behavioral_features']


def _sample():
    t0 = pd.Timestamp('2020-01-01 00:00:00')
    offsets = [0, 30, 30, 120, 27 * 60]
    return pd.DataFrame({
        'transaction_id': [100, 101, 102, 103, 104],
        'transaction_date': [t0 + pd.Timedelta(minutes=i) for i in offsets],
        'transaction_amount': [10., 20., 30., 40., 50.],
        'merchant_id': [1] * 5,
        'user_id': [8] * 5,
        'card_number': ['synthetic-token'] * 5,
        'device_id': [2] * 5,
        'has_cbk': [0, 1, 0, 1, 0],
    })


def test_no_future_or_same_timestamp_history():
    out = _extract_behavioral_function()(_sample())
    assert out['user_prior_count'].tolist() == [0, 1, 1, 3, 4]
    assert out['user_prior_1h'].tolist() == [0, 1, 1, 0, 0]
    assert out['user_prior_24h'].tolist() == [0, 1, 1, 3, 0]
    assert out['user_time_since_last_tx_hours'].iloc[1] == 0.5
    assert out['user_time_since_last_tx_hours'].iloc[2] == 0.5


def test_future_data_cannot_change_prior_features():
    fn = _extract_behavioral_function()
    before = fn(_sample().iloc[:4].reset_index(drop=True))
    after = fn(_sample()).iloc[:4].reset_index(drop=True)
    pd.testing.assert_frame_equal(before, after, check_exact=True)


def test_chargeback_labels_cannot_change_predictors():
    fn = _extract_behavioral_function()
    base = _sample()
    changed = base.copy()
    changed['has_cbk'] = 1 - changed['has_cbk']
    a = fn(base).drop(columns='has_cbk')
    b = fn(changed).drop(columns='has_cbk')
    pd.testing.assert_frame_equal(a, b, check_exact=True)


def test_29_features_exclude_target_and_raw_ids():
    tree = ast.parse(FE_SOURCE.read_text(encoding='utf-8'))
    assignment = next(n for n in tree.body if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == 'FEATURE_COLUMNS'
                              for t in n.targets))
    features = ast.literal_eval(assignment.value)
    assert len(features) == len(set(features)) == 29
    assert not set(features).intersection({'has_cbk', 'transaction_id', 'merchant_id',
                                           'user_id', 'card_number', 'device_id'})


def test_both_trails_select_on_validation_not_test():
    supervised = SUP_SOURCE.read_text(encoding='utf-8')
    anomaly = ANOM_SOURCE.read_text(encoding='utf-8')
    assert 'SELECTED_MODEL = validation_metrics.iloc[0]["model"]' in supervised
    assert 'selected_model_name = str(validation_results.iloc[0]["model"])' in anomaly
    assert 'thresholds[SELECTED_MODEL]["threshold"]' in supervised


def test_private_raw_data_not_present_in_checkout():
    assert not (ROOT / 'df1.csv').exists()
    assert not (ROOT / 'test_predictions.csv').exists()
    assert not (ROOT / 'processed_data').exists()
