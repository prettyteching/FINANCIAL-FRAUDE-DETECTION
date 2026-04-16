"""Unit tests — mocked models, no file I/O needed."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'api'))

import numpy as np
import pytest
from predictor import FraudPredictor, _FALLBACK_TYPE_STATS

FEATURE_COLS = [
    "amount", "oldbalanceorig", "newbalanceorig", "oldbalancedest", "newbalancedest",
    "balance_diff_orig", "balance_diff_dest",
    "amount_to_orig_ratio", "amount_to_dest_ratio",
    "hour", "day", "is_weekend", "type_encoded",
    "orig_zero_balance", "dest_zero_balance",
    "amount_zscore", "is_large_transaction",
]
IDX = {col: i for i, col in enumerate(FEATURE_COLS)}

TYPE_MAP = {
    "CASH_IN": 0, "CASH-IN": 0,
    "CASH_OUT": 1, "CASH-OUT": 1,
    "DEBIT": 2, "PAYMENT": 3, "TRANSFER": 4,
}


class _MockScaler:
    def transform(self, X): return X

class _MockXGB:
    def __init__(self, proba=0.05): self._proba = proba
    def predict_proba(self, X):
        n = X.shape[0]
        return np.column_stack([np.full(n, 1 - self._proba), np.full(n, self._proba)])

class _MockIF:
    def __init__(self, score=-0.1): self._score = score
    def score_samples(self, X): return np.full(X.shape[0], self._score)


@pytest.fixture
def predictor():
    p = FraudPredictor()
    p.xgb_model    = _MockXGB(proba=0.05)
    p.iso_forest   = _MockIF(score=-0.1)
    p.scaler       = _MockScaler()
    p.feature_cols = FEATURE_COLS
    p.type_map     = TYPE_MAP
    p.threshold    = 0.5
    p.type_stats   = _FALLBACK_TYPE_STATS
    p.if_bounds    = (-0.20, 0.75)
    p._loaded      = True
    return p


PAYMENT_TX  = {"step": 1, "type": "PAYMENT",  "amount": 9839.64,
               "oldbalanceorig": 170136.0, "newbalanceorig": 160296.36,
               "oldbalancedest": 0.0, "newbalancedest": 0.0}
TRANSFER_TX = {"step": 1, "type": "TRANSFER", "amount": 181.0,
               "oldbalanceorig": 181.0, "newbalanceorig": 0.0,
               "oldbalancedest": 0.0, "newbalancedest": 0.0}


def test_features_shape_single(predictor):
    assert predictor._build_features([PAYMENT_TX]).shape == (1, len(FEATURE_COLS))

def test_features_shape_batch(predictor):
    assert predictor._build_features([PAYMENT_TX, TRANSFER_TX]).shape == (2, len(FEATURE_COLS))

def test_balance_diff_orig_zero_when_balanced(predictor):
    tx = {**PAYMENT_TX, "amount": 100.0, "oldbalanceorig": 200.0, "newbalanceorig": 100.0}
    X  = predictor._build_features([tx])
    assert float(X[0, IDX["balance_diff_orig"]]) == pytest.approx(0.0, abs=1e-3)

def test_orig_zero_balance_flag_set(predictor):
    tx = {**PAYMENT_TX, "oldbalanceorig": 1000.0, "newbalanceorig": 0.0}
    assert predictor._build_features([tx])[0, IDX["orig_zero_balance"]] == 1.0

def test_orig_zero_balance_flag_not_set(predictor):
    tx = {**PAYMENT_TX, "oldbalanceorig": 0.0, "newbalanceorig": 0.0}
    assert predictor._build_features([tx])[0, IDX["orig_zero_balance"]] == 0.0

@pytest.mark.parametrize("step,expected", [(1,1),(24,0),(25,1),(100,4)])
def test_hour_extraction(predictor, step, expected):
    tx = {**PAYMENT_TX, "step": step}
    assert predictor._build_features([tx])[0, IDX["hour"]] == expected

@pytest.mark.parametrize("tx_type,code", [
    ("CASH_IN",0),("CASH_OUT",1),("DEBIT",2),("PAYMENT",3),("TRANSFER",4)])
def test_type_encoding(predictor, tx_type, code):
    tx = {**PAYMENT_TX, "type": tx_type}
    assert predictor._build_features([tx])[0, IDX["type_encoded"]] == code

def test_predict_returns_all_fields(predictor):
    r = predictor.predict([PAYMENT_TX])[0]
    for key in ("is_fraud","fraud_probability","xgb_score","if_score",
                "ensemble_score","risk_level","latency_ms"):
        assert key in r

def test_is_fraud_matches_threshold(predictor):
    r = predictor.predict([PAYMENT_TX])[0]
    assert r["is_fraud"] == (r["ensemble_score"] >= predictor.threshold)

@pytest.mark.parametrize("p,expected", [
    (0.05,"LOW"),(0.30,"MEDIUM"),(0.60,"HIGH"),(0.85,"CRITICAL")])
def test_risk_levels(p, expected):
    assert FraudPredictor._risk_level(p) == expected
