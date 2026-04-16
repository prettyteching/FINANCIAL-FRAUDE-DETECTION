import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd

MODELS_DIR = Path(__file__).parent / "models"

_FALLBACK_TYPE_STATS: Dict[str, Dict] = {
    "PAYMENT":  {"mean": 10827.0,  "std": 23167.0,  "q99": 89912.0},
    "TRANSFER": {"mean": 215310.0, "std": 444552.0,  "q99": 1940874.0},
    "CASH_OUT": {"mean": 179861.0, "std": 396776.0,  "q99": 1192520.0},
    "DEBIT":    {"mean": 5137.0,   "std": 9730.0,    "q99": 29712.0},
    "CASH_IN":  {"mean": 162058.0, "std": 323834.0,  "q99": 1480000.0},
}

_FALLBACK_IF_BOUNDS: Tuple[float, float] = (-0.20, 0.75)


class FraudPredictor:
    def __init__(self) -> None:
        self.xgb_model:    Any   = None
        self.iso_forest:   Any   = None
        self.scaler:       Any   = None
        self.feature_cols: list  = []
        self.type_map:     dict  = {}
        self.threshold:    float = 0.5
        self.type_stats:   dict  = _FALLBACK_TYPE_STATS
        self.if_bounds:    tuple = _FALLBACK_IF_BOUNDS
        self._loaded:      bool  = False

    def load(self) -> None:
        self.xgb_model    = joblib.load(MODELS_DIR / "xgboost.pkl")
        self.iso_forest   = joblib.load(MODELS_DIR / "isolation_forest.pkl")
        self.scaler       = joblib.load(MODELS_DIR / "scaler.pkl")
        self.feature_cols = joblib.load(MODELS_DIR / "feature_cols.pkl")
        self.type_map     = joblib.load(MODELS_DIR / "type_map.pkl")
        self.threshold    = float(joblib.load(MODELS_DIR / "threshold.pkl"))

        stats_path  = MODELS_DIR / "type_stats.pkl"
        bounds_path = MODELS_DIR / "if_score_bounds.pkl"
        if stats_path.exists():
            self.type_stats = joblib.load(stats_path)
        if bounds_path.exists():
            self.if_bounds = tuple(joblib.load(bounds_path))

        self._loaded = True

    def _build_features(self, transactions: List[Dict]) -> np.ndarray:
        df = pd.DataFrame(transactions)
        df.columns = [c.lower() for c in df.columns]

        df["balance_diff_orig"]    = np.abs(df["oldbalanceorig"] - df["newbalanceorig"] - df["amount"])
        df["balance_diff_dest"]    = np.abs(df["newbalancedest"] - df["oldbalancedest"] - df["amount"])
        df["amount_to_orig_ratio"] = df["amount"] / (df["oldbalanceorig"] + 1)
        df["amount_to_dest_ratio"] = df["amount"] / (df["oldbalancedest"] + 1)
        df["hour"]                 = df["step"] % 24
        df["day"]                  = (df["step"] // 24) % 30
        df["is_weekend"]           = ((df["step"] // 24) % 7 >= 5).astype(int)
        df["type_encoded"]         = (
            df["type"].str.upper().str.replace("-", "_")
            .map(self.type_map).fillna(-1).astype(int)
        )
        df["orig_zero_balance"]    = (
            (df["newbalanceorig"] == 0) & (df["oldbalanceorig"] > 0)
        ).astype(int)
        df["dest_zero_balance"]    = (
            (df["oldbalancedest"] == 0) & (df["newbalancedest"] == 0)
        ).astype(int)

        def _zscore(row: pd.Series) -> float:
            t = str(row["type"]).upper().replace("-", "_")
            s = self.type_stats.get(t, _FALLBACK_TYPE_STATS["CASH_OUT"])
            return (row["amount"] - s["mean"]) / (s["std"] + 1e-8)

        def _is_large(row: pd.Series) -> int:
            t = str(row["type"]).upper().replace("-", "_")
            s = self.type_stats.get(t, _FALLBACK_TYPE_STATS["CASH_OUT"])
            return int(row["amount"] > s["q99"])

        df["amount_zscore"]        = df.apply(_zscore,   axis=1)
        df["is_large_transaction"] = df.apply(_is_large, axis=1)

        return df[self.feature_cols].fillna(0).astype(float).values

    def predict(self, transactions: List[Dict]) -> List[Dict]:
        t0    = time.perf_counter()
        X_raw = self._build_features(transactions)
        X_sc  = self.scaler.transform(X_raw)

        xgb_proba = self.xgb_model.predict_proba(X_sc)[:, 1]

        if_raw    = -self.iso_forest.score_samples(X_sc)
        lo, hi    = self.if_bounds
        if_scores = np.clip((if_raw - lo) / (hi - lo + 1e-8), 0.0, 1.0)

        ensemble   = 0.7 * xgb_proba + 0.3 * if_scores
        elapsed_ms = (time.perf_counter() - t0) * 1000
        per_tx_ms  = elapsed_ms / len(transactions)

        return [
            {
                "is_fraud":          bool(float(ensemble[i]) >= self.threshold),
                "fraud_probability": round(float(ensemble[i]), 6),
                "xgb_score":         round(float(xgb_proba[i]), 6),
                "if_score":          round(float(if_scores[i]), 6),
                "ensemble_score":    round(float(ensemble[i]), 6),
                "risk_level":        self._risk_level(float(ensemble[i])),
                "latency_ms":        round(per_tx_ms, 3),
            }
            for i in range(len(transactions))
        ]

    @staticmethod
    def _risk_level(p: float) -> str:
        if p < 0.3:  return "LOW"
        if p < 0.6:  return "MEDIUM"
        if p < 0.85: return "HIGH"
        return "CRITICAL"
