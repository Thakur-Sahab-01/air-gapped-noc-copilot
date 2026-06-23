"""
Train multi-horizon XGBoost failure-prediction models.

Two binary classifiers sharing the same 72-feature space:
  target_30min  — "will this link fail in the next 30 minutes?"
  target_240min — "will this link fail in the next 4 hours?"

Uses GroupShuffleSplit by link_id so the test set contains links the
model has never seen (not just future timestamps of training links) —
a fairer generalisation test.

Everything runs offline with no internet dependency.
"""
from __future__ import annotations

import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from xgboost import XGBClassifier

# Support running directly from src/ or from project root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import build_features, feature_columns

BASE     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HORIZONS = ["target_30min", "target_240min"]


def train() -> tuple[dict, dict]:
    csv_path = os.path.join(BASE, "data", "telemetry.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Run synthetic_data.py first — {csv_path} not found.")

    raw  = pd.read_csv(csv_path, parse_dates=["timestamp"])
    feat = build_features(raw)
    cols = feature_columns()

    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, test_idx = next(gss.split(feat, groups=feat["link_id"]))
    train_df = feat.iloc[train_idx]
    test_df  = feat.iloc[test_idx]

    models  = {}
    metrics = {}
    os.makedirs(os.path.join(BASE, "models"), exist_ok=True)

    for horizon in HORIZONS:
        y_tr = train_df[horizon]
        y_te = test_df[horizon]
        pos_rate = y_tr.mean()
        spw = (1 - pos_rate) / max(pos_rate, 1e-6)

        clf = XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=spw,
            eval_metric="aucpr",
            n_jobs=-1,
            random_state=42,
        )
        clf.fit(train_df[cols], y_tr)

        proba = clf.predict_proba(test_df[cols])[:, 1]
        auc   = roc_auc_score(y_te, proba)
        ap    = average_precision_score(y_te, proba)

        metrics[horizon] = {
            "roc_auc":             round(float(auc), 4),
            "avg_precision":       round(float(ap),  4),
            "train_positive_rate": round(float(pos_rate),    5),
            "test_positive_rate":  round(float(y_te.mean()), 5),
            "n_train": int(len(train_df)),
            "n_test":  int(len(test_df)),
        }
        models[horizon] = clf
        joblib.dump(clf, os.path.join(BASE, "models", f"model_{horizon}.joblib"))
        print(f"[{horizon}]  ROC-AUC={auc:.4f}  AvgPrecision={ap:.4f}"
              f"  (train pos {pos_rate:.3%}, test pos {y_te.mean():.3%})")

    with open(os.path.join(BASE, "models", "feature_columns.json"), "w") as f:
        json.dump(cols, f)
    with open(os.path.join(BASE, "models", "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nModels saved to {os.path.join(BASE, 'models')}")
    return models, metrics


if __name__ == "__main__":
    train()
