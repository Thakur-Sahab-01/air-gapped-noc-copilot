"""
SHAP-based explainability layer.

Pipeline for each telemetry sample:
  1. XGBoost produces a failure probability.
  2. shap.TreeExplainer attributes that probability to each feature.
  3. SHAP values are aggregated per raw metric across all rolling variants
     (mean/std/slope windows), so a diagnostic metric whose signal is spread
     across window sizes still gets full credit.
  4. A rule-based mapper converts raw-metric SHAP mass → root-cause score.
     Only metrics that are near-uniquely diagnostic of one cause get a vote;
     generic symptom metrics (latency/jitter/loss) are deliberately excluded
     because they rise under every failure type near the event and would
     drown out the genuinely diagnostic signals.
  5. If the best cause's score share is below MIN_CONFIDENCE, the result is
     marked "unclassified" — an honest fallback beats a confident wrong guess.

The LLM copilot (copilot.py) only phrases the diagnosis determined here; it
never re-diagnoses. This keeps the system auditable.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
import shap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import RAW_METRICS, feature_columns

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------------------------------------------------
# Diagnostic metric → cause mapping
# Only count / utilisation metrics are included; continuous symptom metrics
# (latency_ms, jitter_ms, packet_loss_pct) are deliberately absent.
# ---------------------------------------------------------------------------
METRIC_TO_CAUSE: dict[str, dict[str, float]] = {
    "bandwidth_util_pct": {"congestion":           1.0},
    "interface_errors":   {"interface_degradation": 1.0},
    "bgp_flap_count":     {"bgp_instability":       1.0},
    "lsp_flap_count":     {"lsp_flapping":          1.0},
    "cpu_util_pct":       {"hardware_fault":         1.0},
    "device_temp_c":      {"hardware_fault":         1.0},
}

MIN_CONFIDENCE = 0.35   # below this → "unclassified"

CAUSE_DISPLAY_NAMES: dict[str, str] = {
    "congestion":           "Bandwidth congestion",
    "interface_degradation":"Interface degradation",
    "bgp_instability":      "BGP instability",
    "lsp_flapping":         "LSP flapping",
    "hardware_fault":       "Hardware / control-plane fault",
    "unclassified":         "Insufficient signal — manual review",
}

RECOMMENDED_ACTIONS: dict[str, str] = {
    "congestion":
        "Shift non-critical traffic to a secondary path or schedule a bandwidth upgrade "
        "before peak hours.",
    "interface_degradation":
        "Schedule a physical inspection of the interface, cable and optics; "
        "stage a replacement SFP for the next maintenance window.",
    "bgp_instability":
        "Check peer-session logs for the flapping neighbor; consider a dampening policy "
        "while the underlying cause is investigated.",
    "lsp_flapping":
        "Inspect the IGP topology along the LSP's path; verify link stability on each "
        "transit hop.",
    "hardware_fault":
        "Flag the device for an immediate hardware health check (fans, CPU, power, thermal) "
        "before a hard failure occurs.",
    "unclassified":
        "Escalate to L2 NOC for manual review — automated root-cause signal is insufficient.",
}

RISK_THRESHOLDS: list[tuple[float, str]] = [
    (0.75, "critical"),
    (0.40, "elevated"),
    (0.00, "normal"),
]


def _risk_level(p: float) -> str:
    for thresh, label in RISK_THRESHOLDS:
        if p >= thresh:
            return label
    return "normal"


def _base_metric(col: str) -> str:
    """'bandwidth_util_pct_mean_6' → 'bandwidth_util_pct'"""
    for m in RAW_METRICS:
        if col == m or col.startswith(m + "_"):
            return m
    return col


@dataclass
class Explanation:
    horizon:          str
    probability:      float
    risk_level:       str
    root_cause:       str
    root_cause_display: str
    confidence:       float
    top_features:     list = field(default_factory=list)  # [(col, shap_val, raw_metric)]
    recommended_action: str = ""


class FailureExplainer:
    """Loads a trained model + SHAP explainer once; reused per session."""

    def __init__(self, horizon: str, model_dir: str | None = None):
        model_dir = model_dir or os.path.join(BASE, "models")
        self.horizon  = horizon
        self.columns  = feature_columns()
        self.model    = joblib.load(os.path.join(model_dir, f"model_{horizon}.joblib"))
        self._shap    = shap.TreeExplainer(self.model)

    def explain(self, feature_row: pd.Series, top_k: int = 6) -> Explanation:
        x     = feature_row[self.columns].to_frame().T.astype(float)
        proba = float(self.model.predict_proba(x)[0, 1])
        vals  = np.asarray(self._shap(x).values)[0]

        # Top-k for display
        ranked    = np.argsort(-np.abs(vals))[:top_k]
        top_feats = [(self.columns[i], float(vals[i]), _base_metric(self.columns[i]))
                     for i in ranked]

        # Aggregate positive SHAP mass per raw metric across all its variants
        per_metric: dict[str, float] = {m: 0.0 for m in RAW_METRICS}
        for i, col in enumerate(self.columns):
            m = _base_metric(col)
            if m in per_metric and vals[i] > 0:
                per_metric[m] += float(vals[i])

        # Score each cause
        cause_scores: dict[str, float] = {c: 0.0 for c in CAUSE_DISPLAY_NAMES if c != "unclassified"}
        for metric, weight_map in METRIC_TO_CAUSE.items():
            contrib = per_metric.get(metric, 0.0)
            if contrib <= 0:
                continue
            for cause, w in weight_map.items():
                cause_scores[cause] += contrib * w

        total = sum(cause_scores.values())
        if total <= 1e-9:
            root_cause, confidence = "unclassified", 0.0
        else:
            best       = max(cause_scores, key=cause_scores.get)
            best_score = cause_scores[best] / total
            if best_score < MIN_CONFIDENCE:
                root_cause, confidence = "unclassified", best_score
            else:
                root_cause, confidence = best, best_score

        return Explanation(
            horizon           = self.horizon,
            probability       = proba,
            risk_level        = _risk_level(proba),
            root_cause        = root_cause,
            root_cause_display= CAUSE_DISPLAY_NAMES.get(root_cause, "Unknown"),
            confidence        = round(float(confidence), 3),
            top_features      = top_feats,
            recommended_action= RECOMMENDED_ACTIONS.get(root_cause, "Escalate to L2 NOC."),
        )


if __name__ == "__main__":
    from features import build_features
    raw  = pd.read_csv(os.path.join(BASE, "data", "telemetry.csv"), parse_dates=["timestamp"])
    feat = build_features(raw)
    exp  = FailureExplainer("target_240min")
    rows = feat[(feat.root_cause != "normal") & (feat.minutes_to_failure <= 30)].sample(5, random_state=1)
    for _, row in rows.iterrows():
        ex = exp.explain(row)
        print(f"\n{row.link_id} | true={row.root_cause:22s} | pred={ex.root_cause:22s} | "
              f"P={ex.probability:.2f} conf={ex.confidence:.2f}")
