"""
Feature engineering — shared by training and live inference.

For each of 9 raw metrics, computes rolling mean/std over 3 windows
(15 / 30 / 60 min) plus a 30-minute slope.  That gives 72 engineered
columns on top of the 9 raw ones → 81 total.

Because this module is imported by both train_model.py and simulate.py,
the live stream always sees exactly the feature schema the model was
trained on.
"""
from __future__ import annotations

import pandas as pd

RAW_METRICS = [
    "latency_ms",
    "jitter_ms",
    "packet_loss_pct",
    "bandwidth_util_pct",
    "interface_errors",
    "bgp_flap_count",
    "lsp_flap_count",
    "cpu_util_pct",
    "device_temp_c",
]

ROLLING_WINDOWS = [3, 6, 12]   # 15 / 30 / 60 minutes at 5-min sampling


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add rolling mean / std / slope columns per link, in time order."""
    df = df.sort_values(["link_id", "timestamp"]).copy()
    out = []
    for _, g in df.groupby("link_id", sort=False):
        g = g.copy()
        for m in RAW_METRICS:
            for w in ROLLING_WINDOWS:
                roll = g[m].rolling(window=w, min_periods=1)
                g[f"{m}_mean_{w}"] = roll.mean()
                g[f"{m}_std_{w}"]  = roll.std().fillna(0)
            g[f"{m}_slope_6"] = g[m].diff(6).fillna(0) / 6.0
        out.append(g)
    result = pd.concat(out, ignore_index=True)
    return result.sort_values(["link_id", "timestamp"]).reset_index(drop=True)


def feature_columns() -> list[str]:
    cols = []
    for m in RAW_METRICS:
        cols.append(m)
        for w in ROLLING_WINDOWS:
            cols.append(f"{m}_mean_{w}")
            cols.append(f"{m}_std_{w}")
        cols.append(f"{m}_slope_6")
    return cols


if __name__ == "__main__":
    import os, pandas as pd
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw  = pd.read_csv(os.path.join(base, "data", "telemetry.csv"), parse_dates=["timestamp"])
    feat = build_features(raw)
    cols = feature_columns()
    print(f"Feature columns: {len(cols)}")
    print(feat[cols].describe().T[["mean","std","min","max"]].head(8).to_string())
