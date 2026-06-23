"""
Live telemetry stream simulator.

Replays the synthetic CSV in time order one step at a time, giving the
dashboard a "live" feed without any real network data.

The inject_failure() method lets a demonstrator trigger a failure signature
on demand — the model detects it in real time, which is the most compelling
judge demo moment.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import build_features

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TelemetryStream:
    def __init__(self, csv_path: str | None = None, history_steps: int = 12):
        csv_path = csv_path or os.path.join(BASE, "data", "telemetry.csv")
        self.raw        = pd.read_csv(csv_path, parse_dates=["timestamp"])
        self.link_ids   = sorted(self.raw.link_id.unique().tolist())
        self.timestamps = sorted(self.raw.timestamp.unique().tolist())
        self.cursor     = history_steps

    def total_steps(self) -> int:
        return len(self.timestamps)

    def current_time(self) -> pd.Timestamp:
        idx = min(self.cursor, len(self.timestamps) - 1)
        return pd.Timestamp(self.timestamps[idx])

    def advance(self, n: int = 1):
        self.cursor = min(self.cursor + n, len(self.timestamps) - 1)

    def reset(self):
        self.cursor = 12

    def snapshot_with_features(self) -> pd.DataFrame:
        """One engineered feature row per link at the current cursor time."""
        lo          = max(0, self.cursor - 60)
        window      = self.timestamps[lo: self.cursor + 1]
        subset      = self.raw[self.raw.timestamp.isin(window)].copy()
        feat        = build_features(subset)
        now         = self.timestamps[self.cursor]
        return feat[feat.timestamp == now].reset_index(drop=True)

    def history_for_link(self, link_id: str, n: int = 48) -> pd.DataFrame:
        lo     = max(0, self.cursor - n)
        window = self.timestamps[lo: self.cursor + 1]
        g      = self.raw[(self.raw.link_id == link_id) & self.raw.timestamp.isin(window)]
        return g.sort_values("timestamp")

    def inject_failure(self, link_id: str, cause: str, steps_to_failure: int = 8):
        """Ramp chosen link toward a failure signature for the judge demo."""
        future = self.timestamps[self.cursor: self.cursor + steps_to_failure + 1]
        mask   = (self.raw.link_id == link_id) & self.raw.timestamp.isin(future)
        idx    = self.raw[mask].index
        n      = len(idx)
        if n == 0:
            return
        ramp = (np.linspace(0.15, 1.0, n) ** 1.5)

        if cause == "congestion":
            self.raw.loc[idx, "bandwidth_util_pct"] = np.clip(
                self.raw.loc[idx, "bandwidth_util_pct"].values + ramp * 50, 0, 99)
            self.raw.loc[idx, "latency_ms"] = (
                self.raw.loc[idx, "latency_ms"].values + ramp * 20)
            self.raw.loc[idx, "jitter_ms"] = (
                self.raw.loc[idx, "jitter_ms"].values + ramp * 6)

        elif cause == "interface_degradation":
            self.raw.loc[idx, "interface_errors"] = (
                self.raw.loc[idx, "interface_errors"].values + (ramp * 35).astype(int))
            self.raw.loc[idx, "packet_loss_pct"] = (
                self.raw.loc[idx, "packet_loss_pct"].values + ramp * 3)

        elif cause == "bgp_instability":
            self.raw.loc[idx, "bgp_flap_count"] = (
                self.raw.loc[idx, "bgp_flap_count"].values + (ramp * 5).astype(int))
            self.raw.loc[idx, "latency_ms"] = (
                self.raw.loc[idx, "latency_ms"].values + ramp * 5)

        elif cause == "lsp_flapping":
            self.raw.loc[idx, "lsp_flap_count"] = (
                self.raw.loc[idx, "lsp_flap_count"].values + (ramp * 5).astype(int))
            self.raw.loc[idx, "jitter_ms"] = (
                self.raw.loc[idx, "jitter_ms"].values + ramp * 9)

        elif cause == "hardware_fault":
            self.raw.loc[idx, "cpu_util_pct"] = np.clip(
                self.raw.loc[idx, "cpu_util_pct"].values + ramp * 55, 0, 98)
            self.raw.loc[idx, "device_temp_c"] = (
                self.raw.loc[idx, "device_temp_c"].values + ramp * 16)


if __name__ == "__main__":
    s = TelemetryStream()
    print(f"Timesteps={s.total_steps()}  Links={len(s.link_ids)}")
    snap = s.snapshot_with_features()
    print(f"Snapshot @ {s.current_time()}: {len(snap)} rows × {snap.shape[1]} cols")
    s.advance(20)
    print(f"After advance: {s.current_time()}")
    s.inject_failure("MPLS-LINK-001", "congestion")
    print("inject_failure: OK")
