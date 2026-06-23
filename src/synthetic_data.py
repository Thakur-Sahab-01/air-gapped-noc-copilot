"""
Synthetic MPLS telemetry generator.

Simulates 18 links over 10 days at 5-minute intervals with realistic
daily-traffic seasonality, then injects category-specific failure
precursor signatures (congestion ramp, interface error burst, BGP flap,
LSP flap, hardware thermal stress) ahead of each failure event.

Fully offline. No external data, no network calls, no API keys.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

INTERVAL_MIN = 5
LOOKAHEAD_MIN = 240

ROOT_CAUSES = [
    "congestion",
    "interface_degradation",
    "bgp_instability",
    "lsp_flapping",
    "hardware_fault",
]


@dataclass
class LinkProfile:
    link_id: str
    baseline_latency: float
    baseline_util: float
    tier: str  # "core" | "edge"


def _make_links(n_links: int, rng: np.random.Generator) -> list[LinkProfile]:
    links = []
    for i in range(n_links):
        tier = "core" if i < max(1, n_links // 3) else "edge"
        baseline_latency = rng.uniform(3, 12) if tier == "core" else rng.uniform(10, 45)
        baseline_util = rng.uniform(25, 55)
        links.append(LinkProfile(f"MPLS-LINK-{i + 1:03d}", baseline_latency, baseline_util, tier))
    return links


def _daily_pattern(n_steps: int, interval_min: int) -> np.ndarray:
    minutes = (np.arange(n_steps) * interval_min) % (24 * 60)
    hours = minutes / 60.0
    return 0.5 + 0.45 * np.exp(-((hours - 13.5) ** 2) / (2 * 4.5 ** 2))


def _schedule_failures(n_steps: int, rng: np.random.Generator, avg_days_between: float = 3.5):
    events = []
    step = 0
    steps_per_day = int(24 * 60 / INTERVAL_MIN)
    while step < n_steps:
        gap_days = rng.exponential(avg_days_between)
        step += max(1, int(gap_days * steps_per_day))
        if step >= n_steps - 5:
            break
        cause = rng.choice(ROOT_CAUSES)
        precursor_min = {
            "congestion": rng.uniform(90, 240),
            "interface_degradation": rng.uniform(120, 240),
            "bgp_instability": rng.uniform(30, 90),
            "lsp_flapping": rng.uniform(45, 120),
            "hardware_fault": rng.uniform(20, 60),
        }[cause]
        events.append({
            "failure_step": step,
            "cause": cause,
            "precursor_steps": max(1, int(precursor_min / INTERVAL_MIN)),
        })
    return events


def generate(n_links: int = 18, days: int = 10, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_steps = int(days * 24 * 60 / INTERVAL_MIN)
    start = datetime(2026, 1, 1)
    timestamps = [start + timedelta(minutes=INTERVAL_MIN * i) for i in range(n_steps)]
    daily = _daily_pattern(n_steps, INTERVAL_MIN)
    links = _make_links(n_links, rng)
    all_rows = []

    for link in links:
        events = _schedule_failures(n_steps, rng)
        event_by_step = {}
        for ev in events:
            lo = max(0, ev["failure_step"] - ev["precursor_steps"])
            for s in range(lo, ev["failure_step"] + 1):
                progress = (s - lo) / max(ev["precursor_steps"], 1)
                event_by_step[s] = (ev["cause"], float(np.clip(progress, 0.0, 1.0)), ev["failure_step"])

        latency = link.baseline_latency + rng.normal(0, 1.0, n_steps) + (daily - 0.5) * 2
        jitter = np.clip(latency * 0.08 + rng.normal(0, 0.4, n_steps), 0.1, None)
        util = np.clip(link.baseline_util * daily / daily.mean() + rng.normal(0, 3, n_steps), 1, 99)
        loss = np.clip(rng.normal(0.02, 0.02, n_steps), 0, None)
        iface_err = rng.poisson(0.1, n_steps).astype(float)
        bgp_flap = rng.poisson(0.02, n_steps).astype(float)
        lsp_flap = rng.poisson(0.02, n_steps).astype(float)
        cpu_util = np.clip(rng.normal(30, 5, n_steps), 5, 95)
        temp = np.clip(rng.normal(42, 2, n_steps), 25, None)

        for s, (cause, progress, fail_step) in event_by_step.items():
            ramp = progress ** 1.5
            if cause == "congestion":
                util[s] = min(99, util[s] + ramp * 45)
                latency[s] += ramp * 25
                jitter[s] += ramp * 8
                loss[s] += ramp * (3 if progress > 0.85 else 0.3)
            elif cause == "interface_degradation":
                iface_err[s] += ramp * 30 * rng.uniform(0.5, 1.5)
                loss[s] += ramp * (4 if progress > 0.8 else 0.4)
                jitter[s] += ramp * 3
            elif cause == "bgp_instability":
                if rng.random() < 0.3 + 0.5 * progress:
                    bgp_flap[s] += rng.poisson(2) + 1
                latency[s] += ramp * 6
                loss[s] += ramp * (5 if progress > 0.9 else 0.2)
            elif cause == "lsp_flapping":
                if rng.random() < 0.25 + 0.55 * progress:
                    lsp_flap[s] += rng.poisson(2) + 1
                jitter[s] += ramp * 10
                latency[s] += ramp * 8
            elif cause == "hardware_fault":
                cpu_util[s] = min(98, cpu_util[s] + ramp * 50)
                temp[s] += ramp * 18
                loss[s] += ramp * (3 if progress > 0.85 else 0.2)
            if s == fail_step:
                loss[s] = max(loss[s], 60)

        df = pd.DataFrame({
            "timestamp": timestamps,
            "link_id": link.link_id,
            "tier": link.tier,
            "latency_ms": np.clip(latency, 0.5, None).round(2),
            "jitter_ms": jitter.round(2),
            "packet_loss_pct": np.clip(loss, 0, 100).round(3),
            "bandwidth_util_pct": util.round(2),
            "interface_errors": iface_err.round(0).astype(int),
            "bgp_flap_count": bgp_flap.round(0).astype(int),
            "lsp_flap_count": lsp_flap.round(0).astype(int),
            "cpu_util_pct": cpu_util.round(2),
            "device_temp_c": temp.round(2),
        })

        time_to_fail = np.full(n_steps, np.inf)
        cause_label = np.array(["normal"] * n_steps, dtype=object)
        for ev in events:
            fstep = ev["failure_step"]
            lo = max(0, fstep - int(LOOKAHEAD_MIN / INTERVAL_MIN))
            for s in range(lo, fstep + 1):
                ttf = (fstep - s) * INTERVAL_MIN
                if ttf < time_to_fail[s]:
                    time_to_fail[s] = ttf
                    cause_label[s] = ev["cause"]

        df["minutes_to_failure"] = time_to_fail
        df["root_cause"] = cause_label
        df["target_30min"] = (df["minutes_to_failure"] <= 30).astype(int)
        df["target_240min"] = (df["minutes_to_failure"] <= 240).astype(int)
        all_rows.append(df)

    out = pd.concat(all_rows, ignore_index=True)
    out = out.sort_values(["link_id", "timestamp"]).reset_index(drop=True)
    return out


if __name__ == "__main__":
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_path = os.path.join(base, "data", "telemetry.csv")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df = generate()
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df):,} rows across {df.link_id.nunique()} links  →  {out_path}")
    print(f"\nPositive rate  (30 min):  {df.target_30min.mean():.3%}")
    print(f"Positive rate (240 min): {df.target_240min.mean():.3%}")
