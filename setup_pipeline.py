#!/usr/bin/env python3
"""
One-command setup: generates data, trains models, then launches the dashboard.

Usage:
    python setup_pipeline.py           # full setup + launch dashboard
    python setup_pipeline.py --no-ui   # setup only, skip streamlit launch
"""
import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC  = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)


def step(title: str):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def run_step(label: str, module: str):
    step(label)
    result = subprocess.run([sys.executable, os.path.join(SRC, module)], check=False)
    if result.returncode != 0:
        print(f"\n❌  {module} failed — see error above.")
        sys.exit(1)
    print(f"✅  {module} complete.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-ui",  action="store_true", help="Skip launching the dashboard")
    parser.add_argument("--force",  action="store_true", help="Re-run even if models exist")
    args = parser.parse_args()

    print("\n🛡️  Air-Gapped Predictive NOC Copilot — Setup")
    print("   Bharatiya Antariksh Hackathon 2026 — Challenge 13")

    model_path = os.path.join(ROOT, "models", "model_target_30min.joblib")
    csv_path   = os.path.join(ROOT, "data",   "telemetry.csv")

    if os.path.exists(model_path) and not args.force:
        print("\n✅  Models already trained. Use --force to retrain.")
    else:
        run_step("Step 1/2 — Generating synthetic MPLS telemetry", "synthetic_data.py")
        run_step("Step 2/2 — Training failure-prediction models",  "train_model.py")

    print(f"\n{'='*60}")
    print("  Setup complete!")
    if os.path.exists(model_path):
        import json
        with open(os.path.join(ROOT, "models", "metrics.json")) as f:
            m = json.load(f)
        print(f"  30-min model   ROC-AUC = {m['target_30min']['roc_auc']}")
        print(f"  240-min model  ROC-AUC = {m['target_240min']['roc_auc']}")
    print(f"{'='*60}")

    if not args.no_ui:
        print("\n🚀  Launching dashboard …  (Ctrl+C to stop)\n")
        time.sleep(1)
        subprocess.run([
            sys.executable, "-m", "streamlit", "run",
            os.path.join(ROOT, "dashboard.py"),
            "--server.headless", "true",
        ])


if __name__ == "__main__":
    main()
