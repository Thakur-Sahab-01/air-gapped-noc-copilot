# 🛡️ Air-Gapped Predictive NOC Copilot
**Bharatiya Antariksh Hackathon 2026 — Challenge 13**

> *An offline AI system that predicts MPLS link failures before they happen,
> explains the root cause in plain English, and lets an operator confirm or
> reject the diagnosis — all with zero outbound network calls at inference time.*

---

## What it does

| Stage | What happens | Where |
|-------|-------------|-------|
| **Telemetry ingestion** | Synthetic MPLS telemetry (latency, jitter, loss, utilisation, errors, BGP/LSP flaps, CPU, temp) is generated with realistic daily patterns and failure signatures | `src/synthetic_data.py` |
| **Failure prediction** | Two XGBoost classifiers predict P(failure ≤ 30 min) and P(failure ≤ 4 hr) for every link, trained on rolling-window features | `src/train_model.py` |
| **Explainability** | SHAP attributes the prediction to individual features; a rule-based mapper converts raw-metric SHAP mass → root-cause category (5 causes) with a confidence score | `src/explain.py` |
| **Copilot narrative** | A template engine (or local Ollama LLM) turns the structured explanation into a NOC-operator briefing in plain English | `src/copilot.py` |
| **Offline knowledge base** | TF-IDF retrieval over 5 runbook documents; zero model downloads required | `src/knowledge_base.py` |
| **NOC dashboard** | Streamlit UI: live simulation replay, risk table, SHAP bar chart, copilot briefing, operator feedback loop | `dashboard.py` |

---

## Quick start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run everything in one command
```bash
python setup_pipeline.py
```
This generates telemetry → trains models → launches the dashboard.
If models already exist, it skips straight to the dashboard.

### 3. Or run steps manually
```bash
cd src
python synthetic_data.py     # generates data/telemetry.csv
python train_model.py        # trains models/ (≈ 30 sec)
cd ..
streamlit run dashboard.py
```

---

## Project structure

```
air_gapped_copilot/
├── dashboard.py              ← Streamlit NOC dashboard (entry point)
├── setup_pipeline.py         ← One-command setup + launch
├── requirements.txt
├── README.md
├── src/
│   ├── synthetic_data.py     ← MPLS telemetry generator
│   ├── features.py           ← Rolling-window feature engineering
│   ├── train_model.py        ← XGBoost multi-horizon trainer
│   ├── explain.py            ← SHAP explainer + root-cause mapper
│   ├── knowledge_base.py     ← Offline TF-IDF runbook retrieval
│   ├── copilot.py            ← Template + Ollama narrative backends
│   └── simulate.py           ← Live stream replay + failure injection
├── data/
│   ├── telemetry.csv         ← Generated (51,840 rows, 18 links, 10 days)
│   └── runbooks/             ← 5 NOC runbook .txt files
└── models/
    ├── model_target_30min.joblib
    ├── model_target_240min.joblib
    ├── feature_columns.json
    └── metrics.json
```

---

## Model performance

| Model | ROC-AUC | Avg Precision | Note |
|-------|---------|---------------|------|
| 30-min horizon | **0.9788** | 0.8383 | Strong early-warning signal |
| 4-hr horizon   | **0.7096** | 0.4828 | Realistically harder; longer-horizon uncertainty is expected |

Test set uses **unseen links** (GroupShuffleSplit by link_id), not just future timestamps — a fairer generalisation test.

Root-cause attribution accuracy: **87.5%** on samples within 30 min of failure (across 5 categories, 40 samples).

---

## Optional: enable the Ollama LLM backend

```bash
# Install Ollama: https://ollama.com
ollama pull llama3.2

# Then in the dashboard sidebar, switch backend to "Ollama LLM"
```

The system always falls back to the template backend automatically if Ollama isn't reachable — the dashboard never goes silent.

---

## The "air-gapped" story for judges

**At inference time:** zero network calls. All inference, SHAP computation, root-cause mapping, knowledge-base retrieval, and narrative generation run locally.

**At setup time:** `pip install` and (optionally) `ollama pull` need internet once — exactly how real air-gapped government/defence systems work: *install from a trusted package mirror, then disconnect*.

**Demo moment:** disable Wi-Fi / unplug Ethernet before running the dashboard. Everything still works.

---

## Demo walkthrough (3-minute judge script)

1. **Open the dashboard** — show 18 links, most green, system clock advancing.
2. **Inject a failure** — sidebar → "Inject Failure" → pick `MPLS-LINK-005`, cause `BGP instability` → click "Inject + Advance".
3. **Watch the risk table update** — the link jumps from normal to elevated/critical within a few steps.
4. **Click the link** — show the SHAP attribution bar: `bgp_flap_count` dominates.
5. **Point to the copilot briefing** — plain English explanation with the recommended action.
6. **Click Confirm** — feedback logged; explain retraining loop.
7. **Disable Wi-Fi live** — advance the simulation again. Everything still works. *That's the whole point.*

---

## Root causes modelled

| Cause | Key diagnostic signal | Precursor window |
|-------|-----------------------|-----------------|
| Bandwidth congestion | `bandwidth_util_pct` spike | 90–240 min |
| Interface degradation | `interface_errors` rising | 120–240 min |
| BGP instability | `bgp_flap_count` events | 30–90 min |
| LSP flapping | `lsp_flap_count` events | 45–120 min |
| Hardware / control-plane fault | `cpu_util_pct` + `device_temp_c` | 20–60 min |

---

*Built for Bharatiya Antariksh Hackathon 2026 · Challenge 13*
