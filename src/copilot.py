"""
Copilot layer — turns a structured Explanation into a natural-language
briefing for a NOC operator.

Two backends with the same output contract:

  template  Deterministic f-string narrative. Zero dependencies, always
            available, zero latency.  Used as the default and as the
            automatic fallback when Ollama is unreachable.

  ollama    Calls a local LLM served by Ollama (http://localhost:11434).
            The prompt instructs the model to ONLY phrase the diagnosis that
            SHAP + the rule-based mapper already computed — it must not
            re-diagnose or invent new information.  This keeps the system
            auditable: the LLM is a presentation layer, not the oracle.
            Falls back to template on any connection / timeout error.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from explain import Explanation

OLLAMA_URL     = "http://localhost:11434/api/generate"
OLLAMA_TIMEOUT = 8   # seconds


def _dedup_features(top_features, max_n: int = 4) -> str:
    """Keep the strongest SHAP contributor per raw metric, then format."""
    seen: dict[str, float] = {}
    for _, shap_val, raw_metric in top_features:
        if raw_metric not in seen or abs(shap_val) > abs(seen[raw_metric]):
            seen[raw_metric] = shap_val
    ranked = sorted(seen.items(), key=lambda kv: -abs(kv[1]))[:max_n]
    parts  = []
    for metric, val in ranked:
        direction = "elevated" if val > 0 else "suppressed"
        parts.append(f"{metric} ({direction}, score {val:+.2f})")
    return ", ".join(parts)


def _template_narrative(link_id: str, ex: Explanation) -> str:
    h_label = "30 minutes" if ex.horizon == "target_30min" else "4 hours"
    if ex.root_cause == "unclassified":
        return (
            f"{link_id} is showing a {ex.risk_level} risk score ({ex.probability:.0%}) "
            f"of failure within {h_label}, but the contributing signals are too mixed "
            f"for an automated root-cause call. Recommend manual review. "
            f"Top contributing metrics: {_dedup_features(ex.top_features)}."
        )
    return (
        f"{link_id} is showing a {ex.risk_level} risk score ({ex.probability:.0%}) "
        f"of failure within {h_label}. "
        f"Leading indicators point to {ex.root_cause_display} "
        f"(confidence {ex.confidence:.0%}), driven primarily by: "
        f"{_dedup_features(ex.top_features)}. "
        f"Recommended action: {ex.recommended_action}"
    )


def _ollama_narrative(link_id: str, ex: Explanation, runbook: str, model: str) -> str:
    h_label      = "30 minutes" if ex.horizon == "target_30min" else "4 hours"
    feat_summary = _dedup_features(ex.top_features, max_n=6)
    prompt = (
        "You are a network operations assistant writing a concise briefing for a NOC engineer.\n\n"
        "The monitoring system has ALREADY determined the diagnosis below. "
        "Do NOT invent a different root cause or introduce metrics not listed. "
        "Your only task is to phrase this clearly in 3–4 sentences, like a calm colleague.\n\n"
        f"Link:            {link_id}\n"
        f"Risk horizon:    within {h_label}\n"
        f"Failure prob:    {ex.probability:.0%}  ({ex.risk_level} risk)\n"
        f"Root cause:      {ex.root_cause_display}  (confidence {ex.confidence:.0%})\n"
        f"Top signals:     {feat_summary}\n"
        f"Runbook excerpt:\n{runbook[:600]}\n\n"
        "Write the briefing now. Plain prose, no headers, no bullet points."
    )
    resp = requests.post(
        OLLAMA_URL,
        json={"model": model, "prompt": prompt, "stream": False},
        timeout=OLLAMA_TIMEOUT,
    )
    resp.raise_for_status()
    return resp.json()["response"].strip()


@dataclass
class CopilotResult:
    narrative:      str
    backend_used:   str   # "ollama" | "template"
    fallback_reason: str | None = None


class Copilot:
    def __init__(self, knowledge_base, backend: str = "template", ollama_model: str = "llama3.2"):
        self.kb           = knowledge_base
        self.backend      = backend
        self.ollama_model = ollama_model

    def brief(self, link_id: str, ex: Explanation) -> CopilotResult:
        if self.backend == "template":
            return CopilotResult(_template_narrative(link_id, ex), "template")

        runbook = self.kb.retrieve_for_cause(ex.root_cause) or ""
        try:
            text = _ollama_narrative(link_id, ex, runbook, self.ollama_model)
            return CopilotResult(text, "ollama")
        except Exception as e:
            return CopilotResult(
                narrative      = _template_narrative(link_id, ex),
                backend_used   = "template",
                fallback_reason= str(e),
            )


if __name__ == "__main__":
    import pandas as pd
    from features import build_features
    from knowledge_base import KnowledgeBase

    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw  = pd.read_csv(os.path.join(base, "data", "telemetry.csv"), parse_dates=["timestamp"])
    feat = build_features(raw)

    from explain import FailureExplainer
    exp     = FailureExplainer("target_240min")
    kb      = KnowledgeBase()
    copilot = Copilot(kb, backend="template")

    sample = feat[(feat.root_cause == "lsp_flapping") & (feat.minutes_to_failure <= 20)].iloc[0]
    ex     = exp.explain(sample)
    result = copilot.brief(sample.link_id, ex)
    print("=== Template backend ===")
    print(result.narrative)
