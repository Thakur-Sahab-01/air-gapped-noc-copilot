"""
Offline knowledge base over NOC runbook documents.

Uses TF-IDF + cosine similarity (scikit-learn) — deliberately NOT a neural
embedding model.  A sentence-transformer needs its weights downloaded from
the internet at first run; TF-IDF needs nothing beyond the runbook text
files already on disk.  For a small, curated library this retrieval quality
is more than sufficient, and the deployment story is cleaner.
"""
from __future__ import annotations

import glob
import os
import sys

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

BASE        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNBOOK_DIR = os.path.join(BASE, "data", "runbooks")


class KnowledgeBase:
    def __init__(self, runbook_dir: str | None = None):
        runbook_dir = runbook_dir or RUNBOOK_DIR
        self.names, self.texts = [], []
        for path in sorted(glob.glob(os.path.join(runbook_dir, "*.txt"))):
            with open(path) as f:
                self.texts.append(f.read())
            self.names.append(os.path.splitext(os.path.basename(path))[0])

        if not self.texts:
            raise FileNotFoundError(f"No runbook .txt files found in {runbook_dir}")

        self.vec    = TfidfVectorizer(stop_words="english")
        self.matrix = self.vec.fit_transform(self.texts)

    def retrieve(self, query: str, top_k: int = 1) -> list[dict]:
        q_vec = self.vec.transform([query])
        sims  = cosine_similarity(q_vec, self.matrix)[0]
        idx   = sorted(range(len(sims)), key=lambda i: -sims[i])[:top_k]
        return [{"name": self.names[i], "score": float(sims[i]), "text": self.texts[i]} for i in idx]

    def retrieve_for_cause(self, root_cause: str) -> str:
        """Direct lookup by cause slug (matches runbook filenames).
        Falls back to TF-IDF search for 'unclassified' or future causes."""
        if root_cause in self.names:
            return self.texts[self.names.index(root_cause)]
        hits = self.retrieve(root_cause.replace("_", " "), top_k=1)
        return hits[0]["text"] if hits else ""


if __name__ == "__main__":
    kb = KnowledgeBase()
    print(f"Loaded {len(kb.names)} runbooks: {kb.names}")
    for cause in ["congestion", "lsp_flapping", "unclassified"]:
        text  = kb.retrieve_for_cause(cause)
        first = (text or "(no match)").strip().splitlines()[0]
        print(f"  {cause:24s} → {first}")
