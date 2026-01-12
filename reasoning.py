from typing import List, Tuple, Dict, Optional
import os

import numpy as np
from transformers import pipeline

try:
    from openai import OpenAI  # type: ignore
except Exception:
    OpenAI = None  # type: ignore


class NLIRater:
    """
    Lightweight NLI-based comparison. Returns scores for entailment/contradiction/neutral.
    Default: local transformer pipeline (roberta-large-mnli).
    Optional: OpenAI model via API for robustness (disabled by default).
    """

    def __init__(self, use_openai: bool = False, openai_model: str = "gpt-4o-mini"):
        self.use_openai = use_openai and (os.getenv("OPENAI_API_KEY") is not None) and (OpenAI is not None)
        if self.use_openai:
            self.client = OpenAI()
            self.openai_model = openai_model
            self.local_nli = None
        else:
            # Use a smaller, faster NLI model
            self.local_nli = pipeline("text-classification", model="facebook/bart-large-mnli", return_all_scores=True)
            self.client = None

    def score_pair(self, claim: str, evidence: str) -> Dict[str, float]:
        """Return class->prob map for entailment/contradiction/neutral."""
        if self.use_openai and self.client is not None:
            # Constrain to classification instruction; expect JSON-like triple
            prompt = (
                "You are a strict NLI judge. Given a CLAIM and EVIDENCE from a novel, "
                "classify if EVIDENCE entails, contradicts, or is unrelated (neutral) to the CLAIM. "
                "Reply with a JSON object with keys entailment, contradiction, neutral (probabilities summing to 1).\n\n"
                f"CLAIM: {claim}\nEVIDENCE: {evidence}\n"
            )
            try:
                resp = self.client.chat.completions.create(
                    model=self.openai_model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                )
                txt = resp.choices[0].message.content or ""
                # naive parse
                import json
                probs = json.loads(txt)
                return {
                    "entailment": float(probs.get("entailment", 0.0)),
                    "contradiction": float(probs.get("contradiction", 0.0)),
                    "neutral": float(probs.get("neutral", 0.0)),
                }
            except Exception:
                # fallback to local
                pass
        assert self.local_nli is not None
        # Truncate to avoid tensor dimension errors
        max_length = 400  # Conservative limit for roberta-large
        claim_trunc = claim[:max_length//2] if len(claim) > max_length//2 else claim
        evidence_trunc = evidence[:max_length//2] if len(evidence) > max_length//2 else evidence
        joined = f"{claim_trunc} </s></s> {evidence_trunc}"
        scores = self.local_nli(joined)[0]
        # Map labels to canonical keys
        out = {"entailment": 0.0, "contradiction": 0.0, "neutral": 0.0}
        for item in scores:
            label = item["label"].lower()
            score = float(item["score"])
            if "entail" in label:
                out["entailment"] = score
            elif "contra" in label:
                out["contradiction"] = score
            else:
                out["neutral"] = score
        # normalize to sum 1
        s = sum(out.values())
        if s > 0:
            for k in out:
                out[k] /= s
        return out

    def compare(self, claim: str, evidences: List[str]) -> List[Dict[str, float]]:
        return [self.score_pair(claim, ev) for ev in evidences]
