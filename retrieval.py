from typing import List, Dict, Tuple, Optional
import re

import numpy as np
from sentence_transformers import SentenceTransformer

from utils import Chunk, semantic_chunks, cosine_sim, generate_aliases, extract_years_ages


TEMPORAL_KEYWORDS = [
    # years, ages, seasons etc. are matched outside, here common temporal cue words
    "before", "after", "during", "when", "while", "since", "until",
    "spring", "summer", "autumn", "fall", "winter",
]


class HybridRetriever:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def build_index(self, story_id: str, text: str, character_name: Optional[str]) -> Dict:
        chunks: List[Chunk] = semantic_chunks(text, story_id)
        passages = [c.text for c in chunks]
        embeds = self.model.encode(passages, normalize_embeddings=True)
        aliases = generate_aliases(character_name or "")
        index = {
            "story_id": story_id,
            "chunks": chunks,
            "embeddings": np.array(embeds, dtype=np.float32),
            "character": (character_name or "").lower(),
            "aliases": aliases,
        }
        return index

    def _keyword_boost(self, passage: str, claim: str, character: str, aliases: List[str]) -> float:
        score = 0.0
        p = passage.lower()
        c = claim.lower()
        # character and aliases
        if character and character in p:
            score += 0.2
        if aliases and any(a in p for a in aliases):
            score += 0.15
        if aliases and any(a in c for a in aliases):
            score += 0.05
        # Shared keywords overlap (simple): nouns approx by words >3 chars
        p_words = set([w for w in re.findall(r"[a-zA-Z]+", p) if len(w) > 3])
        c_words = set([w for w in re.findall(r"[a-zA-Z]+", c) if len(w) > 3])
        overlap = len(p_words & c_words)
        score += min(0.2, 0.01 * overlap)
        # temporal cues
        if any(t in p for t in TEMPORAL_KEYWORDS) and any(t in c for t in TEMPORAL_KEYWORDS):
            score += 0.1
        # numeric year/age matching (temporal normalization)
        p_time = extract_years_ages(p)
        c_time = extract_years_ages(c)
        p_years = set(p_time.get("years", []))
        c_years = set(c_time.get("years", []))
        if p_years and c_years and (p_years & c_years):
            score += 0.15
        p_ages = set(p_time.get("ages", []))
        c_ages = set(c_time.get("ages", []))
        if p_ages and c_ages and (p_ages & c_ages):
            score += 0.1
        return score

    def retrieve(self, index: Dict, claim: str, top_k: int = 5) -> List[Tuple[Chunk, float]]:
        claim_emb = self.model.encode([claim], normalize_embeddings=True)[0]
        sims = index["embeddings"] @ claim_emb  # cosine if normalized
        scored: List[Tuple[int, float]] = [(i, float(s)) for i, s in enumerate(sims)]
        # add keyword boost
        for i, (idx, base) in enumerate(scored):
            passage = index["chunks"][idx].text
            boost = self._keyword_boost(passage, claim, index["character"], index.get("aliases", []))
            scored[i] = (idx, base + boost)
        scored.sort(key=lambda x: x[1], reverse=True)
        out: List[Tuple[Chunk, float]] = []
        for idx, sc in scored[:top_k]:
            out.append((index["chunks"][idx], sc))
        return out
