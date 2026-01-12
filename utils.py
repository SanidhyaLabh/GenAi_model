import os
import json
import re
from dataclasses import dataclass
from typing import List, Tuple, Dict, Iterable, Optional

import numpy as np
import nltk

# Ensure sentence splitter is available
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    try:
        nltk.download('punkt')
        nltk.download('punkt_tab')
    except Exception:
        pass


@dataclass
class Chunk:
    story_id: str
    chunk_id: int
    text: str
    start_char: int
    end_char: int


def load_ingested_jsonl(ingestion_dir: str) -> Dict[str, str]:
    """Load Pathway-written JSONL and return mapping story_id -> full text."""
    path = os.path.join(ingestion_dir, 'ingested.jsonl')
    texts: Dict[str, str] = {}
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            row = json.loads(line)
            sid = row['story_id']
            txt = row['text']
            texts[sid] = txt
    return texts


def sent_tokenize(text: str) -> List[str]:
    # Fast simple sentence splitter for large texts
    # Split on sentence punctuation followed by whitespace
    sentences = re.split(r'(?<=[.!?])\s+', text)
    # Filter out empty strings and very short fragments
    return [s.strip() for s in sentences if len(s.strip()) > 10]


def semantic_chunks(text: str, story_id: str, target_tokens: int = 500, overlap_sentences: int = 1) -> List[Chunk]:
    """Chunk into sentence windows with overlap; target ~350 tokens (~250-500 words).
    This avoids global summarization while preserving local coherence.
    """
    sents = sent_tokenize(text)
    if not sents:
        return [Chunk(story_id, 0, text, 0, len(text))]

    # Rough token estimate by whitespace
    def est_tokens(s: str) -> int:
        return max(1, len(s.split()))

    chunks: List[Chunk] = []
    cur: List[str] = []
    cur_tokens = 0
    start_idx = 0
    sent_i = 0
    chunk_id = 0
    while sent_i < len(sents):
        s = sents[sent_i]
        t = est_tokens(s)
        if cur and cur_tokens + t > target_tokens:
            chunk_text = " ".join(cur)
            # Compute char spans approximately (not exact to original indices)
            chunks.append(Chunk(story_id, chunk_id, chunk_text, 0, len(chunk_text)))
            chunk_id += 1
            # Overlap last k sentences
            cur = sents[max(0, sent_i - overlap_sentences + 1): sent_i + 1]
            cur_tokens = sum(est_tokens(x) for x in cur)
        else:
            cur.append(s)
            cur_tokens += t
            sent_i += 1
    if cur:
        chunk_text = " ".join(cur)
        chunks.append(Chunk(story_id, chunk_id, chunk_text, 0, len(chunk_text)))
    return chunks


def extract_claims(backstory: str) -> List[str]:
    """Lightweight claim extraction: split by sentences and keep nontrivial lines.
    In a real setup, use SRL/IE; here we keep it deterministic and simple.
    """
    lines = [l.strip() for l in re.split(r'[\n\.;]+', backstory) if l.strip()]
    # Filter very short lines
    claims = [l for l in lines if len(l.split()) >= 4]
    return claims[:10]  # Reduced from 20 to speed up


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


# ---- Enhancements: temporal normalization and alias lexicons ----

_NICKNAMES = {
    "alexander": ["alex", "xander"],
    "elizabeth": ["liz", "beth", "lizzy", "eliza"],
    "william": ["will", "bill", "billy", "liam"],
    "robert": ["rob", "bob", "bobby"],
    "margaret": ["maggie", "meg", "peggy"],
    "katherine": ["kate", "katie", "kat"],
    "john": ["jack"],
    "james": ["jim", "jimmy"],
}


def generate_aliases(name: str) -> List[str]:
    """Generate simple aliases: lowercase, first/last names, nicknames for first name."""
    if not name:
        return []
    name = re.sub(r"[^a-zA-Z\s-]", "", name).strip().lower()
    parts = [p for p in re.split(r"[\s-]+", name) if p]
    aliases = set([name])
    if parts:
        first = parts[0]
        aliases.add(first)
        if len(parts) > 1:
            aliases.add(parts[-1])
        if first in _NICKNAMES:
            aliases.update(_NICKNAMES[first])
    return list(aliases)


def extract_years_ages(text: str) -> Dict[str, List[int]]:
    """Extract years (1500-2099) and ages (e.g., 'age 15', '15 years old')."""
    t = text.lower()
    years = [int(y) for y in re.findall(r"\b(1[5-9]\d{2}|20\d{2})\b", t)]
    ages = [int(a) for a in re.findall(r"\bage\s*(\d{1,3})\b", t)]
    ages += [int(a) for a in re.findall(r"\b(\d{1,3})\s*years?\s*old\b", t)]
    return {"years": years, "ages": ages}
