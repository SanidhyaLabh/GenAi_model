import argparse
import os
import csv
from typing import Dict, List, Tuple

from pathway_pipeline import build_and_run_ingestion
from utils import load_ingested_jsonl, extract_claims, ensure_dir
from retrieval import HybridRetriever
from reasoning import NLIRater
from classifier import aggregate_evidence


def run(novels_dir: str, backstories_csv: str, metadata_csv: str, out_csv: str, tmp_dir: str, use_openai: bool, debug_dir: str = "") -> None:
    ensure_dir(tmp_dir)
    ingestion_dir = os.path.join(tmp_dir, "ingestion")

    
    build_and_run_ingestion(novels_dir, metadata_csv, ingestion_dir)

   
    story_texts: Dict[str, str] = load_ingested_jsonl(ingestion_dir)

    # Create mapping from book names to story IDs
    book_name_to_id = {}
    for sid in story_texts.keys():
        book_name_to_id[sid.lower()] = sid

# Step 3: Load backstories
    backstories: List[Tuple[str, str, str]] = []  # (story_id, character_name, backstory)
    with open(backstories_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Map book name to story ID
            book_name = row["book_name"].strip()
            sid = book_name_to_id.get(book_name.lower(), "")
            cname = row.get("char", "")
            bs = row["content"]
            if sid and sid in story_texts:
                backstories.append((sid, cname, bs))

    # 4) Build retrieval indices per story
    retriever = HybridRetriever()
    indices: Dict[str, Dict] = {}
    for sid, cname, _ in backstories:
        if sid not in indices:
            idx = retriever.build_index(sid, story_texts[sid], cname)
            indices[sid] = idx

    # 5) Reasoning model
    nli = NLIRater(use_openai=use_openai)

    # 6) Process each backstory
    results: List[Tuple[str, int, str]] = []
    for sid, cname, bs in backstories:
        claims = extract_claims(bs)
        claim_scores: List[List[Dict[str, float]]] = []
        debug_items: List[Dict] = []
        for cl in claims:
            passages = retriever.retrieve(indices[sid], cl, top_k=3)
            evidences = [p[0].text for p in passages]
            scores = nli.compare(cl, evidences)
            claim_scores.append(scores)
            if debug_dir:
                debug_items.append({
                    "claim": cl,
                    "retrieved": [
                        {
                            "chunk_id": p[0].chunk_id,
                            "score": p[1],
                            "passage": p[0].text,
                            "story_id": p[0].story_id,
                        } for p in passages
                    ],
                    "nli_scores": scores,
                })
        pred, rationale = aggregate_evidence(claim_scores)
        results.append((sid, pred, rationale))
        # write debug log per (story, character)
        if debug_dir:
            ensure_dir(debug_dir)
            import json
            dbg_path = os.path.join(debug_dir, f"{sid}__{cname or 'unknown'}.json")
            with open(dbg_path, "w", encoding="utf-8") as df:
                json.dump({
                    "story_id": sid,
                    "character_name": cname,
                    "claims": debug_items,
                    "prediction": pred,
                    "rationale": rationale,
                }, df, ensure_ascii=False, indent=2)

    # 7) Write results
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["story_id", "prediction", "rationale"])
        for sid, pred, rat in results:
            writer.writerow([sid, pred, rat])


def main():
    parser = argparse.ArgumentParser(description="KDSH 2026 Track A – Backstory Consistency Classifier")
    parser.add_argument("--novels_dir", required=True, help="Directory of .txt novels")
    parser.add_argument("--backstories_csv", required=True, help="CSV with story_id,character_name,backstory")
    parser.add_argument("--metadata_csv", default="", help="Optional CSV with story_id,character_name")
    parser.add_argument("--out_csv", default="results.csv", help="Output CSV path")
    parser.add_argument("--tmp_dir", default=".cache", help="Temporary working directory")
    parser.add_argument("--use_openai", action="store_true", help="Use OpenAI for comparison if API key present")
    parser.add_argument("--debug_dir", default="", help="Optional directory to write per-case debug JSON logs")
    args = parser.parse_args()

    run(
        novels_dir=args.novels_dir,
        backstories_csv=args.backstories_csv,
        metadata_csv=args.metadata_csv,
        out_csv=args.out_csv,
        tmp_dir=args.tmp_dir,
        use_openai=args.use_openai,
        debug_dir=args.debug_dir,
    )


if __name__ == "__main__":
    main()
