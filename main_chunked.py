#!/usr/bin/env python3

import os
import csv
from typing import List, Tuple, Dict
from pathway_pipeline import build_and_run_ingestion
from utils import load_ingested_jsonl, extract_claims, ensure_dir
from retrieval import HybridRetriever
from reasoning import NLIRater
from classifier import aggregate_evidence

def run_chunked(novels_dir: str, backstories_csv: str, metadata_csv: str, out_csv: str, tmp_dir: str, use_openai: bool = False, chunk_size: int = 200000) -> None:
    """
    Divide-and-conquer approach: split novels into smaller chunks for faster processing
    """
    ensure_dir(tmp_dir)
    ingestion_dir = os.path.join(tmp_dir, "ingestion")
    
    # Step 1: Ingest novels
    build_and_run_ingestion(novels_dir, metadata_csv, ingestion_dir)
    story_texts = load_ingested_jsonl(ingestion_dir)
    
    # Step 2: Create book name mapping
    book_name_to_id = {}
    for sid in story_texts.keys():
        book_name_to_id[sid.lower()] = sid
    
    # Step 3: Load backstories
    backstories = []
    with open(backstories_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            book_name = row["book_name"].strip()
            sid = book_name_to_id.get(book_name.lower(), "")
            cname = row.get("char", "")
            bs = row["content"]
            if sid and sid in story_texts:
                backstories.append((sid, cname, bs))
    
    # Step 4: Process each story with chunking
    nli = NLIRater(use_openai=use_openai)
    retriever = HybridRetriever()
    results = []
    
    for sid, cname, bs in backstories:
        print(f"Processing {sid} - {cname}")
        
        # Split novel into smaller chunks for faster processing
        full_text = story_texts[sid]
        text_chunks = split_text_for_processing(full_text, chunk_size)
        
        all_claim_scores = []
        claims = extract_claims(bs)
        
        for chunk_idx, text_chunk in enumerate(text_chunks):
            print(f"  Processing chunk {chunk_idx + 1}/{len(text_chunks)} ({len(text_chunk)} chars)")
            
            # Build index for this chunk only
            chunk_id = f"{sid}_chunk_{chunk_idx}"
            idx = retriever.build_index(chunk_id, text_chunk, cname)
            
            # Process claims against this chunk
            chunk_claim_scores = []
            for claim in claims:
                passages = retriever.retrieve(idx, claim, top_k=2)  # Fewer passages per chunk
                evidences = [p[0].text for p in passages]
                scores = nli.compare(claim, evidences)
                chunk_claim_scores.append(scores)
            
            all_claim_scores.extend(chunk_claim_scores)
        
        # Aggregate across all chunks
        pred, rationale = aggregate_evidence(all_claim_scores)
        results.append((sid, pred, rationale))
    
    # Step 5: Write results
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["story_id", "prediction", "rationale"])
        for sid, pred, rat in results:
            writer.writerow([sid, pred, rat])

def split_text_for_processing(text: str, chunk_size: int) -> List[str]:
    """Split text into roughly equal chunks for parallel processing"""
    if len(text) <= chunk_size:
        return [text]
    
    chunks = []
    # Split by paragraphs to maintain coherence
    paragraphs = text.split('\n\n')
    current_chunk = ""
    
    for para in paragraphs:
        if len(current_chunk) + len(para) <= chunk_size:
            current_chunk += para + "\n\n"
        else:
            if current_chunk:
                chunks.append(current_chunk.strip())
            current_chunk = para + "\n\n"
    
    if current_chunk:
        chunks.append(current_chunk.strip())
    
    return chunks

if __name__ == "__main__":
    run_chunked(
        novels_dir="data/novels",
        backstories_csv="data/train.csv", 
        metadata_csv="data/train.csv",
        out_csv="results_chunked.csv",
        tmp_dir=".cache",
        chunk_size=200000  # 200K characters per chunk
    )
