#!/usr/bin/env python3

import os
import csv
from pathway_pipeline import build_and_run_ingestion
from utils import load_ingested_jsonl
from retrieval import HybridRetriever

def test_retrieval():
    print("Setting up...")
    build_and_run_ingestion('data/novels', 'data/train.csv', '.cache/test')
    story_texts = load_ingested_jsonl('.cache/test')
    
    print("Testing retrieval...")
    try:
        retriever = HybridRetriever()
        print("✓ HybridRetriever created")
        
        # Test with first story
        sid = "In search of the castaways"
        print(f"Building index for: {sid}")
        
        idx = retriever.build_index(sid, story_texts[sid], "Thalcave")
        print("✓ Index built successfully")
        
        # Test retrieval
        query = "Thalcave's father was a tribal guide"
        results = retriever.retrieve(sid, idx, query, top_k=3)
        print(f"✓ Retrieved {len(results)} results")
        for i, (text, score) in enumerate(results):
            print(f"  {i+1}: score={score:.3f}, text={text[:100]}...")
            
    except Exception as e:
        print(f"✗ Retrieval failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_retrieval()
