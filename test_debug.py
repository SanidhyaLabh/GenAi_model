#!/usr/bin/env python3

import os
import csv
import json
from pathway_pipeline import build_and_run_ingestion
from utils import load_ingested_jsonl

def test_step_by_step():
    print("Step 1: Testing ingestion...")
    try:
        build_and_run_ingestion('data/novels', 'data/train.csv', '.cache/test')
        print("✓ Ingestion completed")
    except Exception as e:
        print(f"✗ Ingestion failed: {e}")
        return
    
    print("\nStep 2: Loading ingested data...")
    try:
        story_texts = load_ingested_jsonl('.cache/test')
        print(f"✓ Loaded {len(story_texts)} stories")
        for sid in story_texts.keys():
            print(f"  - {sid}: {len(story_texts[sid])} chars")
    except Exception as e:
        print(f"✗ Loading failed: {e}")
        return
    
    print("\nStep 3: Reading CSV...")
    try:
        backstories = []
        with open('data/train.csv', 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for i, row in enumerate(reader):
                if i >= 3:  # Just test first 3 rows
                    break
                print(f"  Row {i}: {row['book_name']} -> {row['char']}")
                backstories.append((row['book_name'], row['char'], row['content']))
        print(f"✓ Read {len(backstories)} backstories")
    except Exception as e:
        print(f"✗ CSV reading failed: {e}")
        return
    
    print("\n✓ All basic steps work!")

if __name__ == "__main__":
    test_step_by_step()
