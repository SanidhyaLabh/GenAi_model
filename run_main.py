#!/usr/bin/env python3

import sys
import os
sys.path.insert(0, '.')

from main import run

print("Running main function...")
try:
    run('data/novels', 'data/train.csv', 'data/train.csv', 'results.csv', '.cache', False)
    print("✓ Completed successfully!")
    
    # Check results
    if os.path.exists('results.csv'):
        with open('results.csv', 'r') as f:
            content = f.read()
            print(f"Results file size: {len(content)} chars")
            print("First few lines:")
            print(content[:200])
    
except Exception as e:
    print(f"✗ Failed: {e}")
    import traceback
    traceback.print_exc()
