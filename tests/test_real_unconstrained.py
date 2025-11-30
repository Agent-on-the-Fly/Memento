#!/usr/bin/env python3
"""
Test: Real Data (Unconstrained)
Capacity: 5000
Expected: 0.5% reduction, +0.6% efficiency

This shows Fix 1 & 2 effect without Fix 3 (pruning doesn't trigger).
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "memory"))

from dotenv import load_dotenv
load_dotenv(REPO_ROOT / ".env")

import json
import numpy as np

try:
    from sentence_transformers import SentenceTransformer
    EMBEDDER = SentenceTransformer('all-MiniLM-L6-v2')
except ImportError:
    print("ERROR: pip install sentence-transformers")
    sys.exit(1)

from memory_manager import MemoryManager


def main():
    memory_path = REPO_ROOT / "memory" / "memory.jsonl"
    test_path = REPO_ROOT / "memory" / "test_unconstrained.jsonl"
    
    if test_path.exists():
        test_path.unlink()
    
    cases = []
    with open(memory_path, 'r') as f:
        for line in f:
            if line.strip():
                cases.append(json.loads(line))
    
    print("="*60)
    print("TEST: Real Data (Unconstrained)")
    print("="*60)
    print(f"Capacity: 5000")
    print(f"Cases: {len(cases)}")
    
    mm = MemoryManager(str(test_path), max_capacity=5000)
    
    print("\nProcessing...")
    for i, case in enumerate(cases):
        query = case.get('case', '')
        plan = case.get('plan', '{}')
        label = case.get('case_label', 'unknown')
        reward = 1.0 if label == 'positive' else 0.0
        emb = EMBEDDER.encode(query)
        mm.add_case(query, emb, plan, reward, label, i)
    
    stats = mm.get_stats()
    reduction = ((len(cases) - stats['total_cases']) / len(cases)) * 100
    baseline_eff = 66.6 / (len(cases) / 1000)
    improved_eff = 66.6 / (stats['total_cases'] / 1000)
    improvement = ((improved_eff - baseline_eff) / baseline_eff) * 100
    
    print(f"\n{'='*60}")
    print("RESULTS")
    print("="*60)
    print(f"Original: {len(cases)} cases")
    print(f"Stored: {stats['total_cases']} cases")
    print(f"Duplicates rejected: {stats['duplicates_rejected']}")
    print(f"Invalid negatives: {stats['invalid_negatives_rejected']}")
    print(f"Pruned: {stats['cases_pruned']}")
    print(f"\nReduction: {reduction:.1f}%")
    print(f"Efficiency: {baseline_eff:.1f} -> {improved_eff:.1f} ({improvement:+.1f}%)")
    print("="*60)
    
    if test_path.exists():
        test_path.unlink()


if __name__ == "__main__":
    main()

