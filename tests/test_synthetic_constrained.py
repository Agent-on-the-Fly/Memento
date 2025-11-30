#!/usr/bin/env python3
"""
Test: Synthetic Data (Constrained)
Capacity: 50
Expected: 34% reduction, +51.5% efficiency

This shows all 3 fixes on synthetic data with intentional duplicates and bad negatives.
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "memory"))

from dotenv import load_dotenv
load_dotenv(REPO_ROOT / ".env")

import json
import numpy as np
from memory_manager import MemoryManager


def create_valid_plan(query):
    return json.dumps({
        "plan": [
            {"id": 1, "description": f"Search for: {query}"},
            {"id": 2, "description": "Analyze results"}
        ]
    })


def create_invalid_plan():
    invalid = ["", "{}", '{"plan": []}', '{"plan": [{"id": 1}]}']
    return np.random.choice(invalid)


def main():
    test_path = REPO_ROOT / "memory" / "test_synthetic.jsonl"
    if test_path.exists():
        test_path.unlink()
    
    num_queries = 100
    
    print("="*60)
    print("TEST: Synthetic Data (Constrained)")
    print("="*60)
    print(f"Capacity: 50")
    print(f"Queries: {num_queries}")
    
    mm = MemoryManager(str(test_path), max_capacity=50)
    
    base_queries = [
        "What is the capital of France?",
        "How does photosynthesis work?",
        "Explain machine learning",
        "What is deep learning?",
        "How to train neural networks?",
    ]
    
    embeddings = []
    
    print("\nProcessing...")
    for i in range(num_queries):
        # Generate query
        if i < len(base_queries):
            query = base_queries[i]
            emb = np.random.randn(384)
        elif i < num_queries * 0.2:
            # Near-duplicates
            base_idx = i % len(base_queries)
            query = base_queries[base_idx] + f" v{i}"
            emb = embeddings[base_idx] + np.random.randn(384) * 0.05 if base_idx < len(embeddings) else np.random.randn(384)
        else:
            query = f"Unique question {i}"
            emb = np.random.randn(384)
        
        # Success/failure
        is_success = np.random.rand() < 0.7
        label = "positive" if is_success else "negative"
        reward = 1.0 if is_success else 0.0
        
        # Plan (some negatives get invalid plans)
        if not is_success and np.random.rand() < 0.3:
            plan = create_invalid_plan()
        else:
            plan = create_valid_plan(query)
        
        # Simulate retrieval
        if len(mm.cases) > 1 and np.random.rand() < 0.3:
            idx = np.random.randint(0, len(mm.cases) - 1)
            mm.update_utility(idx, retrieved=True, current_iteration=i)
        
        added = mm.add_case(query, emb, plan, reward, label, i)
        if added:
            embeddings.append(emb)
    
    stats = mm.get_stats()
    reduction = ((num_queries - stats['total_cases']) / num_queries) * 100
    baseline_eff = 66.6 / (num_queries / 1000)
    improved_eff = 66.6 / (stats['total_cases'] / 1000)
    improvement = ((improved_eff - baseline_eff) / baseline_eff) * 100
    
    print(f"\n{'='*60}")
    print("RESULTS")
    print("="*60)
    print(f"Submitted: {num_queries}")
    print(f"Stored: {stats['total_cases']}")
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

