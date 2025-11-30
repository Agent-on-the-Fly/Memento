#!/usr/bin/env python3
"""
Test: Does pruning maintain retrieval quality?

Compares retrieval quality between:
- Full memory (1278 cases)
- Pruned memory (~670 cases after max_capacity=800 + dedup)

This validates whether pruning keeps the RIGHT cases.
Expected: Pruning should preferentially keep positive cases (higher utility).
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "memory"))

from dotenv import load_dotenv
load_dotenv(REPO_ROOT / ".env")

import json
import numpy as np
from collections import defaultdict

try:
    from sentence_transformers import SentenceTransformer
    EMBEDDER = SentenceTransformer('all-MiniLM-L6-v2')
except ImportError:
    print("ERROR: pip install sentence-transformers")
    sys.exit(1)

from memory_manager import MemoryManager


def load_cases_with_embeddings():
    """Load all cases and compute embeddings"""
    memory_path = REPO_ROOT / "memory" / "memory.jsonl"
    cases = []
    
    with open(memory_path, 'r') as f:
        for line in f:
            if line.strip():
                cases.append(json.loads(line))
    
    print(f"Computing embeddings for {len(cases)} cases...")
    queries = [c['case'] for c in cases]
    embeddings = EMBEDDER.encode(queries, show_progress_bar=True)
    
    for i, case in enumerate(cases):
        case['embedding'] = embeddings[i]
    
    return cases


def create_pruned_memory(cases, max_capacity):
    """Create a pruned memory using MemoryManager"""
    test_path = REPO_ROOT / "memory" / "test_pruning.jsonl"
    if test_path.exists():
        test_path.unlink()
    
    mm = MemoryManager(str(test_path), max_capacity=max_capacity)
    
    for i, case in enumerate(cases):
        query = case.get('case', '')
        plan = case.get('plan', '{}')
        label = case.get('case_label', 'unknown')
        reward = 1.0 if label == 'positive' else 0.0
        emb = case['embedding']
        
        # Simulate some retrievals for utility scoring
        if len(mm.cases) > 1 and np.random.rand() < 0.3:
            idx = np.random.randint(0, len(mm.cases) - 1)
            mm.update_utility(idx, retrieved=True, current_iteration=i)
        
        mm.add_case(query, emb, plan, reward, label, i)
    
    if test_path.exists():
        test_path.unlink()
    
    return mm.cases


def retrieve_top_k(query_emb, memory, k=3):
    """Retrieve top-k similar cases"""
    similarities = []
    for case in memory:
        emb = case['embedding']
        sim = np.dot(query_emb, emb) / (np.linalg.norm(query_emb) * np.linalg.norm(emb))
        similarities.append((sim, case))
    
    similarities.sort(key=lambda x: x[0], reverse=True)
    return similarities[:k]


def main():
    # Load test queries (use a subset for speed)
    data_path = REPO_ROOT / "data" / "deepresearcher.jsonl"
    test_queries = []
    
    with open(data_path, 'r') as f:
        for i, line in enumerate(f):
            if i >= 100:  # 100 test queries
                break
            data = json.loads(line)
            test_queries.append(data['question'])
    
    print(f"Test queries: {len(test_queries)}")
    
    # Compute query embeddings
    print("Computing query embeddings...")
    query_embeddings = EMBEDDER.encode(test_queries, show_progress_bar=True)
    
    # Load full memory
    all_cases = load_cases_with_embeddings()
    
    # Create pruned memory
    print("\nCreating pruned memory (800 capacity)...")
    pruned_cases = create_pruned_memory(all_cases, max_capacity=800)
    
    print(f"\nFull memory: {len(all_cases)} cases")
    print(f"Pruned memory: {len(pruned_cases)} cases")
    print(f"Reduction: {(1 - len(pruned_cases)/len(all_cases))*100:.1f}%")
    
    # Compare retrieval quality
    print("\n" + "="*60)
    print("RETRIEVAL QUALITY COMPARISON")
    print("="*60)
    
    full_positive_rate = 0
    pruned_positive_rate = 0
    overlap_count = 0
    
    for i, (query, q_emb) in enumerate(zip(test_queries, query_embeddings)):
        # Retrieve from full memory (uses 'case_label' from jsonl)
        full_results = retrieve_top_k(q_emb, all_cases, k=3)
        full_positives = sum(1 for _, c in full_results if c.get('case_label') == 'positive')
        full_positive_rate += full_positives / 3
        
        # Retrieve from pruned memory (uses 'label' from MemoryManager)
        pruned_results = retrieve_top_k(q_emb, pruned_cases, k=3)
        pruned_positives = sum(1 for _, c in pruned_results if c.get('label') == 'positive')
        pruned_positive_rate += pruned_positives / 3
        
        # Check overlap
        full_ids = set(c['case'][:50] for _, c in full_results)
        pruned_ids = set(c['case'][:50] for _, c in pruned_results)
        overlap = len(full_ids & pruned_ids)
        overlap_count += overlap / 3
    
    n = len(test_queries)
    full_positive_rate /= n
    pruned_positive_rate /= n
    overlap_count /= n
    
    print(f"\nPositive case retrieval rate:")
    print(f"  Full memory:   {full_positive_rate*100:.1f}%")
    print(f"  Pruned memory: {pruned_positive_rate*100:.1f}%")
    print(f"  Difference:    {(pruned_positive_rate - full_positive_rate)*100:+.1f}%")
    
    print(f"\nRetrieval overlap: {overlap_count*100:.1f}%")
    print(f"  (How often same cases are retrieved)")
    
    # Label distribution (different keys: 'case_label' in jsonl, 'label' in MemoryManager)
    full_positives = sum(1 for c in all_cases if c.get('case_label') == 'positive')
    pruned_positives = sum(1 for c in pruned_cases if c.get('label') == 'positive')
    
    print(f"\nLabel distribution:")
    print(f"  Full:   {full_positives}/{len(all_cases)} positive ({full_positives/len(all_cases)*100:.1f}%)")
    print(f"  Pruned: {pruned_positives}/{len(pruned_cases)} positive ({pruned_positives/len(pruned_cases)*100:.1f}%)")
    
    print("\n" + "="*60)
    print("CONCLUSION")
    print("="*60)
    
    diff = pruned_positive_rate - full_positive_rate
    if diff > 0:
        print(f"Pruning IMPROVES positive retrieval by {diff*100:.1f}%")
        print("Pruning preferentially keeps positive (successful) cases.")
        print("This validates the memory reduction claim.")
    elif abs(diff) < 0.05:
        print("Pruning MAINTAINS retrieval quality (< 5% difference)")
    else:
        print(f"Pruning DECREASES positive retrieval by {abs(diff)*100:.1f}%")
        print("Further investigation needed.")
    
    print("="*60)


if __name__ == "__main__":
    main()

