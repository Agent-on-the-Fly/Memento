#!/usr/bin/env python3
"""
Test MemoryManager without running full agent (no MCP servers needed)
This simulates adding cases and checks if deduplication works
"""

import sys
import os
from pathlib import Path

# Setup paths
REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "memory"))
sys.path.insert(0, str(REPO_ROOT / "client"))

# Load environment
from dotenv import load_dotenv
load_dotenv(REPO_ROOT / ".env")

import numpy as np
import json
from memory_manager import MemoryManager

def simulate_agent_run(num_queries=100):
    """Simulate agent processing queries and adding to memory"""
    
    print("\n" + "="*70)
    print("MEMORY EFFICIENCY TEST - Simulated Agent Run")
    print("="*70)
    print(f"\nSimulating {num_queries} queries...")
    print("This tests deduplication without running the full agent\n")
    
    # Initialize MemoryManager
    memory_path = REPO_ROOT / "memory" / "memory_test.jsonl"
    if memory_path.exists():
        memory_path.unlink()  # Start fresh
    
    mm = MemoryManager(str(memory_path), max_capacity=2000)
    
    # Simulate queries (some similar, some unique)
    embeddings = []
    queries = []
    
    # Generate base queries
    base_queries = [
        "What is the capital of France?",
        "How does photosynthesis work?",
        "Explain quantum computing",
        "What is machine learning?",
        "How to train neural networks?",
        "What is deep learning?",
        "Explain reinforcement learning",
        "What is natural language processing?",
        "How does computer vision work?",
        "What is data science?",
    ]
    
    print("STATS Progress:")
    duplicates_rejected = 0
    cases_added = 0
    
    for i in range(num_queries):
        # Create query (some duplicates)
        if i < len(base_queries):
            query = base_queries[i]
            # Create unique embedding
            emb = np.random.randn(768)
        elif i < num_queries * 0.3:  # 30% near-duplicates
            query = base_queries[i % len(base_queries)] + " (variation)"
            # Similar embedding to original
            base_idx = i % len(base_queries)
            if base_idx < len(embeddings):
                emb = embeddings[base_idx] + np.random.randn(768) * 0.05
            else:
                emb = np.random.randn(768)
        else:  # 70% unique
            query = f"Unique query {i}"
            emb = np.random.randn(768)
        
        # Simulate plan
        plan = json.dumps({
            "plan": [
                {"id": 1, "description": f"Search for information about: {query}"},
                {"id": 2, "description": "Summarize findings"}
            ]
        })
        
        # Simulate reward (80% success rate)
        reward = 1.0 if np.random.rand() > 0.2 else 0.0
        label = "positive" if reward > 0.5 else "negative"
        
        # Try to add
        added = mm.add_case(
            query=query,
            query_embedding=emb,
            plan=plan,
            reward=reward,
            case_label=label,
            iteration=i
        )
        
        if added:
            cases_added += 1
            embeddings.append(emb)
            queries.append(query)
        else:
            duplicates_rejected += 1
        
        # Progress indicator
        if (i + 1) % 10 == 0:
            print(f"   Processed {i+1}/{num_queries} queries "
                  f"(Added: {cases_added}, Rejected: {duplicates_rejected})")
    
    # Final statistics
    print("\n" + "="*70)
    print("RESULTS")
    print("="*70)
    
    stats = mm.get_stats()
    print(f"\nSTATS Memory Statistics:")
    print(f"   Total cases in memory: {stats['total_cases']}")
    print(f"   Positive cases: {stats['positive_cases']}")
    print(f"   Negative cases: {stats['negative_cases']}")
    print(f"   Dedup threshold: {stats['dedup_threshold']:.3f}")
    print(f"   Similarity samples: {stats['similarity_samples']}")
    
    print(f"\nRESULTS Deduplication Impact:")
    print(f"   Queries processed: {num_queries}")
    print(f"   Cases added: {cases_added}")
    print(f"   Duplicates rejected: {duplicates_rejected}")
    
    dedup_rate = (duplicates_rejected / num_queries) * 100
    memory_reduction = (duplicates_rejected / num_queries) * 100
    
    print(f"   Deduplication rate: {dedup_rate:.1f}%")
    print(f"   Memory reduction: {memory_reduction:.1f}%")
    
    # Efficiency calculation (simulated)
    # Assume F1 score stays constant at 66.6 (from paper)
    baseline_f1 = 66.6
    baseline_memory = num_queries  # Without dedup
    improved_memory = cases_added  # With dedup
    
    baseline_efficiency = baseline_f1 / (baseline_memory / 1000)
    improved_efficiency = baseline_f1 / (improved_memory / 1000)
    efficiency_improvement = ((improved_efficiency - baseline_efficiency) / baseline_efficiency) * 100
    
    print(f"\nTARGET Efficiency Analysis (Simulated):")
    print(f"   Baseline: {baseline_memory} cases → Efficiency: {baseline_efficiency:.1f}")
    print(f"   Improved: {improved_memory} cases → Efficiency: {improved_efficiency:.1f}")
    print(f"   Improvement: {efficiency_improvement:+.1f}%")
    
    if efficiency_improvement >= 30:
        print(f"\n   DONE TARGET ACHIEVED! (+{efficiency_improvement:.1f}% >= +30%)")
    else:
        print(f"\n   WARNING  Need more: {30 - efficiency_improvement:.1f}% to reach +30% target")
        print(f"   NOTE Recommendation: Implement Fix 2 & 3 for better results")
    
    print("\n" + "="*70 + "\n")
    
    # Cleanup
    if memory_path.exists():
        memory_path.unlink()
        print("CLEANUP Cleaned up test memory file\n")

if __name__ == "__main__":
    simulate_agent_run(num_queries=100)

