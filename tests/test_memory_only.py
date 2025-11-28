#!/usr/bin/env python3
"""
Test MemoryManager - Simulates agent behavior to test memory efficiency improvements.

This is a SIMULATION test. It proves the MECHANISM works but does not prove
actual accuracy improvements. Real accuracy testing requires running the full
agent on the DeepResearcher dataset with MCP servers.

What this test validates:
- Fix 1 (Deduplication): Similar queries are rejected
- Fix 2 (Negative Validation): Malformed/garbage negatives are rejected

What this test does NOT prove:
- Actual F1 score changes on real data
- Real efficiency improvements (simulated only)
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


def create_valid_plan(query: str) -> str:
    """Create a properly structured plan JSON"""
    return json.dumps({
        "plan": [
            {"id": 1, "description": f"Search for: {query}"},
            {"id": 2, "description": "Analyze results"},
            {"id": 3, "description": "Summarize findings"}
        ]
    })


def create_invalid_plan() -> str:
    """Create an invalid/malformed plan (for testing negative validation)"""
    invalid_plans = [
        "",  # Empty
        "not json",  # Not JSON
        "{}",  # Missing plan key
        '{"plan": []}',  # Empty plan list
        '{"plan": [{"id": 1}]}',  # No description
    ]
    return np.random.choice(invalid_plans)


def simulate_agent_run(num_queries=100):
    """
    Simulate agent processing queries with both valid and invalid cases.
    
    This tests:
    - Fix 1: Duplicate rejection via embedding similarity
    - Fix 2: Invalid negative rejection via structural/semantic checks
    """
    
    print("\n" + "="*70)
    print("MEMORY EFFICIENCY TEST - Simulation")
    print("="*70)
    print("\nNOTE: This is a simulation. Results show mechanism works,")
    print("      not actual accuracy improvements on real data.")
    print(f"\nSimulating {num_queries} queries...")
    
    # Initialize MemoryManager
    memory_path = REPO_ROOT / "memory" / "memory_test.jsonl"
    if memory_path.exists():
        memory_path.unlink()
    
    mm = MemoryManager(str(memory_path), max_capacity=2000)
    
    # Track what was submitted vs accepted
    submitted_positives = 0
    submitted_negatives = 0
    submitted_invalid_negatives = 0  # Intentionally invalid
    
    embeddings = []
    
    # Base queries for generating similar ones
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
    
    print("\nProgress:")
    
    for i in range(num_queries):
        # Determine query type
        if i < len(base_queries):
            # First 10: unique base queries
            query = base_queries[i]
            emb = np.random.randn(768)
            is_duplicate = False
        elif i < num_queries * 0.2:
            # 20%: near-duplicates (test Fix 1)
            base_idx = i % len(base_queries)
            query = base_queries[base_idx] + f" variation {i}"
            if base_idx < len(embeddings):
                emb = embeddings[base_idx] + np.random.randn(768) * 0.05
            else:
                emb = np.random.randn(768)
            is_duplicate = True
        else:
            # 80%: unique queries
            query = f"Unique research question number {i}"
            emb = np.random.randn(768)
            is_duplicate = False
        
        # Determine success/failure (affects label)
        # 70% success rate for unique, 50% for duplicates
        success_rate = 0.5 if is_duplicate else 0.7
        is_success = np.random.rand() < success_rate
        
        # Create plan - some negatives get invalid plans (test Fix 2)
        if not is_success and np.random.rand() < 0.3:
            # 30% of negatives are malformed (test Fix 2)
            plan = create_invalid_plan()
            submitted_invalid_negatives += 1
        else:
            plan = create_valid_plan(query)
        
        reward = 1.0 if is_success else 0.0
        label = "positive" if is_success else "negative"
        
        if is_success:
            submitted_positives += 1
        else:
            submitted_negatives += 1
        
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
            embeddings.append(emb)
        
        # Progress every 20 queries
        if (i + 1) % 20 == 0:
            stats = mm.get_stats()
            print(f"   [{i+1:3d}/{num_queries}] "
                  f"Cases: {stats['total_cases']} | "
                  f"Dup rejected: {stats['duplicates_rejected']} | "
                  f"Invalid neg rejected: {stats['invalid_negatives_rejected']}")
    
    # Final statistics
    print("\n" + "="*70)
    print("RESULTS")
    print("="*70)
    
    stats = mm.get_stats()
    
    print("\n[Memory Contents]")
    print(f"   Total cases stored: {stats['total_cases']}")
    print(f"   - Positive cases: {stats['positive_cases']}")
    print(f"   - Negative cases: {stats['negative_cases']}")
    
    print("\n[Fix 1: Deduplication]")
    print(f"   Duplicates rejected: {stats['duplicates_rejected']}")
    dedup_rate = (stats['duplicates_rejected'] / num_queries) * 100 if num_queries > 0 else 0
    print(f"   Deduplication rate: {dedup_rate:.1f}%")
    
    print("\n[Fix 2: Negative Validation]")
    print(f"   Invalid negatives submitted: {submitted_invalid_negatives}")
    print(f"   Invalid negatives rejected: {stats['invalid_negatives_rejected']}")
    if submitted_invalid_negatives > 0:
        rejection_rate = (stats['invalid_negatives_rejected'] / submitted_invalid_negatives) * 100
        print(f"   Rejection rate: {rejection_rate:.1f}%")
    
    print("\n[Overall Impact]")
    total_rejected = stats['duplicates_rejected'] + stats['invalid_negatives_rejected']
    total_submitted = num_queries
    total_stored = stats['total_cases']
    
    print(f"   Submitted: {total_submitted}")
    print(f"   Rejected: {total_rejected} ({total_rejected/total_submitted*100:.1f}%)")
    print(f"   Stored: {total_stored} ({total_stored/total_submitted*100:.1f}%)")
    
    memory_reduction = ((total_submitted - total_stored) / total_submitted) * 100
    print(f"   Memory reduction: {memory_reduction:.1f}%")
    
    # Simulated efficiency (CLEARLY MARKED AS SIMULATION)
    print("\n[Simulated Efficiency - NOT REAL ACCURACY]")
    print("   (Assumes F1 stays constant at 66.6% from paper)")
    baseline_memory = total_submitted
    improved_memory = total_stored
    baseline_f1 = 66.6
    
    if improved_memory > 0:
        baseline_eff = baseline_f1 / (baseline_memory / 1000)
        improved_eff = baseline_f1 / (improved_memory / 1000)
        eff_improvement = ((improved_eff - baseline_eff) / baseline_eff) * 100
        
        print(f"   Baseline: {baseline_memory} cases -> Eff: {baseline_eff:.1f}")
        print(f"   Improved: {improved_memory} cases -> Eff: {improved_eff:.1f}")
        print(f"   Simulated improvement: {eff_improvement:+.1f}%")
    
    print("\n" + "="*70)
    print("IMPORTANT: These results are from SIMULATION with synthetic data.")
    print("To prove real accuracy improvement, run the full agent on")
    print("DeepResearcher dataset with MCP servers enabled.")
    print("="*70 + "\n")
    
    # Cleanup
    if memory_path.exists():
        memory_path.unlink()
        print("Cleaned up test memory file.\n")
    
    return stats


if __name__ == "__main__":
    simulate_agent_run(num_queries=100)

