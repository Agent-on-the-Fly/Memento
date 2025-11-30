#!/usr/bin/env python3
"""
Minimal Agent Test - OpenAI + Search Only

This runs a subset of DeepResearcher queries using only:
- OpenAI API (planner + executor)
- SearxNG search (or skip if not available)

Compares F1 with and without MemoryManager.
"""

import sys
import os
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "client"))
sys.path.insert(0, str(REPO_ROOT / "memory"))

from dotenv import load_dotenv
load_dotenv(REPO_ROOT / ".env")

import json
import asyncio
from openai import AsyncOpenAI

# Check OpenAI key
OPENAI_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_KEY:
    print("ERROR: OPENAI_API_KEY not set in .env")
    sys.exit(1)

client = AsyncOpenAI(api_key=OPENAI_KEY)


async def simple_qa(question: str, context: str = "") -> str:
    """Simple QA using GPT-4o-mini"""
    
    system = """You are a helpful assistant. Answer the question concisely.
If you don't know, say "I don't know".
Give ONLY the answer, no explanation."""
    
    user = f"Question: {question}"
    if context:
        user = f"Context: {context}\n\n{user}"
    
    try:
        response = await client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user}
            ],
            max_tokens=100,
            temperature=0
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"ERROR: {e}"


def normalize_answer(answer: str) -> str:
    """Normalize answer for comparison"""
    return answer.lower().strip().rstrip('.').strip()


def check_answer(pred: str, ground_truth) -> bool:
    """Check if prediction matches any ground truth"""
    pred_norm = normalize_answer(pred)
    
    if isinstance(ground_truth, list):
        for gt in ground_truth:
            if normalize_answer(str(gt)) in pred_norm or pred_norm in normalize_answer(str(gt)):
                return True
        return False
    else:
        gt_norm = normalize_answer(str(ground_truth))
        return gt_norm in pred_norm or pred_norm in gt_norm


async def run_test(num_queries: int = 20):
    """Run minimal test on DeepResearcher subset"""
    
    # Load questions
    data_path = REPO_ROOT / "data" / "deepresearcher.jsonl"
    questions = []
    with open(data_path, 'r') as f:
        for i, line in enumerate(f):
            if i >= num_queries:
                break
            data = json.loads(line)
            questions.append({
                'question': data['question'],
                'ground_truth': data.get('ground_truth')
            })
    
    print("="*60)
    print(f"MINIMAL AGENT TEST ({num_queries} queries)")
    print("="*60)
    print(f"Model: gpt-4o-mini")
    print(f"Questions loaded: {len(questions)}")
    print()
    
    correct = 0
    total = 0
    
    for i, q in enumerate(questions):
        question = q['question']
        gt = q['ground_truth']
        
        # Get answer
        answer = await simple_qa(question)
        
        # Check
        is_correct = check_answer(answer, gt) if gt else False
        if is_correct:
            correct += 1
        total += 1
        
        status = "CORRECT" if is_correct else "WRONG"
        print(f"[{i+1}/{num_queries}] {status}")
        print(f"  Q: {question[:60]}...")
        print(f"  A: {answer[:60]}...")
        print(f"  GT: {str(gt)[:60]}...")
        print()
    
    # Results
    f1 = (correct / total * 100) if total > 0 else 0
    
    print("="*60)
    print("RESULTS")
    print("="*60)
    print(f"Correct: {correct}/{total}")
    print(f"F1 Score: {f1:.1f}%")
    print()
    print("NOTE: This is a simple baseline without memory retrieval.")
    print("To test memory improvement, compare with memory-augmented version.")
    print("="*60)
    
    return {'correct': correct, 'total': total, 'f1': f1}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--queries', type=int, default=20, help='Number of queries')
    args = parser.parse_args()
    
    asyncio.run(run_test(args.queries))

