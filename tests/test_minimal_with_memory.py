#!/usr/bin/env python3
"""
Minimal Agent Test WITH Memory Retrieval

Compares:
- Baseline: Just LLM answering questions
- With Memory: LLM + retrieved similar cases from memory

This shows if memory retrieval helps F1.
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
import numpy as np
from openai import AsyncOpenAI

try:
    from sentence_transformers import SentenceTransformer
    EMBEDDER = SentenceTransformer('all-MiniLM-L6-v2')
except ImportError:
    print("ERROR: pip install sentence-transformers")
    sys.exit(1)

# Check OpenAI key
OPENAI_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_KEY:
    print("ERROR: OPENAI_API_KEY not set in .env")
    sys.exit(1)

client = AsyncOpenAI(api_key=OPENAI_KEY)


def load_memory():
    """Load memory cases with embeddings"""
    memory_path = REPO_ROOT / "memory" / "memory.jsonl"
    cases = []
    
    with open(memory_path, 'r') as f:
        for line in f:
            if line.strip():
                case = json.loads(line)
                cases.append(case)
    
    # Compute embeddings
    print(f"Loading {len(cases)} memory cases...")
    queries = [c['case'] for c in cases]
    embeddings = EMBEDDER.encode(queries, show_progress_bar=True)
    
    for i, case in enumerate(cases):
        case['embedding'] = embeddings[i]
    
    return cases


def retrieve_similar(query: str, memory: list, top_k: int = 3) -> list:
    """Retrieve top-k similar cases from memory"""
    query_emb = EMBEDDER.encode(query)
    
    similarities = []
    for case in memory:
        sim = np.dot(query_emb, case['embedding']) / (
            np.linalg.norm(query_emb) * np.linalg.norm(case['embedding'])
        )
        similarities.append((sim, case))
    
    similarities.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in similarities[:top_k]]


async def qa_with_memory(question: str, similar_cases: list) -> str:
    """QA with memory context"""
    
    # Build context from similar cases
    context_parts = []
    for i, case in enumerate(similar_cases):
        label = case.get('case_label', 'unknown')
        plan = case.get('plan', '')
        try:
            plan_obj = json.loads(plan) if isinstance(plan, str) else plan
            steps = plan_obj.get('plan', [])
            step_desc = "; ".join([s.get('description', '') for s in steps[:2]])
        except:
            step_desc = "N/A"
        
        context_parts.append(f"Similar Q{i+1}: {case['case'][:100]}")
        context_parts.append(f"  Approach: {step_desc[:100]}")
        context_parts.append(f"  Result: {label}")
    
    context = "\n".join(context_parts)
    
    system = """You are a helpful assistant. You have access to similar past questions and their outcomes.
Use this context to inform your answer, but answer the NEW question directly.
Give ONLY the answer, no explanation."""
    
    user = f"""Here are similar questions I've handled before:

{context}

Now answer this NEW question:
{question}

Answer:"""
    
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


async def qa_baseline(question: str) -> str:
    """QA without memory (baseline)"""
    
    system = """You are a helpful assistant. Answer the question concisely.
If you don't know, say "I don't know".
Give ONLY the answer, no explanation."""
    
    try:
        response = await client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": question}
            ],
            max_tokens=100,
            temperature=0
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"ERROR: {e}"


def normalize_answer(answer: str) -> str:
    return answer.lower().strip().rstrip('.').strip()


def check_answer(pred: str, ground_truth) -> bool:
    pred_norm = normalize_answer(pred)
    
    if isinstance(ground_truth, list):
        for gt in ground_truth:
            if normalize_answer(str(gt)) in pred_norm or pred_norm in normalize_answer(str(gt)):
                return True
        return False
    else:
        gt_norm = normalize_answer(str(ground_truth))
        return gt_norm in pred_norm or pred_norm in gt_norm


async def run_comparison(num_queries: int = 20):
    """Compare baseline vs memory-augmented"""
    
    # Load memory
    memory = load_memory()
    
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
    
    print("\n" + "="*60)
    print(f"MEMORY RETRIEVAL COMPARISON ({num_queries} queries)")
    print("="*60)
    print(f"Memory cases: {len(memory)}")
    print(f"Questions: {len(questions)}")
    print()
    
    baseline_correct = 0
    memory_correct = 0
    total = 0
    
    for i, q in enumerate(questions):
        question = q['question']
        gt = q['ground_truth']
        
        # Get similar cases
        similar = retrieve_similar(question, memory, top_k=3)
        
        # Baseline answer
        baseline_ans = await qa_baseline(question)
        baseline_ok = check_answer(baseline_ans, gt) if gt else False
        if baseline_ok:
            baseline_correct += 1
        
        # Memory-augmented answer
        memory_ans = await qa_with_memory(question, similar)
        memory_ok = check_answer(memory_ans, gt) if gt else False
        if memory_ok:
            memory_correct += 1
        
        total += 1
        
        print(f"[{i+1}/{num_queries}]")
        print(f"  Q: {question[:50]}...")
        print(f"  Baseline: {'OK' if baseline_ok else 'X'} - {baseline_ans[:40]}...")
        print(f"  Memory:   {'OK' if memory_ok else 'X'} - {memory_ans[:40]}...")
        print()
    
    # Results
    baseline_f1 = (baseline_correct / total * 100) if total > 0 else 0
    memory_f1 = (memory_correct / total * 100) if total > 0 else 0
    improvement = memory_f1 - baseline_f1
    
    print("="*60)
    print("RESULTS")
    print("="*60)
    print(f"Baseline F1:       {baseline_f1:.1f}% ({baseline_correct}/{total})")
    print(f"Memory F1:         {memory_f1:.1f}% ({memory_correct}/{total})")
    print(f"Improvement:       {improvement:+.1f}%")
    print("="*60)
    
    return {
        'baseline_f1': baseline_f1,
        'memory_f1': memory_f1,
        'improvement': improvement
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--queries', type=int, default=20, help='Number of queries')
    args = parser.parse_args()
    
    asyncio.run(run_comparison(args.queries))

