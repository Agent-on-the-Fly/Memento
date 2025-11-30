#!/usr/bin/env python3
"""
Full Test: OpenAI + SearxNG + Memory

Compares F1 with search enabled:
- Baseline: LLM + Search (no memory)
- Memory: LLM + Search + Memory retrieval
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
import httpx
import numpy as np
from openai import AsyncOpenAI

try:
    from sentence_transformers import SentenceTransformer
    EMBEDDER = SentenceTransformer('all-MiniLM-L6-v2')
except ImportError:
    print("ERROR: pip install sentence-transformers")
    sys.exit(1)

# Config
SEARXNG_URL = os.getenv("SEARXNG_URL", "http://127.0.0.1:8080")
OPENAI_KEY = os.getenv("OPENAI_API_KEY")

if not OPENAI_KEY:
    print("ERROR: OPENAI_API_KEY not set")
    sys.exit(1)

client = AsyncOpenAI(api_key=OPENAI_KEY)


async def search_web(query: str, num_results: int = 5) -> str:
    """Search using SearxNG"""
    try:
        async with httpx.AsyncClient(timeout=30.0) as http:
            resp = await http.get(
                f"{SEARXNG_URL}/search",
                params={
                    "q": query,
                    "format": "json",
                    "categories": "general",
                    "language": "en"
                }
            )
            resp.raise_for_status()
            data = resp.json()
            
            results = data.get("results", [])[:num_results]
            if not results:
                return "No search results found."
            
            # Format results
            formatted = []
            for i, r in enumerate(results, 1):
                title = r.get("title", "")
                content = r.get("content", "")[:300]
                formatted.append(f"{i}. {title}\n   {content}")
            
            return "\n\n".join(formatted)
    except Exception as e:
        return f"Search error: {e}"


def load_memory():
    """Load memory cases with embeddings"""
    memory_path = REPO_ROOT / "memory" / "memory.jsonl"
    cases = []
    
    with open(memory_path, 'r') as f:
        for line in f:
            if line.strip():
                case = json.loads(line)
                cases.append(case)
    
    print(f"Loading {len(cases)} memory cases...")
    queries = [c['case'] for c in cases]
    embeddings = EMBEDDER.encode(queries, show_progress_bar=True)
    
    for i, case in enumerate(cases):
        case['embedding'] = embeddings[i]
    
    return cases


def retrieve_similar(query: str, memory: list, top_k: int = 3) -> list:
    """Retrieve top-k similar cases"""
    query_emb = EMBEDDER.encode(query)
    
    similarities = []
    for case in memory:
        sim = np.dot(query_emb, case['embedding']) / (
            np.linalg.norm(query_emb) * np.linalg.norm(case['embedding'])
        )
        similarities.append((sim, case))
    
    similarities.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in similarities[:top_k]]


async def qa_with_search(question: str, search_results: str) -> str:
    """QA with search results only"""
    
    system = """You are a helpful assistant. Use the search results to answer the question.
Give ONLY the answer, no explanation. Be concise."""
    
    user = f"""Search Results:
{search_results}

Question: {question}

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


async def qa_with_search_and_memory(question: str, search_results: str, similar_cases: list) -> str:
    """QA with search + memory"""
    
    # Build memory context
    memory_parts = []
    for i, case in enumerate(similar_cases):
        label = case.get('case_label', 'unknown')
        memory_parts.append(f"Past Q{i+1}: {case['case'][:80]}... -> {label}")
    memory_context = "\n".join(memory_parts)
    
    system = """You are a helpful assistant. Use search results AND past similar questions to answer.
Past questions show what worked (positive) or failed (negative) before.
Give ONLY the answer, no explanation. Be concise."""
    
    user = f"""Search Results:
{search_results}

Similar Past Questions:
{memory_context}

Question: {question}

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


async def run_test(num_queries: int = 50):
    """Run comparison with search enabled"""
    
    # Test SearxNG
    print("Testing SearxNG connection...")
    test_search = await search_web("test query")
    if "error" in test_search.lower():
        print(f"ERROR: SearxNG not working: {test_search}")
        print(f"Make sure SearxNG is running at {SEARXNG_URL}")
        sys.exit(1)
    print("SearxNG OK\n")
    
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
    
    print("=" * 60)
    print(f"SEARCH + MEMORY TEST ({num_queries} queries)")
    print("=" * 60)
    print(f"Model: gpt-4o-mini")
    print(f"Search: SearxNG @ {SEARXNG_URL}")
    print(f"Memory: {len(memory)} cases")
    print()
    
    baseline_correct = 0
    memory_correct = 0
    total = 0
    
    for i, q in enumerate(questions):
        question = q['question']
        gt = q['ground_truth']
        
        # Search
        search_results = await search_web(question)
        
        # Get similar cases
        similar = retrieve_similar(question, memory, top_k=3)
        
        # Baseline (search only)
        baseline_ans = await qa_with_search(question, search_results)
        baseline_ok = check_answer(baseline_ans, gt) if gt else False
        if baseline_ok:
            baseline_correct += 1
        
        # Memory (search + memory)
        memory_ans = await qa_with_search_and_memory(question, search_results, similar)
        memory_ok = check_answer(memory_ans, gt) if gt else False
        if memory_ok:
            memory_correct += 1
        
        total += 1
        
        print(f"[{i+1}/{num_queries}]")
        print(f"  Q: {question[:50]}...")
        print(f"  Search: {'OK' if baseline_ok else 'X'} - {baseline_ans[:40]}...")
        print(f"  +Memory: {'OK' if memory_ok else 'X'} - {memory_ans[:40]}...")
        print()
        
        # Small delay to avoid rate limits
        await asyncio.sleep(0.5)
    
    # Results
    baseline_f1 = (baseline_correct / total * 100) if total > 0 else 0
    memory_f1 = (memory_correct / total * 100) if total > 0 else 0
    improvement = memory_f1 - baseline_f1
    
    print("=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"Search Only F1:     {baseline_f1:.1f}% ({baseline_correct}/{total})")
    print(f"Search + Memory F1: {memory_f1:.1f}% ({memory_correct}/{total})")
    print(f"Improvement:        {improvement:+.1f}%")
    print("=" * 60)
    
    return {
        'baseline_f1': baseline_f1,
        'memory_f1': memory_f1,
        'improvement': improvement
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--queries', type=int, default=50, help='Number of queries')
    args = parser.parse_args()
    
    asyncio.run(run_test(args.queries))

