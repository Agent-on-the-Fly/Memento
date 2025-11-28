from collections import deque
import logging
import colorlog
import numpy as np
import random
import json
import os
from typing import List, Dict, Any

LOG_FORMAT = '%(log_color)s%(levelname)-8s%(reset)s %(message)s'
colorlog.basicConfig(level=logging.INFO, format=LOG_FORMAT)
logger = logging.getLogger(__name__)

class MemoryManager:
    def __init__(self, memory_path: str, max_capacity: int = 2000):
        self.cases = []
        self.memory_path = memory_path
        self.max_capacity = max_capacity
        self.similarity_window = deque(maxlen=500)  # Rolling window
        self.dedup_threshold = 0.85  # Start with default
        self._load_existing_memory()
    
    def _load_existing_memory(self):
        """Load existing memory from disk if it exists"""
        if os.path.exists(self.memory_path):
            try:
                with open(self.memory_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        if line.strip():
                            entry = json.loads(line)
                            self.cases.append({
                                'case': entry['case'],
                                'plan': entry['plan'],
                                'label': entry.get('case_label', 'unknown'),
                                'embedding': None,  # Will be computed on demand
                                'retrieval_count': 0,
                                'added_at': len(self.cases),
                                'utility': 0.5,
                                'avg_reward': 1.0 if entry.get('case_label') == 'positive' else 0.0
                            })
                logger.info(f"Loaded {len(self.cases)} existing cases from {self.memory_path}")
            except Exception as e:
                logger.warning(f"Failed to load existing memory: {e}")
    
    def update_threshold_if_needed(self):
        """Recompute every 200 cases from rolling window"""
        if len(self.cases) % 200 == 0 and len(self.similarity_window) >= 100:
            self.dedup_threshold = np.percentile(list(self.similarity_window), 75)
            logger.info(f"Updated dedup threshold to {self.dedup_threshold:.3f}")
    
    def _cosine_sim(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """Compute cosine similarity between two embeddings"""
        # Ensure 2D arrays for sklearn
        if emb1.ndim == 1:
            emb1 = emb1.reshape(1, -1)
        if emb2.ndim == 1:
            emb2 = emb2.reshape(1, -1)
        from sklearn.metrics.pairwise import cosine_similarity
        return float(cosine_similarity(emb1, emb2)[0, 0])
    
    def should_add(self, query: str, query_embedding: np.ndarray, plan: str, 
                   reward: float, case_label: str) -> bool:
        """Check if case should be added (adaptive deduplication)"""
        if len(self.cases) == 0:
            return True
        
        # Check similarity with existing (sample 200 for efficiency)
        sample_size = min(200, len(self.cases))
        sample_cases = random.sample(self.cases, sample_size)
        
        for case in sample_cases:
            # Compute embedding if not cached
            if case['embedding'] is None:
                continue  # Skip if we can't compare
            
            sim = self._cosine_sim(query_embedding, case['embedding'])
            self.similarity_window.append(sim)
            
            if sim > self.dedup_threshold:
                logger.debug(f"Skipping duplicate case (similarity: {sim:.3f} > {self.dedup_threshold:.3f})")
                return False
        
        self.update_threshold_if_needed()
        return True
    
    def add_case(self, query: str, query_embedding: np.ndarray, plan: str, 
                 reward: float, case_label: str, iteration: int = 0):
        """Add a new case to memory"""
        if not self.should_add(query, query_embedding, plan, reward, case_label):
            return False
        
        if len(self.cases) >= self.max_capacity:
            logger.warning(f"Memory at capacity ({self.max_capacity}), need to implement pruning")
            return False
        
        case = {
            'case': query,
            'plan': plan,
            'label': case_label,
            'embedding': query_embedding,
            'retrieval_count': 0,
            'added_at': iteration,
            'utility': 0.5,
            'avg_reward': reward
        }
        self.cases.append(case)
        
        # Save to disk
        self._save_to_disk(query, plan, case_label)
        
        logger.info(f"Added case #{len(self.cases)} (label: {case_label}, reward: {reward:.2f})")
        return True
    
    def _save_to_disk(self, query: str, plan: str, case_label: str):
        """Append case to memory file"""
        os.makedirs(os.path.dirname(self.memory_path), exist_ok=True)
        with open(self.memory_path, 'a', encoding='utf-8') as f:
            entry = {
                'case': query,
                'plan': plan,
                'case_label': case_label
            }
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')
    
    def get_stats(self) -> Dict[str, Any]:
        """Get memory statistics"""
        positive_cases = sum(1 for c in self.cases if c['label'] == 'positive')
        negative_cases = sum(1 for c in self.cases if c['label'] == 'negative')
        
        return {
            'total_cases': len(self.cases),
            'positive_cases': positive_cases,
            'negative_cases': negative_cases,
            'dedup_threshold': self.dedup_threshold,
            'similarity_samples': len(self.similarity_window)
        }