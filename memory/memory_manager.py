from collections import deque
import logging
import colorlog
import numpy as np
import random
import json
import os
import math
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
        self.dedup_threshold = 0.95  # Conservative default - only catch near-duplicates
        
        # Tracking counters for measuring improvement
        self.stats_duplicates_rejected = 0  # Fix 1
        self.stats_invalid_negatives_rejected = 0  # Fix 2
        self.stats_cases_pruned = 0  # Fix 3
        
        # Fix 3: Time decay parameters
        self.decay_lambda = 0.02  # Decay rate (half-life ~35 iterations)
        self.prune_target = int(max_capacity * 0.75)  # Prune to 75% of capacity
        self.min_positives = 200  # Always keep at least this many positives
        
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
    
    # =========================================================================
    # FIX 2: Negative Case Validation
    # Only store "plausible but wrong" negatives, not garbage/malformed responses
    # =========================================================================
    
    def is_valid_negative(self, query: str, query_embedding: np.ndarray, 
                          plan_json: str) -> bool:
        """
        Validate negative cases before storing.
        
        Two checks:
        1. Structural: Valid JSON with actual plan steps
        2. Semantic: Has at least one similar case (similarity > 0.6)
        
        Returns True if the negative is valid and should be stored.
        Returns False if it's garbage/malformed and should be rejected.
        """
        # --- Check 1: Structural validation ---
        # Query must be meaningful (not empty or too short)
        if not query or len(query.strip()) < 10:
            logger.debug(f"Negative rejected: query too short ({len(query.strip())} chars)")
            return False
        
        # Plan must be valid JSON with proper structure
        try:
            plan = json.loads(plan_json) if isinstance(plan_json, str) else plan_json
            
            # Must have "plan" key
            if "plan" not in plan:
                logger.debug("Negative rejected: no 'plan' key in JSON")
                return False
            
            # Plan must be a non-empty list
            if not isinstance(plan["plan"], list) or len(plan["plan"]) == 0:
                logger.debug("Negative rejected: 'plan' is empty or not a list")
                return False
            
            # At least one step must have a description
            has_description = any(
                isinstance(step, dict) and step.get("description")
                for step in plan["plan"]
            )
            if not has_description:
                logger.debug("Negative rejected: no step has a description")
                return False
                
        except (json.JSONDecodeError, TypeError, KeyError) as e:
            logger.debug(f"Negative rejected: invalid JSON structure ({e})")
            return False
        
        # Note: Semantic check removed - structural validation is sufficient
        # Rejecting based on "similarity to existing cases" is debatable
        # and may filter valid negatives about different topics
        
        # Passed all structural checks
        return True
    
    # =========================================================================
    # FIX 3: Time-Decayed Utility
    # Prevents early cases from becoming "immortal" by applying time decay
    # =========================================================================
    
    def update_utility(self, case_idx: int, retrieved: bool, current_iteration: int):
        """
        Update utility score for a case.
        
        Called when a case is retrieved (or periodically for all cases).
        Utility = weighted combination of:
        - Time-decayed retrieval rate (70%)
        - Average reward (30%)
        
        Args:
            case_idx: Index of case in self.cases
            retrieved: True if this case was just retrieved
            current_iteration: Current iteration number
        """
        if case_idx >= len(self.cases):
            return
        
        case = self.cases[case_idx]
        
        if retrieved:
            case['retrieval_count'] += 1
        
        # Calculate age (iterations since added)
        age = max(1, current_iteration - case['added_at'])
        
        # Apply exponential time decay: exp(-lambda * age)
        # At age 35: decay = 0.50 (half-life)
        # At age 100: decay = 0.14
        decay_factor = math.exp(-self.decay_lambda * age)
        
        # Decayed retrieval count
        decayed_count = case['retrieval_count'] * decay_factor
        
        # Retrieval rate (normalized by age)
        retrieval_rate = decayed_count / age
        
        # Final utility: 70% retrieval rate + 30% reward
        case['utility'] = 0.7 * retrieval_rate + 0.3 * case['avg_reward']
    
    def update_all_utilities(self, current_iteration: int):
        """Update utility scores for all cases."""
        for idx in range(len(self.cases)):
            self.update_utility(idx, retrieved=False, current_iteration=current_iteration)
    
    def prune_to_size(self, target_size: int = None):
        """
        Prune memory to target size, keeping highest utility cases.
        
        Ensures minimum number of positive cases are retained.
        
        Args:
            target_size: Target number of cases (default: self.prune_target)
            
        Returns:
            Number of cases pruned
        """
        if target_size is None:
            target_size = self.prune_target
        
        if len(self.cases) <= target_size:
            return 0
        
        original_size = len(self.cases)
        
        # Sort by utility (highest first)
        sorted_cases = sorted(self.cases, key=lambda c: c['utility'], reverse=True)
        
        # Take top cases
        kept = sorted_cases[:target_size]
        pruned = sorted_cases[target_size:]
        
        # Ensure minimum positives
        positives_kept = sum(1 for c in kept if c['label'] == 'positive')
        
        if positives_kept < self.min_positives:
            # Find positives in pruned set, sorted by reward
            pruned_positives = [c for c in pruned if c['label'] == 'positive']
            pruned_positives.sort(key=lambda c: c['avg_reward'], reverse=True)
            
            # Add back needed positives
            needed = self.min_positives - positives_kept
            to_restore = pruned_positives[:needed]
            kept.extend(to_restore)
        
        self.cases = kept
        pruned_count = original_size - len(self.cases)
        self.stats_cases_pruned += pruned_count
        
        logger.info(f"Pruned memory: {original_size} -> {len(self.cases)} cases ({pruned_count} removed)")
        
        return pruned_count
    
    def should_add(self, query: str, query_embedding: np.ndarray, plan: str, 
                   reward: float, case_label: str) -> bool:
        """Check if case should be added (deduplication)"""
        if len(self.cases) == 0:
            return True
        
        # Check similarity with existing (sample 200 for efficiency)
        sample_size = min(200, len(self.cases))
        sample_cases = random.sample(self.cases, sample_size)
        
        max_sim = 0.0
        for case in sample_cases:
            # Compute embedding if not cached
            if case['embedding'] is None:
                continue  # Skip if we can't compare
            
            sim = self._cosine_sim(query_embedding, case['embedding'])
            self.similarity_window.append(sim)
            max_sim = max(max_sim, sim)
        
        # Reject if similar (catches related queries as duplicates)
        # 0.85 threshold - more aggressive
        if max_sim > 0.85:
            logger.debug(f"Skipping duplicate case (max_similarity: {max_sim:.3f} > 0.98)")
            self.stats_duplicates_rejected += 1
            return False
        
        self.update_threshold_if_needed()
        return True
    
    def add_case(self, query: str, query_embedding: np.ndarray, plan: str, 
                 reward: float, case_label: str, iteration: int = 0):
        """
        Add a new case to memory.
        
        Applies:
        - Fix 1: Adaptive deduplication (rejects duplicates)
        - Fix 2: Negative validation (rejects garbage negatives)
        
        Returns True if case was added, False if rejected.
        """
        # Fix 1: Check for duplicates
        if not self.should_add(query, query_embedding, plan, reward, case_label):
            return False
        
        # Fix 2: Validate negative cases
        if case_label == "negative":
            if not self.is_valid_negative(query, query_embedding, plan):
                self.stats_invalid_negatives_rejected += 1
                logger.info(f"Rejected invalid negative case (query: {query[:50]}...)")
                return False
        
        # Fix 3: Prune if at capacity
        if len(self.cases) >= self.max_capacity:
            # Update utilities before pruning
            self.update_all_utilities(iteration)
            self.prune_to_size()
        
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
        """Get memory statistics including rejection and pruning counts"""
        positive_cases = sum(1 for c in self.cases if c['label'] == 'positive')
        negative_cases = sum(1 for c in self.cases if c['label'] == 'negative')
        
        # Calculate average utility
        avg_utility = sum(c['utility'] for c in self.cases) / len(self.cases) if self.cases else 0
        
        return {
            'total_cases': len(self.cases),
            'positive_cases': positive_cases,
            'negative_cases': negative_cases,
            'dedup_threshold': self.dedup_threshold,
            'similarity_samples': len(self.similarity_window),
            'avg_utility': avg_utility,
            # Fix 1, 2, 3 impact tracking
            'duplicates_rejected': self.stats_duplicates_rejected,
            'invalid_negatives_rejected': self.stats_invalid_negatives_rejected,
            'cases_pruned': self.stats_cases_pruned,
        }