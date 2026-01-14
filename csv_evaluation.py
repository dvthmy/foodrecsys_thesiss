"""CSV-based evaluation for recommendation system.

This module provides evaluation script that reads data from CSV files
in the interaction directory, evaluating both CBF (Jaccard) and CF methods
with metrics: Precision, Recall, F1, NDCG, MRR, Coverage.

IMPORTANT: All data loaded from CSV files, NO Neo4j database queries.
"""

import argparse
import ast
import heapq
import json
import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class EvalMetrics:
    """Evaluation metrics for a single method."""
    
    method_name: str
    precision_at_k: float = 0.0
    recall_at_k: float = 0.0
    f1_at_k: float = 0.0
    ndcg_at_k: float = 0.0
    mrr: float = 0.0  # Mean Reciprocal Rank
    coverage: float = 0.0
    num_users_evaluated: int = 0
    k: int = 5


class CSVDataLoader:
    """Load data from CSV files in interaction directory."""
    
    def __init__(self, interaction_dir: str = "interaction"):
        """Initialize data loader.
        
        Args:
            interaction_dir: Path to interaction directory containing CSV files.
        """
        self.interaction_dir = Path(interaction_dir)
        
        # Data structures
        self.train_ratings: dict[str, list[tuple[str, float]]] = defaultdict(list)
        self.test_ratings: dict[str, list[tuple[str, float]]] = defaultdict(list)
        self.recipe_ingredients: dict[str, set[int]] = {}
        self.all_recipes: set[str] = set()  # Will be built from interactions (recipe_id), not PP_recipes
        self.pp_recipes_id_map: dict[str, str] = {}  # Map: recipe_id (interactions) -> id (PP_recipes) for ingredients
        self.user_rated_in_train: dict[str, set[str]] = defaultdict(set)
        self.user_liked_in_train: dict[str, set[str]] = defaultdict(set)
        
    def load_train_test_interactions(self, min_rating_threshold: float = 4.0) -> None:
        """Load train and test interactions from CSV files.
        
        Args:
            min_rating_threshold: Minimum rating for liked items (default: 4.0).
        """
        logger.info("=" * 80)
        logger.info("Loading Interaction Data")
        logger.info("=" * 80)
        
        # Load training data
        logger.info("Loading interactions_train.csv...")
        train_start = time.time()
        train_path = self.interaction_dir / "interactions_train.csv"
        if not train_path.exists():
            raise FileNotFoundError(f"Training file not found: {train_path}")
        
        train_df = pd.read_csv(train_path)
        logger.info(f"  ✓ Read {len(train_df):,} rows from CSV")
        
        logger.info("  Processing training ratings...")
        process_start = time.time()
        unique_users = set()
        unique_recipes = set()
        total_ratings = 0
        
        for _, row in train_df.iterrows():
            user_id = str(row["user_id"])
            recipe_id = str(row["recipe_id"])
            rating = float(row["rating"])
            
            self.train_ratings[user_id].append((recipe_id, rating))
            self.user_rated_in_train[user_id].add(recipe_id)
            unique_users.add(user_id)
            unique_recipes.add(recipe_id)
            total_ratings += 1
            
            if rating >= min_rating_threshold:
                self.user_liked_in_train[user_id].add(recipe_id)
        
        train_time = time.time() - train_start
        process_time = time.time() - process_start
        logger.info(
            f"  ✓ Processed {total_ratings:,} training interactions "
            f"({process_time:.2f}s)"
        )
        logger.info(
            f"    - {len(unique_users):,} unique users, "
            f"{len(unique_recipes):,} unique recipes"
        )
        logger.info(f"  Training data loaded in {train_time:.2f}s")
        
        # Load test data
        logger.info("\nLoading interactions_test.csv...")
        test_start = time.time()
        test_path = self.interaction_dir / "interactions_test.csv"
        if not test_path.exists():
            raise FileNotFoundError(f"Test file not found: {test_path}")
        
        test_df = pd.read_csv(test_path)
        logger.info(f"  ✓ Read {len(test_df):,} rows from CSV")
        
        logger.info("  Processing test ratings...")
        process_start = time.time()
        test_unique_users = set()
        test_unique_recipes = set()
        test_total_ratings = 0
        
        for _, row in test_df.iterrows():
            user_id = str(row["user_id"])
            recipe_id = str(row["recipe_id"])
            rating = float(row["rating"])
            
            self.test_ratings[user_id].append((recipe_id, rating))
            test_unique_users.add(user_id)
            test_unique_recipes.add(recipe_id)
            test_total_ratings += 1
        
        test_time = time.time() - test_start
        process_time = time.time() - process_start
        logger.info(
            f"  ✓ Processed {test_total_ratings:,} test interactions "
            f"({process_time:.2f}s)"
        )
        logger.info(
            f"    - {len(test_unique_users):,} unique users, "
            f"{len(test_unique_recipes):,} unique recipes"
        )
        logger.info(f"  Test data loaded in {test_time:.2f}s")
        logger.info("=" * 80)
    
    def load_recipe_metadata(self) -> None:
        """Load recipe metadata from PP_recipes.csv.
        
        IMPORTANT: PP_recipes.csv has 'id' column, interactions have 'recipe_id' column.
        We assume recipe_id (interactions) == id (PP_recipes) for matching.
        """
        logger.info("=" * 80)
        logger.info("Loading Recipe Metadata")
        logger.info("=" * 80)
        logger.info("Loading PP_recipes.csv...")
        logger.info("  NOTE: Will map recipe_id (interactions) to id (PP_recipes) for ingredients")
        
        recipes_path = self.interaction_dir / "PP_recipes.csv"
        if not recipes_path.exists():
            logger.warning(f"PP_recipes.csv not found: {recipes_path}")
            logger.warning("  Continuing without ingredient data (CBF will not work)")
            return
        
        load_start = time.time()
        chunk_size = 10000
        total_recipes = 0
        recipes_with_ingredients = 0
        parse_errors = 0
        last_log_time = load_start
        
        try:
            logger.info(f"  Reading in chunks of {chunk_size:,} rows...")
            chunk_num = 0
            
            for chunk_df in pd.read_csv(recipes_path, chunksize=chunk_size):
                chunk_num += 1
                chunk_start = time.time()
                
                for _, row in chunk_df.iterrows():
                    pp_recipe_id = str(row["id"])  # ID from PP_recipes.csv
                    total_recipes += 1
                    
                    # Map: assume recipe_id (interactions) == id (PP_recipes)
                    # Store mapping for later lookup
                    self.pp_recipes_id_map[pp_recipe_id] = pp_recipe_id
                    
                    # Parse ingredient_ids
                    ingredient_ids_str = row.get("ingredient_ids", "")
                    if pd.notna(ingredient_ids_str) and ingredient_ids_str:
                        try:
                            # Try parsing as Python literal (list)
                            if isinstance(ingredient_ids_str, str):
                                ingredient_ids = ast.literal_eval(ingredient_ids_str)
                            else:
                                ingredient_ids = ingredient_ids_str
                            
                            if isinstance(ingredient_ids, list):
                                # Convert to set of integers, filtering out NaN values
                                ingredient_set = set()
                                for x in ingredient_ids:
                                    if pd.notna(x):
                                        try:
                                            ingredient_set.add(int(x))
                                        except (ValueError, TypeError):
                                            pass
                                # Store ingredients using pp_recipe_id as key
                                self.recipe_ingredients[pp_recipe_id] = ingredient_set
                                if ingredient_set:
                                    recipes_with_ingredients += 1
                            else:
                                self.recipe_ingredients[pp_recipe_id] = set()
                        except (ValueError, SyntaxError, TypeError) as e:
                            parse_errors += 1
                            self.recipe_ingredients[pp_recipe_id] = set()
                    else:
                        self.recipe_ingredients[pp_recipe_id] = set()
                
                # Log progress every chunk or every 30 seconds
                current_time = time.time()
                if chunk_num % 10 == 0 or (current_time - last_log_time) >= 30:
                    elapsed = current_time - load_start
                    rate = total_recipes / elapsed if elapsed > 0 else 0
                    logger.info(
                        f"  Processed {chunk_num:,} chunks | "
                        f"{total_recipes:,} recipes | "
                        f"{recipes_with_ingredients:,} with ingredients | "
                        f"{parse_errors:,} parse errors | "
                        f"Rate: {rate:.0f} recipes/s"
                    )
                    last_log_time = current_time
            
            load_time = time.time() - load_start
            logger.info(
                f"  ✓ Loaded {total_recipes:,} recipes in {load_time:.2f}s "
                f"({total_recipes/load_time:.0f} recipes/s)"
            )
            logger.info(
                f"    - {recipes_with_ingredients:,} recipes with ingredients "
                f"({recipes_with_ingredients/total_recipes*100:.1f}%)"
            )
            if parse_errors > 0:
                logger.warning(f"    - {parse_errors:,} parse errors ({parse_errors/total_recipes*100:.2f}%)")
            
        except Exception as e:
            logger.warning(f"Error reading recipes file in chunks: {e}. Trying full read...")
            # Fallback to full read if chunking fails
            df = pd.read_csv(recipes_path)
            logger.info(f"  ✓ Read {len(df):,} rows, processing...")
            process_start = time.time()
            
            # Re-initialize counters for fallback
            recipes_with_ingredients = 0
            parse_errors = 0
            
            for _, row in df.iterrows():
                pp_recipe_id = str(row["id"])  # ID from PP_recipes.csv
                
                # Map: assume recipe_id (interactions) == id (PP_recipes)
                self.pp_recipes_id_map[pp_recipe_id] = pp_recipe_id
                
                ingredient_ids_str = row.get("ingredient_ids", "")
                if pd.notna(ingredient_ids_str) and ingredient_ids_str:
                    try:
                        if isinstance(ingredient_ids_str, str):
                            ingredient_ids = ast.literal_eval(ingredient_ids_str)
                        else:
                            ingredient_ids = ingredient_ids_str
                        
                        if isinstance(ingredient_ids, list):
                            ingredient_set = set()
                            for x in ingredient_ids:
                                if pd.notna(x):
                                    try:
                                        ingredient_set.add(int(x))
                                    except (ValueError, TypeError):
                                        pass
                            self.recipe_ingredients[pp_recipe_id] = ingredient_set
                            if ingredient_set:
                                recipes_with_ingredients += 1
                        else:
                            self.recipe_ingredients[pp_recipe_id] = set()
                    except (ValueError, SyntaxError, TypeError):
                        parse_errors += 1
                        self.recipe_ingredients[pp_recipe_id] = set()
                else:
                    self.recipe_ingredients[pp_recipe_id] = set()
            
            process_time = time.time() - process_start
            total_recipes = len(self.recipe_ingredients)
            logger.info(
                f"  ✓ Processed {total_recipes:,} recipes from PP_recipes.csv in {process_time:.2f}s"
            )
            logger.info(f"    - {recipes_with_ingredients:,} recipes with ingredients")
            if parse_errors > 0:
                logger.warning(f"    - {parse_errors:,} parse errors")
        
        logger.info("=" * 80)
    
    def load_all(self, min_rating_threshold: float = 4.0) -> None:
        """Load all data from CSV files.
        
        Args:
            min_rating_threshold: Minimum rating for liked items.
        """
        # Load recipe metadata first (for ingredient mapping)
        self.load_recipe_metadata()
        
        # Load interactions (this will build all_recipes from actual recipe_ids)
        self.load_train_test_interactions(min_rating_threshold)
        
        # Build all_recipes from interactions (recipe_id), not from PP_recipes (id)
        # This ensures candidate set matches test set
        logger.info("=" * 80)
        logger.info("Building Recipe Catalog from Interactions")
        logger.info("=" * 80)
        all_recipe_ids = set()
        
        # Get all recipe_ids from train
        for ratings in self.train_ratings.values():
            all_recipe_ids.update(recipe_id for recipe_id, _ in ratings)
        
        # Get all recipe_ids from test
        for ratings in self.test_ratings.values():
            all_recipe_ids.update(recipe_id for recipe_id, _ in ratings)
        
        self.all_recipes = all_recipe_ids
        logger.info(f"  ✓ Built catalog: {len(self.all_recipes):,} unique recipes from interactions")
        logger.info(f"    - From train: {len(set(rid for ratings in self.train_ratings.values() for rid, _ in ratings)):,} recipes")
        logger.info(f"    - From test: {len(set(rid for ratings in self.test_ratings.values() for rid, _ in ratings)):,} recipes")
        
        # Map ingredients: try to map recipe_id (interactions) to PP_recipes id
        # Assume recipe_id == id (if not, ingredients will be empty)
        mapped_ingredients = {}
        matched_count = 0
        for recipe_id in self.all_recipes:
            # Try direct match first (recipe_id == id in PP_recipes)
            if recipe_id in self.recipe_ingredients:
                mapped_ingredients[recipe_id] = self.recipe_ingredients[recipe_id]
                if mapped_ingredients[recipe_id]:  # Has non-empty ingredients
                    matched_count += 1
            else:
                # No ingredients found for this recipe_id
                mapped_ingredients[recipe_id] = set()
        
        recipes_with_ingr = sum(1 for ingr in mapped_ingredients.values() if ingr)
        logger.info(f"  ✓ Mapped ingredients: {recipes_with_ingr:,} recipes with ingredients ({recipes_with_ingr/len(self.all_recipes)*100:.1f}%)")
        if matched_count < len(self.all_recipes) * 0.5:
            logger.warning(
                f"  WARNING: Only {matched_count:,}/{len(self.all_recipes):,} recipes matched with PP_recipes.csv "
                f"({matched_count/len(self.all_recipes)*100:.1f}%). "
                f"This may indicate ID mismatch between interactions (recipe_id) and PP_recipes (id)."
            )
        logger.info("=" * 80)
        
        # Update recipe_ingredients with mapped version
        self.recipe_ingredients = mapped_ingredients


class CFRecommender:
    """Collaborative Filtering recommender using user-user similarity."""
    
    def __init__(
        self,
        train_ratings: dict[str, list[tuple[str, float]]],
        all_recipes: set[str],
        user_rated_in_train: dict[str, set[str]],
        num_similar_users: int = 20,
    ):
        """Initialize CF recommender.
        
        Args:
            train_ratings: Training ratings dict[user_id, list[(recipe_id, rating)]].
            all_recipes: Set of all recipe IDs.
            user_rated_in_train: Dict[user_id, set[recipe_id]] of items user rated in train.
            num_similar_users: Number of similar users to use for prediction (default: 20).
        """
        self.train_ratings = train_ratings
        self.all_recipes = all_recipes
        self.user_rated_in_train = user_rated_in_train
        self.num_similar_users = num_similar_users
        self.max_users_to_check = min(5000, len(train_ratings))  # Limit to 5k most active users
        
        # Build rating matrix
        self._user_ids: list[str] = []
        self._recipe_ids: list[str] = []
        self._user_index: dict[str, int] = {}
        self._recipe_index: dict[str, int] = {}
        self._rating_matrix: NDArray[np.float64] | None = None
        self._candidate_user_indices: set[int] | None = None  # Cache for candidate users
        
        self._build_rating_matrix()
        self._build_candidate_indices()
    
    def _build_rating_matrix(self) -> None:
        """Build user-recipe rating matrix from training data."""
        logger.info("=" * 80)
        logger.info("Building CF Rating Matrix")
        logger.info("=" * 80)
        
        if not self.train_ratings:
            logger.warning("No training ratings provided")
            self._rating_matrix = np.array([])
            return
        
        build_start = time.time()
        
        # Build indices
        logger.info("Building user and recipe indices...")
        index_start = time.time()
        self._user_ids = sorted(list(self.train_ratings.keys()))
        all_recipe_ids = set()
        for ratings in self.train_ratings.values():
            all_recipe_ids.update(recipe_id for recipe_id, _ in ratings)
        
        self._recipe_ids = sorted(list(all_recipe_ids))
        self._user_index = {uid: i for i, uid in enumerate(self._user_ids)}
        self._recipe_index = {rid: i for i, rid in enumerate(self._recipe_ids)}
        index_time = time.time() - index_start
        logger.info(f"  ✓ Built indices in {index_time:.2f}s")
        logger.info(f"    - {len(self._user_ids):,} users, {len(self._recipe_ids):,} recipes")
        
        # Initialize matrix with zeros
        n_users = len(self._user_ids)
        n_recipes = len(self._recipe_ids)
        logger.info(f"Initializing rating matrix ({n_users:,} x {n_recipes:,})...")
        matrix_start = time.time()
        self._rating_matrix = np.zeros((n_users, n_recipes), dtype=np.float64)
        matrix_init_time = time.time() - matrix_start
        logger.info(f"  ✓ Matrix initialized in {matrix_init_time:.2f}s")
        
        # Fill in ratings
        logger.info("Filling in ratings...")
        fill_start = time.time()
        total_ratings = 0
        for user_id, ratings in self.train_ratings.items():
            user_idx = self._user_index[user_id]
            for recipe_id, rating in ratings:
                if recipe_id in self._recipe_index:
                    recipe_idx = self._recipe_index[recipe_id]
                    self._rating_matrix[user_idx, recipe_idx] = rating
                    total_ratings += 1
        
        fill_time = time.time() - fill_start
        non_zero_count = np.count_nonzero(self._rating_matrix)
        build_time = time.time() - build_start
        
        logger.info(f"  ✓ Filled {total_ratings:,} ratings in {fill_time:.2f}s")
        logger.info(
            f"  Rating matrix: {n_users:,} users x {n_recipes:,} recipes, "
            f"{non_zero_count:,} non-zero entries"
        )
        logger.info(f"  Sparsity: {(1 - non_zero_count / (n_users * n_recipes)) * 100:.2f}%")
        logger.info(f"  Total build time: {build_time:.2f}s")
        logger.info("=" * 80)
    
    def _build_candidate_indices(self) -> None:
        """Build candidate user indices (most active users) for similarity computation.
        
        Cache this once instead of computing every time.
        """
        if self._rating_matrix is None or self._rating_matrix.size == 0:
            self._candidate_user_indices = set()
            return
        
        n_users = len(self._user_ids)
        
        if self.max_users_to_check >= n_users:
            # Use all users
            self._candidate_user_indices = set(range(n_users))
            logger.info(f"  Using all {n_users:,} users for similarity computation")
        else:
            # Get top N most active users (users with most ratings)
            logger.info(f"  Building candidate user indices (top {self.max_users_to_check:,} most active users)...")
            start_time = time.time()
            
            user_rating_counts = np.sum(self._rating_matrix > 0, axis=1)
            top_user_indices = np.argsort(user_rating_counts)[::-1][:self.max_users_to_check]
            self._candidate_user_indices = set(top_user_indices.tolist())
            
            build_time = time.time() - start_time
            logger.info(f"  ✓ Built candidate indices in {build_time:.2f}s")
            logger.info(f"    - Using top {len(self._candidate_user_indices):,} users with most ratings")
    
    def _cosine_similarity(
        self,
        vec1: NDArray[np.float64],
        vec2: NDArray[np.float64],
    ) -> float:
        """Compute cosine similarity between two rating vectors."""
        common_mask = (vec1 > 0) & (vec2 > 0)
        
        if not np.any(common_mask):
            return 0.0
        
        v1 = vec1[common_mask]
        v2 = vec2[common_mask]
        
        # Center the vectors
        v1_centered = v1 - np.mean(v1)
        v2_centered = v2 - np.mean(v2)
        
        norm1 = np.linalg.norm(v1_centered)
        norm2 = np.linalg.norm(v2_centered)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return float(np.dot(v1_centered, v2_centered) / (norm1 * norm2))
    
    def _compute_user_similarity(self, user_idx: int) -> list[tuple[int, float]]:
        """Compute similarity for a single user with sparse computation and early stopping.
        
        Optimizations:
        1. Only compute similarity with users having common ratings (sparse)
        2. Use heap to keep top N similar users (early stopping, no full sort)
        3. Skip users with too few common ratings
        
        Args:
            user_idx: Index of the user to compute similarities for.
            
        Returns:
            List of (other_user_idx, similarity) tuples, sorted by similarity descending.
        """
        if self._rating_matrix is None or self._rating_matrix.size == 0:
            return []
        
        user_vector = self._rating_matrix[user_idx]
        
        # Get user's rated items (sparse representation)
        user_nonzero = np.nonzero(user_vector)[0]
        if len(user_nonzero) == 0:
            return []  # User has no ratings
        
        # Use min-heap to keep top N similar users (early stopping)
        # Heap stores (similarity, user_idx) - min heap, so we keep largest similarities
        top_similar = []  # Will be max size = num_similar_users
        
        if self._candidate_user_indices is None:
            # Fallback if not initialized
            self._candidate_user_indices = set(range(len(self._user_ids)))
        
        min_common_ratings = 10  # Minimum common ratings to consider (increased for better filtering)
        candidate_indices = self._candidate_user_indices
        
        # Quick sparse check: get user's non-zero items once
        user_nonzero = np.nonzero(user_vector)[0]
        if len(user_nonzero) == 0:
            return []
        
        # Pre-compute user vector stats for faster cosine similarity
        user_mean = np.mean(user_vector[user_nonzero])
        user_centered = user_vector[user_nonzero] - user_mean
        user_norm = np.linalg.norm(user_centered)
        
        if user_norm == 0:
            return []
        
        for other_idx in candidate_indices:
            if other_idx == user_idx:
                continue
            
            other_vector = self._rating_matrix[other_idx]
            
            # Quick sparse check: count common ratings first (fast)
            common_mask = (user_vector > 0) & (other_vector > 0)
            common_count = np.sum(common_mask)
            
            # Skip if too few common ratings (sparse optimization)
            if common_count < min_common_ratings:
                continue
            
            # OPTIMIZED: Fast cosine similarity with pre-computed user stats
            # Only compute on common items
            common_indices = np.where(common_mask)[0]
            if len(common_indices) == 0:
                continue
            
            v1_common = user_vector[common_indices]
            v2_common = other_vector[common_indices]
            
            # Center and normalize
            v1_centered = v1_common - user_mean  # Reuse user_mean
            v2_centered = v2_common - np.mean(v2_common)
            
            norm1 = np.linalg.norm(v1_centered)
            norm2 = np.linalg.norm(v2_centered)
            
            if norm1 == 0 or norm2 == 0:
                continue
            
            sim = float(np.dot(v1_centered, v2_centered) / (norm1 * norm2))
            
            if sim > 0.0:
                # Use heap to maintain top N (early stopping - no need to sort all)
                # Min-heap: smallest similarity at top[0], we keep largest similarities
                if len(top_similar) < self.num_similar_users:
                    # Heap stores (similarity, idx) - use similarity as key
                    heapq.heappush(top_similar, (sim, other_idx))
                else:
                    # Heap is full, check if new similarity is better than worst
                    if sim > top_similar[0][0]:  # Better than worst in heap
                        heapq.heapreplace(top_similar, (sim, other_idx))
        
        # Convert heap to sorted list (descending by similarity)
        # Heap is min-heap, so we reverse to get descending order
        top_similar = [(idx, sim) for sim, idx in sorted(top_similar, reverse=True)]
        return top_similar
    
    def recommend(self, user_id: str, k: int = 10) -> list[tuple[str, float]]:
        """Generate CF recommendations for a user using lazy similarity computation.
        
        Args:
            user_id: Target user ID.
            k: Number of recommendations.
            
        Returns:
            List of (recipe_id, predicted_score) tuples.
        """
        if self._rating_matrix is None or self._rating_matrix.size == 0:
            return []
        
        if user_id not in self._user_index:
            # User not in training - return empty
            return []
        
        user_idx = self._user_index[user_id]
        
        # LAZY: Compute similarity on-the-fly (only for this user)
        # This is much faster than pre-computing full similarity matrix
        similar_users = self._compute_user_similarity(user_idx)
        
        if not similar_users:
            return []
        
        # Take top N similar users
        top_similar = similar_users[:self.num_similar_users]
        
        # Candidate set: all recipes - user_rated_in_train
        user_rated = self.user_rated_in_train.get(user_id, set())
        candidates = self.all_recipes - user_rated
        
        # Predict scores for candidate recipes
        # score(u, i) = sum(sim(u, v) * rating(v, i)) / sum(|sim(u, v)|)
        recipe_scores: dict[str, float] = {}
        
        for recipe_id in candidates:
            # Check if recipe is in training matrix
            if recipe_id in self._recipe_index:
                recipe_idx = self._recipe_index[recipe_id]
                
                weighted_sum = 0.0
                weight_sum = 0.0
                
                for other_idx, sim in top_similar:
                    other_rating = self._rating_matrix[other_idx, recipe_idx]
                    if other_rating > 0:
                        weighted_sum += sim * other_rating
                        weight_sum += abs(sim)
                
                if weight_sum > 0:
                    recipe_scores[recipe_id] = weighted_sum / weight_sum
            else:
                # Recipe not in training matrix - use average rating from similar users
                weighted_sum = 0.0
                weight_sum = 0.0
                
                # Need to check training ratings for this recipe
                for other_idx, sim in top_similar:
                    other_user_id = self._user_ids[other_idx]
                    # Check if other user rated this recipe
                    for rated_recipe_id, rating in self.train_ratings.get(other_user_id, []):
                        if rated_recipe_id == recipe_id:
                            weighted_sum += sim * rating
                            weight_sum += abs(sim)
                            break
                
                if weight_sum > 0:
                    recipe_scores[recipe_id] = weighted_sum / weight_sum
        
        # Sort by predicted score
        sorted_recipes = sorted(recipe_scores.items(), key=lambda x: x[1], reverse=True)
        
        return sorted_recipes[:k]


class CBFRecommender:
    """Content-Based Filtering recommender using Jaccard similarity on ingredients."""
    
    def __init__(
        self,
        train_ratings: dict[str, list[tuple[str, float]]],
        recipe_ingredients: dict[str, set[int]],
        all_recipes: set[str],
        user_rated_in_train: dict[str, set[str]],
        user_liked_in_train: dict[str, set[str]],
        min_rating_threshold: float = 4.0,
    ):
        """Initialize CBF recommender.
        
        Args:
            train_ratings: Training ratings dict[user_id, list[(recipe_id, rating)]].
            recipe_ingredients: Dict[recipe_id, set[ingredient_id]].
            all_recipes: Set of all recipe IDs.
            user_rated_in_train: Dict[user_id, set[recipe_id]] of items user rated in train.
            user_liked_in_train: Dict[user_id, set[recipe_id]] of items user liked in train.
            min_rating_threshold: Minimum rating for liked items (default: 4.0).
        """
        self.train_ratings = train_ratings
        self.recipe_ingredients = recipe_ingredients
        self.all_recipes = all_recipes
        self.user_rated_in_train = user_rated_in_train
        self.user_liked_in_train = user_liked_in_train
        self.min_rating_threshold = min_rating_threshold
    
    def _jaccard_similarity(self, set_a: set, set_b: set) -> float:
        """Compute Jaccard similarity between two sets.
        
        J(A, B) = |A ∩ B| / |A ∪ B|
        """
        if not set_a and not set_b:
            return 1.0
        
        intersection = len(set_a & set_b)
        union = len(set_a | set_b)
        
        return intersection / union if union > 0 else 0.0
    
    def recommend_jaccard(self, user_id: str, k: int = 10) -> list[tuple[str, float]]:
        """Generate CBF recommendations using Jaccard similarity.
        
        Args:
            user_id: Target user ID.
            k: Number of recommendations.
            
        Returns:
            List of (recipe_id, similarity_score) tuples.
        """
        # Get liked recipes from training
        liked_recipes = self.user_liked_in_train.get(user_id, set())
        
        if not liked_recipes:
            return []
        
        # Build user profile: union of all ingredient sets from liked recipes
        user_profile_ingredients: set[int] = set()
        for recipe_id in liked_recipes:
            if recipe_id in self.recipe_ingredients:
                user_profile_ingredients.update(self.recipe_ingredients[recipe_id])
        
        if not user_profile_ingredients:
            return []
        
        # Candidate set: all recipes - user_rated_in_train
        user_rated = self.user_rated_in_train.get(user_id, set())
        candidates = self.all_recipes - user_rated
        
        # Compute Jaccard similarity for each candidate recipe
        recipe_scores: list[tuple[str, float]] = []
        
        for recipe_id in candidates:
            if recipe_id not in self.recipe_ingredients:
                continue
            
            recipe_ingredients = self.recipe_ingredients[recipe_id]
            if not recipe_ingredients:
                continue
            
            # Compute Jaccard similarity
            similarity = self._jaccard_similarity(user_profile_ingredients, recipe_ingredients)
            
            # Include all recipes with similarity >= 0 (including 0 for debugging)
            # This allows us to see if test items have low but non-zero similarity
            recipe_scores.append((recipe_id, similarity))
        
        # Sort by similarity (descending)
        recipe_scores.sort(key=lambda x: x[1], reverse=True)
        
        return recipe_scores[:k]


class PopularRecommender:
    """Popular baseline recommender."""
    
    def __init__(
        self,
        train_ratings: dict[str, list[tuple[str, float]]],
        all_recipes: set[str],
        user_rated_in_train: dict[str, set[str]],
    ):
        """Initialize popular recommender.
        
        Args:
            train_ratings: Training ratings dict[user_id, list[(recipe_id, rating)]].
            all_recipes: Set of all recipe IDs.
            user_rated_in_train: Dict[user_id, set[recipe_id]] of items user rated in train.
        """
        self.train_ratings = train_ratings
        self.all_recipes = all_recipes
        self.user_rated_in_train = user_rated_in_train
        
        # Compute popularity scores
        self._popularity_scores: dict[str, tuple[int, float]] = {}
        self._compute_popularity()
    
    def _compute_popularity(self) -> None:
        """Compute popularity scores for all recipes."""
        recipe_stats: dict[str, list[float]] = defaultdict(list)
        
        for ratings in self.train_ratings.values():
            for recipe_id, rating in ratings:
                recipe_stats[recipe_id].append(rating)
        
        for recipe_id, ratings in recipe_stats.items():
            count = len(ratings)
            avg_rating = np.mean(ratings)
            # Popularity score = count * avg_rating
            self._popularity_scores[recipe_id] = (count, avg_rating)
    
    def recommend(self, user_id: str, k: int = 10) -> list[tuple[str, float]]:
        """Generate popular recommendations for a user.
        
        Args:
            user_id: Target user ID.
            k: Number of recommendations.
            
        Returns:
            List of (recipe_id, popularity_score) tuples.
        """
        # Candidate set: all recipes - user_rated_in_train
        user_rated = self.user_rated_in_train.get(user_id, set())
        candidates = self.all_recipes - user_rated
        
        # Get popularity scores for candidate recipes
        candidate_scores: list[tuple[str, float]] = []
        
        for recipe_id in candidates:
            if recipe_id in self._popularity_scores:
                count, avg_rating = self._popularity_scores[recipe_id]
                popularity_score = count * avg_rating
                candidate_scores.append((recipe_id, popularity_score))
        
        # Sort by popularity score
        candidate_scores.sort(key=lambda x: x[1], reverse=True)
        
        return candidate_scores[:k]


class MetricsCalculator:
    """Calculate evaluation metrics."""
    
    @staticmethod
    def precision_at_k(
        recommended_ids: list[str],
        relevant_ids: set[str],
        k: int,
    ) -> float:
        """Compute Precision@K.
        
        Args:
            recommended_ids: List of recommended recipe IDs (ordered).
            relevant_ids: Set of relevant recipe IDs.
            k: Number of recommendations to consider.
            
        Returns:
            Precision@K score.
        """
        if k == 0:
            return 0.0
        
        top_k = recommended_ids[:k]
        hits = sum(1 for recipe_id in top_k if recipe_id in relevant_ids)
        
        return hits / k
    
    @staticmethod
    def recall_at_k(
        recommended_ids: list[str],
        relevant_ids: set[str],
        k: int,
    ) -> float:
        """Compute Recall@K.
        
        Args:
            recommended_ids: List of recommended recipe IDs (ordered).
            relevant_ids: Set of relevant recipe IDs.
            k: Number of recommendations to consider.
            
        Returns:
            Recall@K score.
        """
        if not relevant_ids:
            return 0.0
        
        top_k = recommended_ids[:k]
        hits = sum(1 for recipe_id in top_k if recipe_id in relevant_ids)
        
        return hits / len(relevant_ids)
    
    @staticmethod
    def f1_at_k(
        recommended_ids: list[str],
        relevant_ids: set[str],
        k: int,
    ) -> float:
        """Compute F1@K.
        
        Args:
            recommended_ids: List of recommended recipe IDs (ordered).
            relevant_ids: Set of relevant recipe IDs.
            k: Number of recommendations to consider.
            
        Returns:
            F1@K score.
        """
        precision = MetricsCalculator.precision_at_k(recommended_ids, relevant_ids, k)
        recall = MetricsCalculator.recall_at_k(recommended_ids, relevant_ids, k)
        
        if precision + recall == 0:
            return 0.0
        
        return 2 * (precision * recall) / (precision + recall)
    
    @staticmethod
    def ndcg_at_k(
        recommended_ids: list[str],
        relevant_ids: set[str],
        k: int,
    ) -> float:
        """Compute NDCG@K (Normalized Discounted Cumulative Gain).
        
        Uses binary relevance (1 if relevant, 0 otherwise).
        
        Args:
            recommended_ids: List of recommended recipe IDs (ordered).
            relevant_ids: Set of relevant recipe IDs.
            k: Number of recommendations to consider.
            
        Returns:
            NDCG@K score (0.0 to 1.0).
        """
        if not relevant_ids:
            return 0.0
        
        top_k = recommended_ids[:k]
        
        # Compute DCG (Discounted Cumulative Gain)
        dcg = 0.0
        for rank, recipe_id in enumerate(top_k, start=1):
            if recipe_id in relevant_ids:
                relevance = 1.0  # Binary relevance
                dcg += relevance / np.log2(rank + 1)
        
        # Compute IDCG (Ideal DCG) - perfect ranking
        num_relevant = min(len(relevant_ids), k)
        idcg = 0.0
        for rank in range(1, num_relevant + 1):
            idcg += 1.0 / np.log2(rank + 1)
        
        # NDCG = DCG / IDCG
        if idcg == 0.0:
            return 0.0
        
        return dcg / idcg
    
    @staticmethod
    def mrr(
        recommended_ids: list[str],
        relevant_ids: set[str],
        k: int,
    ) -> float:
        """Compute Mean Reciprocal Rank (MRR).
        
        MRR = 1 / rank of first relevant item, or 0 if no relevant item found.
        
        Args:
            recommended_ids: List of recommended recipe IDs (ordered).
            relevant_ids: Set of relevant recipe IDs.
            k: Number of recommendations to consider.
            
        Returns:
            Reciprocal rank (1/rank) or 0.0 if no relevant item found.
        """
        top_k = recommended_ids[:k]
        
        for rank, recipe_id in enumerate(top_k, start=1):
            if recipe_id in relevant_ids:
                return 1.0 / rank
        
        return 0.0
    
    @staticmethod
    def coverage(
        all_recommended_items: set[str],
        all_items: set[str],
    ) -> float:
        """Compute Coverage.
        
        Coverage = |∪ recommended_items| / |all_items|
        
        Args:
            all_recommended_items: Set of all unique items recommended.
            all_items: Set of all items in the catalog.
            
        Returns:
            Coverage score (0.0 to 1.0).
        """
        if not all_items:
            return 0.0
        
        return len(all_recommended_items) / len(all_items)


class CSVEvaluator:
    """Evaluate recommendation methods using CSV data."""
    
    def __init__(
        self,
        interaction_dir: str = "interaction",
        min_rating_threshold: float = 4.0,
        num_similar_users: int = 20,
        max_test_users: int | None = None,
    ):
        """Initialize evaluator.
        
        Args:
            interaction_dir: Path to interaction directory.
            min_rating_threshold: Minimum rating for relevant items (default: 4.0).
            num_similar_users: Number of similar users for CF (default: 20).
            max_test_users: Maximum number of test users to evaluate (default: None = all).
                           Useful for quick testing (e.g., 100 users).
        """
        self.interaction_dir = interaction_dir
        self.min_rating_threshold = min_rating_threshold
        self.num_similar_users = num_similar_users
        self.max_test_users = max_test_users
        
        # Load data
        self.data_loader = CSVDataLoader(interaction_dir)
        self.data_loader.load_all(min_rating_threshold)
        
        # Initialize recommenders
        self.cf_recommender = CFRecommender(
            train_ratings=self.data_loader.train_ratings,
            all_recipes=self.data_loader.all_recipes,
            user_rated_in_train=self.data_loader.user_rated_in_train,
            num_similar_users=num_similar_users,
        )
        
        self.cbf_recommender = CBFRecommender(
            train_ratings=self.data_loader.train_ratings,
            recipe_ingredients=self.data_loader.recipe_ingredients,
            all_recipes=self.data_loader.all_recipes,
            user_rated_in_train=self.data_loader.user_rated_in_train,
            user_liked_in_train=self.data_loader.user_liked_in_train,
            min_rating_threshold=min_rating_threshold,
        )
        
        self.popular_recommender = PopularRecommender(
            train_ratings=self.data_loader.train_ratings,
            all_recipes=self.data_loader.all_recipes,
            user_rated_in_train=self.data_loader.user_rated_in_train,
        )
        
        # Metrics calculator
        self.metrics_calc = MetricsCalculator()
    
    def evaluate_method(
        self,
        method: str,
        k: int = 10,
    ) -> EvalMetrics:
        """Evaluate a single recommendation method with detailed logging.
        
        Args:
            method: One of 'cf', 'cbf_jaccard', 'popular'.
            k: Number of recommendations.
            
        Returns:
            EvalMetrics with aggregated scores.
        """
        
        method_names = {
            "cf": "CF (Cosine)",
            "cbf_jaccard": "CBF (Jaccard)",
            "popular": "Popular Baseline",
        }
        
        method_name = method_names.get(method, method)
        
        logger.info("=" * 80)
        logger.info(f"Starting evaluation: {method_name}")
        logger.info("=" * 80)
        
        start_time = time.time()
        precisions = []
        recalls = []
        f1s = []
        ndcgs = []
        mrrs = []
        all_recommended_items: set[str] = set()
        
        # Step 1: Filter test users with relevant items
        logger.info("Step 1: Filtering test users with relevant items...")
        filter_start = time.time()
        test_users_with_relevant = []
        
        # Debug: Check how many test recipes have ingredients
        all_test_recipe_ids = set()
        test_recipes_with_ingredients = set()
        for user_id, ratings in self.data_loader.test_ratings.items():
            for recipe_id, rating in ratings:
                if rating >= self.min_rating_threshold:
                    all_test_recipe_ids.add(recipe_id)
                    if recipe_id in self.data_loader.recipe_ingredients:
                        test_recipes_with_ingredients.add(recipe_id)
        
        if all_test_recipe_ids:
            match_rate = 100 * len(test_recipes_with_ingredients) / len(all_test_recipe_ids)
            logger.info(
                f"  Test set analysis: {len(all_test_recipe_ids)} unique recipes in test set, "
                f"{len(test_recipes_with_ingredients)} ({match_rate:.1f}%) have ingredients"
            )
            if match_rate < 50:
                logger.warning(
                    f"  WARNING: Less than 50% of test recipes have ingredients! "
                    f"This will cause low/zero metrics for CBF. "
                    f"Check if recipe_id (interactions) matches id (PP_recipes)."
                )
        
        for user_id, ratings in self.data_loader.test_ratings.items():
            relevant_items = {
                recipe_id for recipe_id, rating in ratings
                if rating >= self.min_rating_threshold
            }
            if relevant_items:
                test_users_with_relevant.append((user_id, relevant_items))
        
        filter_time = time.time() - filter_start
        logger.info(f"  ✓ Found {len(test_users_with_relevant)} users with relevant items ({filter_time:.2f}s)")
        
        if not test_users_with_relevant:
            logger.warning(f"No users with relevant items for method {method}")
            return EvalMetrics(method_name=method_name, k=k)
        
        # Limit number of test users if specified (for quick testing)
        original_count = len(test_users_with_relevant)
        if self.max_test_users is not None and self.max_test_users > 0:
            test_users_with_relevant = test_users_with_relevant[:self.max_test_users]
            logger.info(
                f"  Limiting to {len(test_users_with_relevant)} users (from {original_count} total) "
                f"for quick testing (max_test_users={self.max_test_users})"
            )
        
        # Step 2: Generate recommendations and compute metrics
        logger.info(f"Step 2: Generating recommendations for {len(test_users_with_relevant)} users...")
        logger.info(f"  Progress: 0/{len(test_users_with_relevant)} users (0.0%)")
        
        rec_start_time = time.time()
        last_log_time = rec_start_time
        users_with_recs = 0
        users_without_recs = 0
        
        for idx, (user_id, relevant_items) in enumerate(test_users_with_relevant, 1):
            try:
                # Log progress every 10% or every 30 seconds
                current_time = time.time()
                if idx % max(1, len(test_users_with_relevant) // 10) == 0 or (current_time - last_log_time) >= 30:
                    progress = (idx / len(test_users_with_relevant)) * 100
                    elapsed = current_time - rec_start_time
                    avg_time_per_user = elapsed / idx
                    remaining_users = len(test_users_with_relevant) - idx
                    eta = avg_time_per_user * remaining_users
                    logger.info(
                        f"  Progress: {idx}/{len(test_users_with_relevant)} users ({progress:.1f}%) | "
                        f"Elapsed: {elapsed:.1f}s | ETA: {eta:.1f}s | "
                        f"Avg: {avg_time_per_user:.3f}s/user"
                    )
                    last_log_time = current_time
                
                # Generate recommendations
                rec_gen_start = time.time()
                if method == "cf":
                    recommendations = self.cf_recommender.recommend(user_id, k)
                elif method == "cbf_jaccard":
                    recommendations = self.cbf_recommender.recommend_jaccard(user_id, k)
                elif method == "popular":
                    recommendations = self.popular_recommender.recommend(user_id, k)
                else:
                    logger.warning(f"Unknown method: {method}")
                    continue
                
                rec_gen_time = time.time() - rec_gen_start
                
                if not recommendations:
                    users_without_recs += 1
                    # Debug: Log first few users without recommendations
                    if users_without_recs <= 3:
                        logger.warning(
                            f"[DEBUG] User {user_id} ({method}): No recommendations. "
                            f"Relevant items in test: {len(relevant_items)} (sample: {list(relevant_items)[:3]})"
                        )
                    continue
                
                users_with_recs += 1
                
                # Extract recommended recipe IDs
                rec_ids = [recipe_id for recipe_id, _ in recommendations]
                
                # Debug: Log first few examples to check ID matching
                if users_with_recs <= 3 or idx <= 3:
                    hits = [rid for rid in rec_ids if rid in relevant_items]
                    logger.info(
                        f"[DEBUG] User {user_id} ({method}): "
                        f"{len(rec_ids)} recommendations, {len(relevant_items)} relevant items, "
                        f"{len(hits)} hits"
                    )
                    logger.info(f"  Top 5 recommendations: {rec_ids[:5]}")
                    logger.info(f"  Relevant items (sample 5): {list(relevant_items)[:5]}")
                    
                    # Check if relevant items have ingredients (for CBF)
                    if method == "cbf_jaccard" and relevant_items:
                        rel_with_ingr = [
                            rid for rid in relevant_items 
                            if rid in self.data_loader.recipe_ingredients and self.data_loader.recipe_ingredients[rid]
                        ]
                        logger.info(
                            f"  Relevant items with ingredients: {len(rel_with_ingr)}/{len(relevant_items)} "
                            f"({100*len(rel_with_ingr)/max(1,len(relevant_items)):.1f}%)"
                        )
                        if rel_with_ingr:
                            logger.info(f"    Sample: {rel_with_ingr[:3]}")
                        else:
                            logger.warning(
                                f"    WARNING: None of the relevant items have ingredients! "
                                f"CBF cannot recommend test items without ingredients."
                            )
                    
                    if hits:
                        logger.info(f"  ✓ MATCHES FOUND: {hits}")
                    else:
                        logger.warning(f"  ✗ NO MATCHES! Checking why...")
                        # Check ID types and formats
                        if rec_ids and relevant_items:
                            sample_rec = rec_ids[0]
                            sample_rel = list(relevant_items)[0]
                            logger.warning(
                                f"    Recommendation ID: type={type(sample_rec)}, value='{sample_rec}' "
                                f"(len={len(str(sample_rec))})"
                            )
                            logger.warning(
                                f"    Relevant ID: type={type(sample_rel)}, value='{sample_rel}' "
                                f"(len={len(str(sample_rel))})"
                            )
                            # Check if they match as strings
                            rec_str_set = {str(rid) for rid in rec_ids}
                            rel_str_set = {str(rid) for rid in relevant_items}
                            str_hits = rec_str_set & rel_str_set
                            if str_hits:
                                logger.warning(f"    BUT found {len(str_hits)} matches when comparing as strings!")
                                logger.warning(f"    This indicates type mismatch - IDs should be normalized to same type")
                            else:
                                # Check if relevant items are in candidate set
                                if method == "cbf_jaccard":
                                    user_rated = self.cbf_recommender.user_rated_in_train.get(user_id, set())
                                    candidates = self.cbf_recommender.all_recipes - user_rated
                                    rel_in_candidates = [rid for rid in relevant_items if rid in candidates]
                                    logger.warning(
                                        f"    Relevant items in candidate set: {len(rel_in_candidates)}/{len(relevant_items)} "
                                        f"({100*len(rel_in_candidates)/max(1,len(relevant_items)):.1f}%)"
                                    )
                                    if rel_in_candidates:
                                        rel_with_ingr_in_candidates = [
                                            rid for rid in rel_in_candidates
                                            if rid in self.data_loader.recipe_ingredients and self.data_loader.recipe_ingredients[rid]
                                        ]
                                        logger.warning(
                                            f"    Among candidates, {len(rel_with_ingr_in_candidates)} have ingredients"
                                        )
                                        
                                        # Check similarity scores of relevant items
                                        liked_recipes = self.cbf_recommender.user_liked_in_train.get(user_id, set())
                                        user_profile_ingredients: set[int] = set()
                                        for liked_rid in liked_recipes:
                                            if liked_rid in self.cbf_recommender.recipe_ingredients:
                                                user_profile_ingredients.update(self.cbf_recommender.recipe_ingredients[liked_rid])
                                        
                                        if user_profile_ingredients:
                                            rel_similarities = []
                                            for rel_rid in rel_with_ingr_in_candidates[:3]:  # Check first 3
                                                if rel_rid in self.cbf_recommender.recipe_ingredients:
                                                    rel_ingr = self.cbf_recommender.recipe_ingredients[rel_rid]
                                                    sim = self.cbf_recommender._jaccard_similarity(user_profile_ingredients, rel_ingr)
                                                    rel_similarities.append((rel_rid, sim))
                                            
                                            if rel_similarities:
                                                logger.warning(
                                                    f"    Similarity scores of relevant items: {rel_similarities}"
                                                )
                                                # Check if they would be in top-k
                                                top_k_min_sim = recommendations[-1][1] if len(recommendations) >= k else 0.0
                                                top_k_max_sim = recommendations[0][1] if recommendations else 0.0
                                                rel_above_threshold = [rid for rid, sim in rel_similarities if sim >= top_k_min_sim]
                                                logger.warning(
                                                    f"    Top-{k} similarity range: [{top_k_min_sim:.6f}, {top_k_max_sim:.6f}], "
                                                    f"relevant items >= min: {len(rel_above_threshold)}/{len(rel_similarities)}"
                                                )
                                                if rel_above_threshold:
                                                    logger.warning(
                                                        f"      SHOULD BE RECOMMENDED but weren't! Possible bug in recommend logic!"
                                                    )
                                                else:
                                                    logger.warning(
                                                        f"      Relevant items have lower similarity than top-{k} - this is normal in offline evaluation"
                                                    )
                
                # Track recommended items for coverage
                all_recommended_items.update(rec_ids)
                
                # Compute metrics
                precision = self.metrics_calc.precision_at_k(rec_ids, relevant_items, k)
                recall = self.metrics_calc.recall_at_k(rec_ids, relevant_items, k)
                f1 = self.metrics_calc.f1_at_k(rec_ids, relevant_items, k)
                ndcg = self.metrics_calc.ndcg_at_k(rec_ids, relevant_items, k)
                mrr = self.metrics_calc.mrr(rec_ids, relevant_items, k)
                
                precisions.append(precision)
                recalls.append(recall)
                f1s.append(f1)
                ndcgs.append(ndcg)
                mrrs.append(mrr)
                
            except Exception as e:
                logger.warning(f"Error evaluating user {user_id} with {method}: {e}", exc_info=True)
                users_without_recs += 1
                continue
        
        rec_time = time.time() - rec_start_time
        logger.info(
            f"  ✓ Completed: {users_with_recs} users with recommendations, "
            f"{users_without_recs} users without recommendations ({rec_time:.2f}s)"
        )
        
        if not precisions:
            logger.warning(f"No users evaluated for method {method}")
            total_time = time.time() - start_time
            logger.info(f"Total time: {total_time:.2f}s")
            return EvalMetrics(method_name=method_name, k=k)
        
        # Step 3: Compute aggregated metrics
        logger.info("Step 3: Computing aggregated metrics...")
        metrics_start = time.time()
        
        avg_precision = sum(precisions) / len(precisions)
        avg_recall = sum(recalls) / len(recalls)
        avg_f1 = sum(f1s) / len(f1s)
        avg_ndcg = sum(ndcgs) / len(ndcgs)
        avg_mrr = sum(mrrs) / len(mrrs)
        
        # Compute coverage
        coverage = self.metrics_calc.coverage(all_recommended_items, self.data_loader.all_recipes)
        
        metrics_time = time.time() - metrics_start
        logger.info(f"  ✓ Computed metrics ({metrics_time:.2f}s)")
        
        # Summary
        total_time = time.time() - start_time
        logger.info("-" * 80)
        logger.info(f"Results for {method_name}:")
        logger.info(f"  Users evaluated: {len(precisions)}")
        logger.info(f"  Precision@{k}: {avg_precision:.4f}")
        logger.info(f"  Recall@{k}:    {avg_recall:.4f}")
        logger.info(f"  F1@{k}:        {avg_f1:.4f}")
        logger.info(f"  NDCG@{k}:      {avg_ndcg:.4f}")
        logger.info(f"  MRR:           {avg_mrr:.4f}")
        logger.info(f"  Coverage:      {coverage:.4f}")
        logger.info(f"  Total time:    {total_time:.2f}s ({total_time/60:.2f} minutes)")
        logger.info("=" * 80)
        
        return EvalMetrics(
            method_name=method_name,
            precision_at_k=avg_precision,
            recall_at_k=avg_recall,
            f1_at_k=avg_f1,
            ndcg_at_k=avg_ndcg,
            mrr=avg_mrr,
            coverage=coverage,
            num_users_evaluated=len(precisions),
            k=k,
        )
    
    def run_comparison(self, k: int = 10, methods: list[str] | None = None) -> list[EvalMetrics]:
        """Run evaluation on all methods with comprehensive logging.
        
        Args:
            k: Number of recommendations.
            methods: List of methods to evaluate. If None, evaluates all methods.
                    Options: 'cf', 'cbf_jaccard', 'popular'
            
        Returns:
            List of EvalMetrics for each method.
        """
        logger.info("\n" + "=" * 80)
        logger.info("STARTING CSV-BASED EVALUATION")
        logger.info("=" * 80)
        logger.info(f"Configuration:")
        logger.info(f"  - Top-K: {k}")
        logger.info(f"  - Min Rating Threshold: {self.min_rating_threshold}")
        logger.info(f"  - Num Similar Users (CF): {self.num_similar_users}")
        logger.info(f"  - Total Test Users: {len(self.data_loader.test_ratings)}")
        if self.max_test_users is not None:
            logger.info(f"  - Max Test Users (limit): {self.max_test_users} (for quick testing)")
        logger.info(f"  - Total Recipes: {len(self.data_loader.all_recipes)}")
        logger.info("=" * 80)
        
        method_names = {
            "cf": "CF (Cosine)",
            "cbf_jaccard": "CBF (Jaccard)",
            "popular": "Popular Baseline",
        }
        
        # Default: Evaluate faster methods first (CBF, Popular) before CF (slow)
        if methods is None:
            methods = ["cbf_jaccard", "popular", "cf"]
        else:
            # Validate methods
            valid_methods = {"cf", "cbf_jaccard", "popular"}
            invalid = set(methods) - valid_methods
            if invalid:
                raise ValueError(f"Invalid methods: {invalid}. Valid options: {valid_methods}")
        
        logger.info(f"Methods to evaluate: {[method_names.get(m, m) for m in methods]}")
        logger.info("=" * 80)
        
        overall_start = time.time()
        results = []
        
        for method_idx, method in enumerate(methods, 1):
            logger.info(f"\n[{method_idx}/{len(methods)}] Evaluating {method_names[method]}...")
            method_start = time.time()
            metrics = self.evaluate_method(method, k)
            results.append(metrics)
            method_time = time.time() - method_start
            logger.info(f"  ✓ Completed {method_names[method]} in {method_time:.2f}s ({method_time/60:.2f} minutes)")
            logger.info(f"    - {metrics.num_users_evaluated} users evaluated")
        
        overall_time = time.time() - overall_start
        logger.info("\n" + "=" * 80)
        logger.info("EVALUATION COMPLETE")
        logger.info("=" * 80)
        logger.info(f"Total evaluation time: {overall_time:.2f}s ({overall_time/60:.2f} minutes)")
        logger.info(f"Average time per method: {overall_time/len(methods):.2f}s")
        logger.info("=" * 80)
        
        return results
    
    def print_results_table(self, results: list[EvalMetrics], k: int) -> None:
        """Print formatted results table.
        
        Args:
            results: List of evaluation metrics.
            k: Value of K used.
        """
        print("\n" + "=" * 100)
        print(f"EVALUATION RESULTS (k={k})")
        print("=" * 100)
        print(
            f"{'Method':<20} {'Precision@K':<15} {'Recall@K':<15} {'F1@K':<15} "
            f"{'NDCG@K':<15} {'MRR':<15} {'Coverage':<15} {'Users':<10}"
        )
        print("-" * 100)
        
        for r in results:
            print(
                f"{r.method_name:<20} "
                f"{r.precision_at_k:<15.4f} "
                f"{r.recall_at_k:<15.4f} "
                f"{r.f1_at_k:<15.4f} "
                f"{r.ndcg_at_k:<15.4f} "
                f"{r.mrr:<15.4f} "
                f"{r.coverage:<15.4f} "
                f"{r.num_users_evaluated:<10}"
            )
        
        print("=" * 100)
        
        # Summary
        if results:
            best_precision = max(results, key=lambda x: x.precision_at_k)
            best_recall = max(results, key=lambda x: x.recall_at_k)
            best_f1 = max(results, key=lambda x: x.f1_at_k)
            best_ndcg = max(results, key=lambda x: x.ndcg_at_k)
            best_mrr = max(results, key=lambda x: x.mrr)
            best_coverage = max(results, key=lambda x: x.coverage)
            
            print("\nBest Methods:")
            print(f"  Best Precision@{k}: {best_precision.method_name} = {best_precision.precision_at_k:.4f}")
            print(f"  Best Recall@{k}:    {best_recall.method_name} = {best_recall.recall_at_k:.4f}")
            print(f"  Best F1@{k}:        {best_f1.method_name} = {best_f1.f1_at_k:.4f}")
            print(f"  Best NDCG@{k}:      {best_ndcg.method_name} = {best_ndcg.ndcg_at_k:.4f}")
            print(f"  Best MRR:           {best_mrr.method_name} = {best_mrr.mrr:.4f}")
            print(f"  Best Coverage:      {best_coverage.method_name} = {best_coverage.coverage:.4f}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="CSV-based evaluation for food recommendation system"
    )
    parser.add_argument(
        "-k", "--top-k",
        type=int,
        default=10,
        dest="top_k",
        help="Number of recommendations to evaluate (default: 10)",
    )
    parser.add_argument(
        "--k",
        type=int,
        help="Alias for --top-k (same as -k or --top-k)",
    )
    parser.add_argument(
        "--min-rating",
        type=float,
        default=4.0,
        help="Minimum rating to consider as relevant (default: 4.0)",
    )
    parser.add_argument(
        "--interaction-dir",
        type=str,
        default="interaction",
        help="Path to interaction directory (default: interaction)",
    )
    parser.add_argument(
        "--num-similar-users",
        type=int,
        default=20,
        help="Number of similar users for CF (default: 20)",
    )
    parser.add_argument(
        "--methods",
        type=str,
        nargs="+",
        choices=["cf", "cbf_jaccard", "popular"],
        default=None,
        help="Methods to evaluate (default: all - cbf_jaccard, popular, cf in that order). "
             "Use --methods cbf_jaccard to only evaluate CBF.",
    )
    parser.add_argument(
        "--max-test-users",
        type=int,
        default=None,
        help="Maximum number of test users to evaluate (default: None = all). "
             "Useful for quick testing, e.g., --max-test-users 100",
    )
    
    args = parser.parse_args()
    
    # Handle --k alias
    top_k = args.k if args.k is not None else args.top_k
    
    # Run evaluation
    evaluator = CSVEvaluator(
        interaction_dir=args.interaction_dir,
        min_rating_threshold=args.min_rating,
        num_similar_users=args.num_similar_users,
        max_test_users=args.max_test_users,
    )
    
    # If methods specified, use them; otherwise use default order (CBF, Popular, CF)
    if args.methods:
        methods = args.methods
        logger.info(f"Evaluating only specified methods: {methods}")
    else:
        methods = None  # Will use default order: cbf_jaccard, popular, cf
    
    results = evaluator.run_comparison(k=top_k, methods=methods)
    evaluator.print_results_table(results, top_k)


if __name__ == "__main__":
    main()

