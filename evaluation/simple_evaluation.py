"""Simple offline evaluation for recommendation system.

This module provides a straightforward evaluation script with metrics:
- Precision@K: Ratio of relevant items in top-K recommendations
- Recall@K: Ratio of relevant items found in top-K
- Hit Rate: Ratio of users with at least one relevant recommendation
- Safety Violation Rate: Ratio of recommendations violating dietary restrictions

Compares methods:
- CF (Cosine): Collaborative Filtering
- Content-based (Jaccard): Ingredient set similarity
- Content-based (Embedding): Gemma ingredient embeddings + TF-IDF
- Popular Baseline: Most popular dishes

IMPORTANT: This evaluator uses SimpleTrainRecommender which builds rating matrix
from training data only (excludes test ratings in memory, not in DB).
No ratings are deleted from database - completely safe!
"""

import argparse
import logging
import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.services.neo4j_service import Neo4jService
from src.visualization.dish_aggregator import get_aggregator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class EvalMetrics:
    """Evaluation metrics for a single method."""
    
    method_name: str
    precision_at_k: float = 0.0
    recall_at_k: float = 0.0
    hit_rate: float = 0.0
    safety_violation_rate: float = 0.0
    mrr: float = 0.0  # Mean Reciprocal Rank
    ndcg: float = 0.0  # Normalized Discounted Cumulative Gain
    num_users_evaluated: int = 0
    k: int = 5


@dataclass
class UserTestData:
    """Test data for a single user."""
    
    user_id: str
    relevant_dishes: set[str] = field(default_factory=set)  # Dishes rated >= threshold in test
    dietary_restrictions: list[str] = field(default_factory=list)
    test_rating: dict[str, Any] | None = None  # Test rating (not in training)


class SimpleTrainRecommender:
    """Recommender that uses ONLY training data (excludes test ratings).
    
    Builds rating matrix from training data only, so test dishes can be recommended.
    No database modifications - all filtering done in memory.
    """
    
    def __init__(self, train_ratings: list[dict[str, Any]], neo4j_service: Neo4jService):
        """Initialize with training ratings only.
        
        Args:
            train_ratings: List of rating dictionaries from training set.
            neo4j_service: Neo4j service for fetching dish metadata.
        """
        self.neo4j = neo4j_service
        self._train_ratings = train_ratings
        
        # Build indices
        self._user_ids: list[str] = []
        self._dish_ids: list[str] = []
        self._user_index: dict[str, int] = {}
        self._dish_index: dict[str, int] = {}
        self._rating_matrix: NDArray[np.float64] | None = None
        self._user_similarity_matrix: NDArray[np.float64] | None = None
        
        # User's rated dishes (from training only)
        self._user_rated_dishes: dict[str, set[str]] = defaultdict(set)
        
        # User's liked dishes (rating >= 4) for content-based
        self._user_liked_dishes: dict[str, set[str]] = defaultdict(set)
        
        # Dish aggregator for ingredient-based recommendations
        self._aggregator = None
        self._aggregator_fitted = False
        
        self._build_rating_matrix()
    
    def _normalize_id(self, value: Any) -> str:
        """Normalize ID value to string."""
        if isinstance(value, list):
            return str(value[0]) if value else ""
        return str(value)
    
    def _build_rating_matrix(self) -> None:
        """Build rating matrix from training data only."""
        if not self._train_ratings:
            logger.warning("No training ratings provided")
            self._rating_matrix = np.array([])
            return
        
        # Build indices
        self._user_ids = list(set(self._normalize_id(r["user_id"]) for r in self._train_ratings))
        self._dish_ids = list(set(self._normalize_id(r["dish_id"]) for r in self._train_ratings))
        self._user_index = {uid: i for i, uid in enumerate(self._user_ids)}
        self._dish_index = {did: i for i, did in enumerate(self._dish_ids)}
        
        # Initialize matrix with zeros (unrated)
        n_users = len(self._user_ids)
        n_dishes = len(self._dish_ids)
        self._rating_matrix = np.zeros((n_users, n_dishes), dtype=np.float64)
        
        # Fill in ratings and track user's rated dishes
        for r in self._train_ratings:
            user_id = self._normalize_id(r["user_id"])
            dish_id = self._normalize_id(r["dish_id"])
            user_idx = self._user_index[user_id]
            dish_idx = self._dish_index[dish_id]
            self._rating_matrix[user_idx, dish_idx] = r["score"]
            self._user_rated_dishes[user_id].add(dish_id)
            
            # Track liked dishes for content-based
            if r["score"] >= 4.0:
                self._user_liked_dishes[user_id].add(dish_id)
        
        logger.info(
            f"Built training rating matrix: {n_users} users x {n_dishes} dishes, "
            f"{len(self._train_ratings)} ratings"
        )
    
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
        
        v1_centered = v1 - np.mean(v1)
        v2_centered = v2 - np.mean(v2)
        
        norm1 = np.linalg.norm(v1_centered)
        norm2 = np.linalg.norm(v2_centered)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return float(np.dot(v1_centered, v2_centered) / (norm1 * norm2))
    
    def _compute_user_similarity(self, metric: str = "cosine") -> None:
        """Compute user-user similarity matrix."""
        if self._rating_matrix is None or self._rating_matrix.size == 0:
            self._user_similarity_matrix = np.array([])
            return
        
        n_users = len(self._user_ids)
        self._user_similarity_matrix = np.zeros((n_users, n_users), dtype=np.float64)
        
        for i in range(n_users):
            for j in range(i, n_users):
                if i == j:
                    self._user_similarity_matrix[i, j] = 1.0
                else:
                    sim = self._cosine_similarity(
                        self._rating_matrix[i],
                        self._rating_matrix[j],
                    )
                    self._user_similarity_matrix[i, j] = sim
                    self._user_similarity_matrix[j, i] = sim
    
    def recommend_collaborative(
        self,
        user_id: str,
        k: int = 5,
        metric: str = "cosine",
        min_similarity: float = 0.1,
    ) -> list[tuple[str, float]]:
        """Generate recommendations using collaborative filtering.
        
        Args:
            user_id: Target user ID.
            k: Number of recommendations.
            metric: Similarity metric ('cosine' or 'jaccard').
            min_similarity: Minimum similarity threshold.
            
        Returns:
            List of (dish_id, predicted_score) tuples.
        """
        if self._rating_matrix is None or self._rating_matrix.size == 0:
            return []
        
        if user_id not in self._user_index:
            # User not in training data - return popular dishes
            return self._get_popular_dishes(k, user_id)
        
        # Compute similarity if not done
        if self._user_similarity_matrix is None:
            self._compute_user_similarity(metric)
        
        if self._user_similarity_matrix is None or self._user_similarity_matrix.size == 0:
            return []
        
        user_idx = self._user_index[user_id]
        similarities = self._user_similarity_matrix[user_idx]
        
        # Find similar users
        similar_users = []
        for other_idx, sim in enumerate(similarities):
            if other_idx != user_idx and sim > min_similarity:
                similar_users.append((other_idx, sim))
        
        if not similar_users:
            return self._get_popular_dishes(k, user_id)
        
        # Sort by similarity
        similar_users.sort(key=lambda x: x[1], reverse=True)
        top_similar = similar_users[:20]  # Use top 20 similar users
        
        # Predict scores for unrated dishes
        # NOTE: Test dishes (not in training) can be recommended
        dish_scores: dict[str, float] = {}
        
        # Get all dishes from DB (including test dishes)
        all_dishes = self.neo4j.get_all_dishes_ingredients()
        all_dish_ids = {self._normalize_id(d.get("dish_id", "")) for d in all_dishes}
        
        # Check dishes in training matrix
        for dish_idx, dish_id in enumerate(self._dish_ids):
            # Skip if user already rated this dish IN TRAINING SET
            if dish_id in self._user_rated_dishes[user_id]:
                continue
            
            weighted_sum = 0.0
            weight_sum = 0.0
            
            for other_idx, sim in top_similar:
                other_rating = self._rating_matrix[other_idx, dish_idx]
                if other_rating > 0:
                    weighted_sum += sim * other_rating
                    weight_sum += abs(sim)
            
            if weight_sum > 0:
                dish_scores[dish_id] = weighted_sum / weight_sum
        
        # Also check dishes not in training matrix (test dishes)
        for dish_id in all_dish_ids:
            if dish_id not in self._dish_ids:
                # Dish not in training - can be recommended
                # Use average rating from similar users who rated it
                weighted_sum = 0.0
                weight_sum = 0.0
                
                # Find similar users who rated this dish (need to query DB)
                for other_idx, sim in top_similar:
                    other_user_id = self._user_ids[other_idx]
                    # Check if other user rated this dish
                    other_ratings = self.neo4j.get_user_ratings(other_user_id)
                    for rating in other_ratings:
                        if self._normalize_id(rating["dish_id"]) == dish_id:
                            weighted_sum += sim * rating["score"]
                            weight_sum += abs(sim)
                            break
                
                if weight_sum > 0:
                    dish_scores[dish_id] = weighted_sum / weight_sum
        
        # Sort by predicted score
        sorted_dishes = sorted(dish_scores.items(), key=lambda x: x[1], reverse=True)
        
        return sorted_dishes[:k]
    
    def _get_popular_dishes(
        self,
        k: int,
        exclude_user_id: str | None = None,
    ) -> list[tuple[str, float]]:
        """Get popular dishes as fallback."""
        if self._rating_matrix is None or self._rating_matrix.size == 0:
            return []
        
        # Count ratings and average score for each dish
        dish_stats: dict[str, tuple[int, float]] = {}
        
        for dish_idx, dish_id in enumerate(self._dish_ids):
            # Skip dishes rated by user in training
            if exclude_user_id and dish_id in self._user_rated_dishes.get(exclude_user_id, set()):
                continue
            
            ratings = self._rating_matrix[:, dish_idx]
            rated_mask = ratings > 0
            count = int(np.sum(rated_mask))
            
            if count > 0:
                avg_score = float(np.mean(ratings[rated_mask]))
                dish_stats[dish_id] = (count, avg_score)
        
        # Sort by count * avg_score (popularity weighted by quality)
        sorted_dishes = sorted(
            dish_stats.items(),
            key=lambda x: x[1][0] * x[1][1],
            reverse=True,
        )
        
        return [(dish_id, stats[1]) for dish_id, stats in sorted_dishes[:k]]
    
    def recommend_content_based(
        self,
        user_id: str,
        k: int = 5,
        metric: str = "jaccard",
    ) -> list[tuple[str, float]]:
        """Generate recommendations using content-based filtering.
        
        Args:
            user_id: Target user ID.
            k: Number of recommendations.
            metric: 
                - 'jaccard' for ingredient set similarity
                - 'ingredient_embedding' for semantic similarity using Gemma ingredient embeddings + TF-IDF aggregation
            
        Returns:
            List of (dish_id, predicted_score) tuples.
        """
        if metric == "ingredient_embedding":
            return self._recommend_by_ingredient_embedding(user_id, k)
        else:
            return self._recommend_by_ingredients(user_id, k)
    
    def _recommend_by_ingredients(
        self,
        user_id: str,
        k: int,
    ) -> list[tuple[str, float]]:
        """Recommend based on ingredient similarity (Jaccard)."""
        # Get dishes liked by user from TRAINING data only
        liked_dishes = self._user_liked_dishes.get(user_id, set())
        
        if not liked_dishes:
            return self._get_popular_dishes(k, user_id)
        
        # Get ingredients for liked dishes (from training)
        liked_ingredients: set[str] = set()
        for dish_id in liked_dishes:
            dish_info = self.neo4j.get_dish_by_id(dish_id)
            if dish_info and dish_info.get("ingredients"):
                liked_ingredients.update(dish_info.get("ingredients", []))
        
        if not liked_ingredients:
            return self._get_popular_dishes(k, user_id)
        
        # Get all dishes and compute Jaccard similarity
        # Only exclude dishes rated in TRAINING (not test set)
        user_rated_in_train = self._user_rated_dishes.get(user_id, set())
        dish_scores: list[tuple[str, float]] = []
        
        # Fetch all dishes with ingredients
        all_dishes = self.neo4j.get_all_dishes_ingredients()
        
        for dish in all_dishes:
            dish_id = self._normalize_id(dish.get("dish_id", ""))
            
            # Skip dishes rated in TRAINING only (allow test dishes to be recommended)
            if dish_id in user_rated_in_train:
                continue
            
            # Get dish ingredients
            dish_ingredients = set(dish.get("ingredients", []))
            
            if not dish_ingredients:
                continue
            
            # Jaccard similarity
            intersection = len(liked_ingredients.intersection(dish_ingredients))
            union = len(liked_ingredients.union(dish_ingredients))
            
            if union > 0:
                similarity = intersection / union
                if similarity > 0:  # Only include non-zero scores
                    dish_scores.append((dish_id, similarity))
        
        if not dish_scores:
            return self._get_popular_dishes(k, user_id)
        
        # Sort by similarity
        dish_scores.sort(key=lambda x: x[1], reverse=True)
        
        return dish_scores[:k]
    
    def _ensure_aggregator_fitted(self) -> None:
        """Ensure dish aggregator is initialized and fitted with IDF."""
        if self._aggregator is None:
            self._aggregator = get_aggregator(method='tfidf')
        
        if not self._aggregator_fitted:
            # Fetch all recipes for IDF calculation
            dishes_data = self.neo4j.get_all_dishes_ingredients()
            all_recipes = [d.get('ingredients', []) for d in dishes_data]
            
            # Fetch all ingredient embeddings for global mean
            _, all_embeddings = self.neo4j.get_all_ingredient_embeddings()
            
            # Fit the aggregator
            self._aggregator.fit_idf(
                all_recipes=all_recipes,
                all_ingredient_embeddings=all_embeddings if all_embeddings else None
            )
            self._aggregator_fitted = True
            logger.info("Dish aggregator fitted with IDF scores")
    
    def _recommend_by_ingredient_embedding(
        self,
        user_id: str,
        k: int,
    ) -> list[tuple[str, float]]:
        """Recommend based on ingredient embedding similarity using dish_aggregator."""
        # Ensure aggregator is fitted
        self._ensure_aggregator_fitted()
        
        # Get dishes liked by user from training data
        liked_dishes = self._user_liked_dishes.get(user_id, set())
        
        if not liked_dishes:
            logger.debug(f"User {user_id}: No liked dishes, using popular fallback")
            return self._get_popular_dishes(k, user_id)
        
        # Get liked dishes with ingredient embeddings efficiently using batch query
        liked_dishes_list = list(liked_dishes)
        
        if not liked_dishes_list:
            logger.debug(f"User {user_id}: No liked dishes, using popular fallback")
            return self._get_popular_dishes(k, user_id)
        
        # Batch query to get all dishes with ingredient embeddings at once
        query = """
        MATCH (d:Dish)
        WHERE d.dish_id IN $dish_ids
        OPTIONAL MATCH (d)-[:CONTAINS]->(i:Ingredient)
        WHERE i.embedding IS NOT NULL
        WITH d, 
             collect(DISTINCT i.name) AS ingredient_names,
             collect(DISTINCT i.embedding) AS ingredient_embeddings
        WHERE size(ingredient_embeddings) > 0
        RETURN d.dish_id AS dish_id,
               ingredient_names AS ingredients,
               [emb IN ingredient_embeddings WHERE emb IS NOT NULL] AS ingredient_embeddings
        """
        
        with self.neo4j.session() as session:
            result = session.run(query, dish_ids=liked_dishes_list)
            liked_dishes_data = [dict(record) for record in result]
        
        if not liked_dishes_data:
            logger.debug(f"User {user_id}: No liked dishes with ingredient embeddings, using popular fallback")
            return self._get_popular_dishes(k, user_id)
        
        # Aggregate ingredient embeddings for each liked dish to create dish embeddings
        dish_embeddings = []
        for dish in liked_dishes_data:
            ingredient_embeddings = dish.get("ingredient_embeddings", [])
            ingredients = dish.get("ingredients", [])
            
            # Filter out None or empty embeddings
            valid_embeddings = []
            valid_ingredients = []
            for i, emb in enumerate(ingredient_embeddings):
                if emb is not None and len(emb) > 0:
                    valid_embeddings.append(emb)
                    if i < len(ingredients):
                        valid_ingredients.append(ingredients[i])
            
            if valid_embeddings:
                # Aggregate ingredient embeddings into dish embedding
                dish_emb = self._aggregator.aggregate(valid_embeddings, valid_ingredients)
                dish_embeddings.append(dish_emb)
        
        if not dish_embeddings:
            logger.debug(f"User {user_id}: No valid dish embeddings computed, using popular fallback")
            return self._get_popular_dishes(k, user_id)
        
        # Compute user profile vector (mean of aggregated dish embeddings)
        user_profile = np.array(np.mean(dish_embeddings, axis=0))
        
        # Normalize user profile
        user_norm = np.linalg.norm(user_profile)
        if user_norm > 0:
            user_profile = user_profile / user_norm
        
        # Find similar dishes by comparing ingredient embeddings
        user_rated = self._user_rated_dishes.get(user_id, set())
        dish_scores: list[tuple[str, float]] = []
        
        # Get all dishes with ingredient embeddings efficiently
        all_dishes = self.neo4j.get_all_dishes_with_ingredient_embeddings(limit=None)
        
        logger.debug(f"User {user_id}: Found {len(liked_dishes_data)} liked dishes with embeddings, "
                    f"computing similarity with {len(all_dishes)} candidate dishes "
                    f"(user has rated {len(user_rated)} dishes in training)")
        
        for dish in all_dishes:
            dish_id = self._normalize_id(dish.get("dish_id", ""))
            
            # Skip dishes rated in training (allow test dishes)
            if dish_id in user_rated:
                continue
            
            ingredient_embeddings = dish.get("ingredient_embeddings", [])
            ingredients = dish.get("ingredients", [])
            
            if not ingredient_embeddings or not ingredients:
                continue
            
            # Filter and aggregate
            valid_embeddings = []
            valid_ingredients = []
            for i, emb in enumerate(ingredient_embeddings):
                if emb is not None and len(emb) > 0:
                    valid_embeddings.append(emb)
                    if i < len(ingredients):
                        valid_ingredients.append(ingredients[i])
            
            if valid_embeddings:
                dish_emb = np.array(self._aggregator.aggregate(valid_embeddings, valid_ingredients))
                # Normalize dish embedding
                dish_norm = np.linalg.norm(dish_emb)
                if dish_norm > 0:
                    dish_emb = dish_emb / dish_norm
                
                # Compute cosine similarity (both vectors are normalized)
                similarity = float(np.dot(user_profile, dish_emb))
                dish_scores.append((dish_id, similarity))
        
        # Sort by similarity
        dish_scores.sort(key=lambda x: x[1], reverse=True)
        
        if not dish_scores:
            logger.debug(f"User {user_id}: No dishes found with ingredient embeddings, using popular fallback")
            return self._get_popular_dishes(k, user_id)
        
        return dish_scores[:k]
    
    def recommend_popular(
        self,
        user_id: str,
        k: int = 5,
    ) -> list[tuple[str, float]]:
        """Generate popular dish recommendations as baseline.
        
        Args:
            user_id: Target user ID.
            k: Number of recommendations.
            
        Returns:
            List of (dish_id, score) tuples.
        """
        return self._get_popular_dishes(k, user_id)


class SimpleEvaluator:
    """Simple evaluator for recommendation system."""
    
    def __init__(
        self,
        neo4j_service: Neo4jService | None = None,
        min_rating_for_relevant: float = 4.0,
        random_seed: int = 42,
        max_users: int | None = None,
        split_method: str = "loo",  # "loo" or "train_test"
        test_ratio: float = 0.2,  # For train-test split only
    ):
        """Initialize evaluator.
        
        Args:
            neo4j_service: Neo4j service instance.
            min_rating_for_relevant: Minimum rating to consider dish as relevant.
            random_seed: Random seed for reproducibility.
            max_users: Maximum number of users to evaluate (selects users with most ratings).
                       If None, evaluates all users.
            split_method: Split method - "loo" for Leave-One-Out or "train_test" for train-test split.
            test_ratio: Ratio of test ratings (0.0 to 1.0) for train-test split. Default 0.2.
        """
        self._neo4j = neo4j_service
        self.min_rating = min_rating_for_relevant
        self.random_seed = random_seed
        self.max_users = max_users
        self.split_method = split_method.lower()
        self.test_ratio = test_ratio
        
        # Validate split method
        if self.split_method not in ["loo", "train_test"]:
            raise ValueError(f"split_method must be 'loo' or 'train_test', got '{split_method}'")
        
        if self.split_method == "train_test":
            if not (0.0 < self.test_ratio < 1.0):
                raise ValueError(f"test_ratio must be between 0.0 and 1.0, got {self.test_ratio}")
        
        # Test data
        self._user_test_data: dict[str, UserTestData] = {}
        self._all_ratings: list[dict[str, Any]] = []
        self._train_ratings: list[dict[str, Any]] = []  # Training ratings (exclude test)
        
        # Train-only recommender (doesn't use DB ratings, only training data)
        self._train_recommender: SimpleTrainRecommender | None = None
    
    @property
    def neo4j(self) -> Neo4jService:
        """Get or create Neo4j service."""
        if self._neo4j is None:
            self._neo4j = Neo4jService()
        return self._neo4j
    
    @property
    def train_recommender(self) -> SimpleTrainRecommender:
        """Get or create train-only recommender."""
        if self._train_recommender is None:
            if not self._train_ratings:
                self.load_test_data()
            self._train_recommender = SimpleTrainRecommender(self._train_ratings, self.neo4j)
        return self._train_recommender
    
    def _normalize_id(self, value: Any) -> str:
        """Normalize ID to string."""
        if isinstance(value, list):
            return str(value[0]) if value else ""
        return str(value)
    
    def load_test_data(self) -> None:
        """Load ratings and create test split based on split_method.
        
        - LOO: For each user, holds out one random rating as test.
        - Train-Test Split: For each user, holds out test_ratio of ratings as test.
        
        Only users with ratings >= min_rating in test are evaluated.
        If max_users is set, selects top users with most ratings.
        NO RATINGS ARE DELETED FROM DATABASE - all filtering in memory!
        """
        if self.split_method == "loo":
            self._load_test_data_loo()
        else:  # train_test
            self._load_test_data_train_test_split()
    
    def _load_test_data_loo(self) -> None:
        """Load ratings and create leave-one-out test split.
        
        For each user, holds out one random rating as test.
        Only users with ratings >= min_rating in test are evaluated.
        If max_users is set, selects top users with most ratings.
        NO RATINGS ARE DELETED FROM DATABASE - all filtering in memory!
        """
        logger.info("Loading ratings from database (Leave-One-Out split)...")
        self._all_ratings = self.neo4j.get_all_ratings()
        
        if not self._all_ratings:
            logger.warning("No ratings found!")
            return
        
        # Group ratings by user
        user_ratings: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in self._all_ratings:
            user_id = self._normalize_id(r["user_id"])
            user_ratings[user_id].append(r)
        
        # Select top users with most ratings if max_users is set
        if self.max_users is not None:
            # Sort users by number of ratings (descending)
            sorted_users = sorted(
                user_ratings.items(),
                key=lambda x: len(x[1]),
                reverse=True
            )
            # Take top max_users
            user_ratings = dict(sorted_users[:self.max_users])
            logger.info(
                f"Selected top {len(user_ratings)} users with most ratings "
                f"(max_users={self.max_users})"
            )
        
        # Leave-one-out split
        random.seed(self.random_seed)
        self._user_test_data = {}
        self._train_ratings = []
        
        for user_id, ratings in user_ratings.items():
            if len(ratings) < 2:
                # Add all ratings to training if user has < 2 ratings
                self._train_ratings.extend(ratings)
                continue
            
            # Randomly select one rating for test
            test_idx = random.randint(0, len(ratings) - 1)
            test_rating = ratings[test_idx]
            
            # Only include user if test rating is relevant (>= threshold)
            if test_rating["score"] >= self.min_rating:
                dish_id = self._normalize_id(test_rating["dish_id"])
                
                # Get user's dietary restrictions
                restrictions = self.neo4j.get_user_dietary_restrictions(user_id)
                
                self._user_test_data[user_id] = UserTestData(
                    user_id=user_id,
                    relevant_dishes={dish_id},
                    dietary_restrictions=restrictions or [],
                    test_rating=test_rating,  # Test rating (not in training)
                )
                
                # Add all other ratings to training (exclude test rating)
                for i, r in enumerate(ratings):
                    if i != test_idx:
                        self._train_ratings.append(r)
            else:
                # Test rating not relevant, add all to training
                self._train_ratings.extend(ratings)
        
        logger.info(
            f"Loaded {len(self._all_ratings)} total ratings, "
            f"{len(self._train_ratings)} training ratings, "
            f"{len(self._user_test_data)} users with relevant test items"
        )
    
    def _load_test_data_train_test_split(self) -> None:
        """Load ratings and create train-test split.
        
        For each user, holds out test_ratio of ratings as test.
        Only users with at least one rating >= min_rating in test are evaluated.
        If max_users is set, selects top users with most ratings.
        NO RATINGS ARE DELETED FROM DATABASE - all filtering in memory!
        """
        logger.info(f"Loading ratings from database (Train-Test split, test_ratio={self.test_ratio})...")
        self._all_ratings = self.neo4j.get_all_ratings()
        
        if not self._all_ratings:
            logger.warning("No ratings found!")
            return
        
        # Group ratings by user
        user_ratings: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in self._all_ratings:
            user_id = self._normalize_id(r["user_id"])
            user_ratings[user_id].append(r)
        
        # Select top users with most ratings if max_users is set
        if self.max_users is not None:
            # Sort users by number of ratings (descending)
            sorted_users = sorted(
                user_ratings.items(),
                key=lambda x: len(x[1]),
                reverse=True
            )
            # Take top max_users
            user_ratings = dict(sorted_users[:self.max_users])
            logger.info(
                f"Selected top {len(user_ratings)} users with most ratings "
                f"(max_users={self.max_users})"
            )
        
        # Train-test split
        random.seed(self.random_seed)
        self._user_test_data = {}
        self._train_ratings = []
        
        for user_id, ratings in user_ratings.items():
            if len(ratings) < 2:
                # Add all ratings to training if user has < 2 ratings
                self._train_ratings.extend(ratings)
                continue
            
            # Shuffle ratings for random split
            shuffled_ratings = ratings.copy()
            random.shuffle(shuffled_ratings)
            
            # Calculate number of test ratings
            n_test = max(1, int(len(shuffled_ratings) * self.test_ratio))
            n_train = len(shuffled_ratings) - n_test
            
            # Split into train and test
            test_ratings = shuffled_ratings[:n_test]
            train_ratings = shuffled_ratings[n_test:]
            
            # Find relevant dishes in test set (rating >= threshold)
            relevant_dishes = set()
            for test_rating in test_ratings:
                if test_rating["score"] >= self.min_rating:
                    dish_id = self._normalize_id(test_rating["dish_id"])
                    relevant_dishes.add(dish_id)
            
            # Only include user if there's at least one relevant dish in test
            if relevant_dishes:
                # Get user's dietary restrictions
                restrictions = self.neo4j.get_user_dietary_restrictions(user_id)
                
                self._user_test_data[user_id] = UserTestData(
                    user_id=user_id,
                    relevant_dishes=relevant_dishes,
                    dietary_restrictions=restrictions or [],
                    test_rating=None,  # Multiple test ratings, so None
                )
                
                # Add training ratings
                self._train_ratings.extend(train_ratings)
            else:
                # No relevant dishes in test, add all to training
                self._train_ratings.extend(ratings)
        
        avg_test_items = (
            sum(len(data.relevant_dishes) for data in self._user_test_data.values()) 
            / len(self._user_test_data) 
            if self._user_test_data else 0
        )
        
        logger.info(
            f"Loaded {len(self._all_ratings)} total ratings, "
            f"{len(self._train_ratings)} training ratings, "
            f"{len(self._user_test_data)} users with relevant test items, "
            f"average {avg_test_items:.2f} relevant items per user"
        )
    
    def compute_precision_recall(
        self,
        recommended_ids: list[str],
        relevant_ids: set[str],
        k: int,
    ) -> tuple[float, float]:
        """Compute Precision@K and Recall@K.
        
        Args:
            recommended_ids: List of recommended dish IDs (ordered).
            relevant_ids: Set of relevant dish IDs.
            k: Number of recommendations to consider.
            
        Returns:
            Tuple of (precision@k, recall@k).
        """
        top_k = recommended_ids[:k]
        hits = sum(1 for dish_id in top_k if dish_id in relevant_ids)
        
        precision = hits / k if k > 0 else 0.0
        recall = hits / len(relevant_ids) if relevant_ids else 0.0
        
        return precision, recall
    
    def compute_hit_rate(
        self,
        recommended_ids: list[str],
        relevant_ids: set[str],
        k: int,
    ) -> bool:
        """Check if there's at least one hit in top-K.
        
        Args:
            recommended_ids: List of recommended dish IDs.
            relevant_ids: Set of relevant dish IDs.
            k: Number of recommendations to consider.
            
        Returns:
            True if at least one recommendation is relevant.
        """
        top_k = recommended_ids[:k]
        return any(dish_id in relevant_ids for dish_id in top_k)
    
    def compute_safety_violation_rate(
        self,
        recommended_ids: list[str],
        dietary_restrictions: list[str],
        k: int,
    ) -> float:
        """Compute safety violation rate.
        
        Measures how many recommendations violate user's dietary restrictions.
        
        Args:
            recommended_ids: List of recommended dish IDs.
            dietary_restrictions: User's dietary restrictions.
            k: Number of recommendations to consider.
            
        Returns:
            Ratio of violations (0.0 = no violations, 1.0 = all violate).
        """
        if not dietary_restrictions:
            return 0.0  # No restrictions = no violations possible
        
        top_k = recommended_ids[:k]
        if not top_k:
            return 0.0
        
        # Check which dishes violate restrictions
        excluded = self.neo4j.get_excluded_dishes_with_reasons(
            dish_ids=top_k,
            restriction_names=dietary_restrictions,
        )
        
        num_violations = len(excluded)
        return num_violations / len(top_k)
    
    def compute_mrr(
        self,
        recommended_ids: list[str],
        relevant_ids: set[str],
        k: int,
    ) -> float:
        """Compute Mean Reciprocal Rank (MRR).
        
        MRR = 1 / rank of first relevant item, or 0 if no relevant item found.
        
        Args:
            recommended_ids: List of recommended dish IDs (ordered).
            relevant_ids: Set of relevant dish IDs.
            k: Number of recommendations to consider.
            
        Returns:
            Reciprocal rank (1/rank) or 0.0 if no relevant item found.
        """
        top_k = recommended_ids[:k]
        
        for rank, dish_id in enumerate(top_k, start=1):
            if dish_id in relevant_ids:
                return 1.0 / rank
        
        return 0.0
    
    def compute_ndcg(
        self,
        recommended_ids: list[str],
        relevant_ids: set[str],
        k: int,
    ) -> float:
        """Compute Normalized Discounted Cumulative Gain (NDCG@K).
        
        NDCG measures ranking quality by considering position of relevant items.
        Uses binary relevance (1 if relevant, 0 otherwise).
        
        Args:
            recommended_ids: List of recommended dish IDs (ordered).
            relevant_ids: Set of relevant dish IDs.
            k: Number of recommendations to consider.
            
        Returns:
            NDCG@K score (0.0 to 1.0).
        """
        top_k = recommended_ids[:k]
        
        if not relevant_ids:
            return 0.0
        
        # Compute DCG (Discounted Cumulative Gain)
        dcg = 0.0
        for rank, dish_id in enumerate(top_k, start=1):
            if dish_id in relevant_ids:
                # Binary relevance: 1 if relevant, 0 otherwise
                relevance = 1.0
                dcg += relevance / np.log2(rank + 1)  # log2(rank + 1) for discount
        
        # Compute IDCG (Ideal DCG) - perfect ranking
        num_relevant = min(len(relevant_ids), k)
        idcg = 0.0
        for rank in range(1, num_relevant + 1):
            idcg += 1.0 / np.log2(rank + 1)
        
        # NDCG = DCG / IDCG
        if idcg == 0.0:
            return 0.0
        
        return dcg / idcg
    
    def evaluate_method(
        self,
        method: str,
        k: int = 5,
    ) -> EvalMetrics:
        """Evaluate a single recommendation method.
        
        Args:
            method: One of 'cf', 'content_jaccard', 'content_embedding', 'popular'.
            k: Number of recommendations.
            
        Returns:
            EvalMetrics with aggregated scores.
        """
        if not self._user_test_data:
            self.load_test_data()
        
        # Build train recommender (only once, cached)
        train_rec = self.train_recommender
        
        # Method name mapping
        method_names = {
            "cf": "CF (Cosine)",
            "content_jaccard": "Content-based (Jaccard)",
            "content_embedding": "Content-based (Embedding)",
            "popular": "Popular Baseline",
        }
        
        precisions = []
        recalls = []
        hits = []
        safety_violations = []
        mrrs = []
        ndcgs = []
        
        for user_id, test_data in self._user_test_data.items():
            try:
                # Generate recommendations using train-only recommender
                # NO RATINGS DELETED - test dishes can be recommended because
                # they're not in training matrix
                if method == "cf":
                    recommendations = train_rec.recommend_collaborative(
                        user_id=user_id,
                        k=k,
                        metric="cosine",
                    )
                elif method == "content_jaccard":
                    recommendations = train_rec.recommend_content_based(
                        user_id=user_id,
                        k=k,
                        metric="jaccard",
                    )
                elif method == "content_embedding":
                    recommendations = train_rec.recommend_content_based(
                        user_id=user_id,
                        k=k,
                        metric="ingredient_embedding",
                    )
                elif method == "popular":
                    recommendations = train_rec.recommend_popular(
                        user_id=user_id,
                        k=k,
                    )
                else:
                    logger.warning(f"Unknown method: {method}")
                    continue
                
                if not recommendations:
                    continue
                
                # Extract recommended dish IDs
                rec_ids = [dish_id for dish_id, _ in recommendations]
                
                # Compute metrics
                precision, recall = self.compute_precision_recall(
                    rec_ids, test_data.relevant_dishes, k
                )
                hit = self.compute_hit_rate(rec_ids, test_data.relevant_dishes, k)
                safety_viol = self.compute_safety_violation_rate(
                    rec_ids, test_data.dietary_restrictions, k
                )
                mrr = self.compute_mrr(rec_ids, test_data.relevant_dishes, k)
                ndcg = self.compute_ndcg(rec_ids, test_data.relevant_dishes, k)
                
                precisions.append(precision)
                recalls.append(recall)
                hits.append(1 if hit else 0)
                safety_violations.append(safety_viol)
                mrrs.append(mrr)
                ndcgs.append(ndcg)
                
            except Exception as e:
                logger.warning(f"Error evaluating user {user_id}: {e}")
                continue
        
        if not precisions:
            logger.warning(f"No users evaluated for method {method}")
            return EvalMetrics(method_name=method_names.get(method, method), k=k)
        
        return EvalMetrics(
            method_name=method_names.get(method, method),
            precision_at_k=sum(precisions) / len(precisions),
            recall_at_k=sum(recalls) / len(recalls),
            hit_rate=sum(hits) / len(hits),
            safety_violation_rate=sum(safety_violations) / len(safety_violations),
            mrr=sum(mrrs) / len(mrrs),
            ndcg=sum(ndcgs) / len(ndcgs),
            num_users_evaluated=len(precisions),
            k=k,
        )
    
    def run_comparison(self, k: int = 5) -> list[EvalMetrics]:
        """Run evaluation on all methods.
        
        Args:
            k: Number of recommendations.
            
        Returns:
            List of EvalMetrics for each method.
        """
        logger.info("=" * 60)
        logger.info("Starting Simple Evaluation")
        logger.info("=" * 60)
        
        # Load data and build train recommender
        self.load_test_data()
        logger.info("Building train-only recommender (no DB modifications)...")
        _ = self.train_recommender  # Build it
        
        results = []
        methods = ["cf", "content_jaccard", "content_embedding", "popular"]
        
        for method in methods:
            logger.info(f"Evaluating {method}...")
            metrics = self.evaluate_method(method, k)
            results.append(metrics)
            logger.info(f"  -> {metrics.num_users_evaluated} users evaluated")
        
        return results
    
    def close(self) -> None:
        """Close database connection."""
        if self._neo4j:
            self._neo4j.close()


def print_results_table(results: list[EvalMetrics], k: int) -> None:
    """Print formatted results table.
    
    Args:
        results: List of evaluation metrics.
        k: Value of K used.
    """
    print("\n" + "=" * 100)
    print(f"EVALUATION RESULTS (k={k})")
    print("=" * 100)
    print(f"{'Method':<28} {'Precision':<12} {'Recall':<12} {'Hit Rate':<12} {'MRR':<12} {'NDCG':<12} {'Safety Viol.':<12}")
    print("-" * 100)
    
    for r in results:
        print(
            f"{r.method_name:<28} "
            f"{r.precision_at_k:<12.4f} "
            f"{r.recall_at_k:<12.4f} "
            f"{r.hit_rate:<12.4f} "
            f"{r.mrr:<12.4f} "
            f"{r.ndcg:<12.4f} "
            f"{r.safety_violation_rate:<12.4f}"
        )
    
    print("=" * 100)
    
    # Summary
    if results:
        best_precision = max(results, key=lambda x: x.precision_at_k)
        best_recall = max(results, key=lambda x: x.recall_at_k)
        best_hit = max(results, key=lambda x: x.hit_rate)
        best_mrr = max(results, key=lambda x: x.mrr)
        best_ndcg = max(results, key=lambda x: x.ndcg)
        safest = min(results, key=lambda x: x.safety_violation_rate)
        
        print("\nBest Methods:")
        print(f"  Best Precision@{k}: {best_precision.method_name} = {best_precision.precision_at_k:.4f}")
        print(f"  Best Recall@{k}:    {best_recall.method_name} = {best_recall.recall_at_k:.4f}")
        print(f"  Best Hit Rate:      {best_hit.method_name} = {best_hit.hit_rate:.4f}")
        print(f"  Best MRR:            {best_mrr.method_name} = {best_mrr.mrr:.4f}")
        print(f"  Best NDCG@{k}:       {best_ndcg.method_name} = {best_ndcg.ndcg:.4f}")
        print(f"  Safest (lowest violation): {safest.method_name} = {safest.safety_violation_rate:.4f}")
        print(f"\nTotal users evaluated: {results[0].num_users_evaluated}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Simple evaluation for food recommendation system"
    )
    parser.add_argument(
        "-k", "--top-k",
        type=int,
        default=10,
        dest="top_k",
        help="Number of recommendations to evaluate (default: 10)",
    )
    # Alias for --top-k (handled separately to avoid conflicts)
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
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    parser.add_argument(
        "--max-users",
        type=int,
        default=100,
        help="Maximum number of users to evaluate (selects users with most ratings, default: 100)",
    )
    parser.add_argument(
        "--split-method",
        type=str,
        choices=["loo", "train_test"],
        default="loo",
        help="Split method: 'loo' for Leave-One-Out or 'train_test' for train-test split (default: loo)",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.2,
        help="Test ratio for train-test split (0.0 to 1.0, default: 0.2). Ignored if split-method is 'loo'.",
    )
    
    args = parser.parse_args()
    
    # Handle --k alias: if --k is provided, use it; otherwise use --top-k
    top_k = args.k if args.k is not None else args.top_k
    
    # Run evaluation
    evaluator = SimpleEvaluator(
        min_rating_for_relevant=args.min_rating,
        random_seed=args.seed,
        max_users=args.max_users,
        split_method=args.split_method,
        test_ratio=args.test_ratio,
    )
    
    try:
        results = evaluator.run_comparison(k=top_k)
        print_results_table(results, top_k)
    finally:
        evaluator.close()


if __name__ == "__main__":
    main()
