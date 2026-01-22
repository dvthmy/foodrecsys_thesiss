# Recommendation Algorithms - Complete Explanation

This document explains how Collaborative Filtering (CF) and Content-Based Filtering (CBF) algorithms work in this system, from data preparation to final recommendations.

---

## Table of Contents

1. [Collaborative Filtering (CF)](#collaborative-filtering-cf)
2. [Content-Based Filtering (CBF)](#content-based-filtering-cbf)
   - [Jaccard Similarity Method](#jaccard-similarity-method)
   - [Ingredient Embedding Method](#ingredient-embedding-method)
3. [Cold Start Handling](#cold-start-handling)
4. [Safety Gate Filtering](#safety-gate-filtering)

---

## Collaborative Filtering (CF)

Collaborative Filtering recommends dishes based on **similar users' preferences**. The core idea: "Users who liked similar dishes in the past will like similar dishes in the future."

### Step-by-Step Process

#### Step 1: Build Rating Matrix

**Purpose**: Create a user-dish matrix where each cell contains a rating (1-5) or 0 if unrated.

**Process**:
```
1. Fetch all ratings from Neo4j database
2. Extract unique user_ids and dish_ids
3. Create index mappings:
   - user_index: {user_id → row_index}
   - dish_index: {dish_id → column_index}
4. Initialize matrix: zeros(n_users, n_dishes)
5. Fill matrix: matrix[user_idx, dish_idx] = rating_score
```

**Example**:
```
Users: [user_1, user_2, user_3]
Dishes: [dish_A, dish_B, dish_C]

Rating Matrix:
           dish_A  dish_B  dish_C
user_1:     5.0     4.0     0.0
user_2:     4.0     0.0     5.0
user_3:     0.0     3.0     4.0
```

**Code Location**: `recommendation_service.py`, lines 123-154

---

#### Step 2: Compute User-User Similarity (Cosine Similarity)

**Purpose**: Find how similar each pair of users are based on their rating patterns.

**Formula - Cosine Similarity (Mean-Centered)**:

```
1. For each user pair (u1, u2):
   a. Find common rated dishes (both non-zero)
   b. Extract rating vectors for common dishes only:
      v1 = [ratings from u1 for common dishes]
      v2 = [ratings from u2 for common dishes]
   
   c. Mean-center the vectors:
      v1_centered = v1 - mean(v1)
      v2_centered = v2 - mean(v2)
   
   d. Compute cosine similarity:
      similarity = dot(v1_centered, v2_centered) / (norm(v1_centered) * norm(v2_centered))
```

**Why Mean-Centering?**
- Removes user bias (some users rate higher/lower on average)
- Focuses on **relative preferences** rather than absolute ratings
- Example: User A rates 4,5,4 and User B rates 2,3,2 → both have same pattern after centering

**Example Calculation**:

```
User 1 ratings: [5, 4, 0, 3]
User 2 ratings: [4, 0, 5, 2]

Common dishes: [dish_A, dish_D] (positions 0 and 3)

v1 = [5, 3]
v2 = [4, 2]

Mean-center:
v1_mean = (5 + 3) / 2 = 4
v2_mean = (4 + 2) / 2 = 3

v1_centered = [5-4, 3-4] = [1, -1]
v2_centered = [4-3, 2-3] = [1, -1]

Dot product: (1*1) + (-1*-1) = 1 + 1 = 2
Norm v1: sqrt(1² + (-1)²) = sqrt(2) ≈ 1.414
Norm v2: sqrt(1² + (-1)²) = sqrt(2) ≈ 1.414

Similarity = 2 / (1.414 * 1.414) = 2 / 2 = 1.0
→ Perfect similarity!
```

**Code Location**: `recommendation_service.py`, lines 157-219

---

#### Step 3: Find Similar Users

**Purpose**: Identify top-K users most similar to the target user.

**Process**:
```
1. Get similarity scores for target user from similarity matrix
2. Filter users with similarity > threshold (default: 0.5)
3. Sort by similarity descending
4. Return top-K similar users (default: top 10)
```

**Example**:
```
Target user: user_1
Similarity scores:
  user_2: 0.85
  user_3: 0.72
  user_4: 0.45  (below threshold, excluded)
  user_5: 0.91

Top 3 similar users: [user_5 (0.91), user_2 (0.85), user_3 (0.72)]
```

**Code Location**: `recommendation_service.py`, lines 232-291

---

#### Step 4: Get Candidate Dishes

**Purpose**: Find dishes rated by similar users that target user hasn't rated.

**Process**:
```
1. Query Neo4j for dishes rated by similar users
2. Exclude dishes already rated by target user
3. Get aggregated ratings (avg_score, rater_count) for each dish
```

**Example**:
```
Similar users: [user_5, user_2, user_3]
Target user: user_1 (already rated: dish_A, dish_B)

Candidate dishes:
  dish_C: rated by user_5 (5.0), user_2 (4.0) → avg = 4.5
  dish_D: rated by user_3 (3.0) → avg = 3.0
  dish_E: rated by user_5 (5.0), user_2 (5.0), user_3 (4.0) → avg = 4.67
```

**Code Location**: `recommendation_service.py`, lines 647-651

---

#### Step 5: Compute Predicted Scores (Weighted Average)

**Purpose**: Predict how much target user would like each candidate dish.

**Formula**:

```
For each candidate dish:
  predicted_score = Σ(similarity[i] * rating[i]) / Σ(similarity[i])
  
Where:
  - similarity[i] = similarity between target user and user i
  - rating[i] = rating given by user i for this dish
  - Sum over all similar users who rated this dish
```

**Example**:

```
Dish: dish_C
Similar users who rated it:
  user_5: similarity = 0.91, rating = 5.0
  user_2: similarity = 0.85, rating = 4.0

Weighted sum = (0.91 * 5.0) + (0.85 * 4.0) = 4.55 + 3.4 = 7.95
Weight total = 0.91 + 0.85 = 1.76

Predicted score = 7.95 / 1.76 = 4.52
```

**Code Location**: `recommendation_service.py`, lines 690-713

---

#### Step 6: Sort and Return Top-K

**Process**:
```
1. Sort recommendations by predicted_score descending
2. Take top-K recommendations
3. Apply dietary restriction filter (if enabled)
4. Return final recommendations
```

**Code Location**: `recommendation_service.py`, lines 728-734

---

### Complete CF Flow Diagram

```
┌─────────────────────────────────────────────────────────┐
│ Step 1: Build Rating Matrix                            │
│ - Fetch all ratings from database                       │
│ - Create user×dish matrix                              │
└─────────────────────────────────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────────┐
│ Step 2: Compute User Similarity                        │
│ - For each user pair:                                   │
│   • Find common rated dishes                            │
│   • Mean-center ratings                                 │
│   • Calculate cosine similarity                         │
└─────────────────────────────────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────────┐
│ Step 3: Find Similar Users                             │
│ - Filter similarity > 0.5                               │
│ - Sort by similarity                                    │
│ - Take top 10                                            │
└─────────────────────────────────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────────┐
│ Step 4: Get Candidate Dishes                           │
│ - Dishes rated by similar users                         │
│ - Exclude already-rated dishes                          │
└─────────────────────────────────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────────┐
│ Step 5: Compute Predicted Scores                        │
│ - Weighted average: Σ(sim × rating) / Σ(sim)           │
└─────────────────────────────────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────────┐
│ Step 6: Sort & Filter                                   │
│ - Sort by predicted_score                               │
│ - Apply dietary restrictions                            │
│ - Return top-K                                           │
└─────────────────────────────────────────────────────────┘
```

---

## Content-Based Filtering (CBF)

Content-Based Filtering recommends dishes based on **similarity to dishes the user has liked**. The core idea: "If you liked dishes with certain ingredients, you'll like similar dishes."

### Two Methods

1. **Jaccard Similarity**: Based on ingredient set overlap
2. **Ingredient Embedding**: Based on semantic similarity of ingredient embeddings

---

## Jaccard Similarity Method

### Step-by-Step Process

#### Step 1: Get User's Liked Ingredients

**Purpose**: Build a profile of ingredients from dishes the user rated highly (≥4).

**Process**:
```
1. Query: Find all dishes rated ≥4 by target user
2. Collect all ingredients from these dishes
3. Remove duplicates → user_ingredients set
```

**Example**:
```
User rated highly:
  - Dish A: [tomato, basil, cheese]
  - Dish B: [tomato, onion, garlic]
  - Dish C: [cheese, bread, butter]

User ingredients = {tomato, basil, cheese, onion, garlic, bread, butter}
```

**Code Location**: `neo4j_service.py`, lines 2052-2056

---

#### Step 2: Find Candidate Dishes

**Purpose**: Get all dishes the user hasn't rated yet.

**Process**:
```
1. Query all dishes in database
2. Exclude dishes already rated by user
3. Get ingredients for each candidate dish
```

**Code Location**: `neo4j_service.py`, lines 2058-2061

---

#### Step 3: Compute Jaccard Similarity

**Purpose**: Measure how similar each candidate dish is to user's preferred ingredients.

**Formula**:

```
Jaccard(A, B) = |A ∩ B| / |A ∪ B|

Where:
  A = user_ingredients (set)
  B = dish_ingredients (set)
  
  |A ∩ B| = number of ingredients in both sets (intersection)
  |A ∪ B| = number of unique ingredients in either set (union)
```

**Calculation Steps**:
```
1. Intersection = ingredients in both user_ingredients AND dish_ingredients
2. Union = user_ingredients + dish_ingredients - intersection
3. Jaccard = intersection_size / union_size
```

**Example**:

```
User ingredients: {tomato, basil, cheese, onion}
Dish ingredients: {tomato, cheese, pepper, salt}

Intersection: {tomato, cheese} → size = 2
Union: {tomato, basil, cheese, onion, pepper, salt} → size = 6

Jaccard = 2 / 6 = 0.333
```

**Code Location**: `neo4j_service.py`, lines 2063-2073

---

#### Step 4: Sort and Return Top-K

**Process**:
```
1. Sort dishes by Jaccard score descending
2. Take top-K recommendations
3. Apply dietary restriction filter (if enabled)
```

**Code Location**: `neo4j_service.py`, lines 2081-2082

---

### Complete Jaccard Flow

```
┌─────────────────────────────────────────────────────────┐
│ Step 1: Get User's Liked Ingredients                   │
│ - Find dishes rated ≥4                                  │
│ - Collect all ingredients → user_ingredients set        │
└─────────────────────────────────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────────┐
│ Step 2: Find Candidate Dishes                          │
│ - All dishes not rated by user                          │
│ - Get ingredients for each dish                          │
└─────────────────────────────────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────────┐
│ Step 3: Compute Jaccard Similarity                     │
│ - For each candidate dish:                              │
│   Jaccard = |intersection| / |union|                   │
└─────────────────────────────────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────────┐
│ Step 4: Sort & Return                                  │
│ - Sort by Jaccard score                                │
│ - Apply dietary filter                                 │
│ - Return top-K                                          │
└─────────────────────────────────────────────────────────┘
```

---

## Ingredient Embedding Method

This method uses **semantic embeddings** to capture ingredient meaning, not just exact name matches.

### Step-by-Step Process

#### Step 1: Get Liked Dishes with Ingredient Embeddings

**Purpose**: Get dishes user liked, along with their ingredient embeddings.

**Process**:
```
1. Query dishes rated ≥4 by user
2. For each dish, get:
   - Ingredient names
   - Ingredient embeddings (from EmbeddingGemma model)
```

**Example**:
```
Liked dish: "Pizza"
Ingredients: ["tomato", "cheese", "basil"]
Ingredient embeddings:
  tomato: [0.8, 0.6, 0.0, ...]  (512-dim vector)
  cheese: [0.2, 0.9, 0.1, ...]
  basil: [0.7, 0.3, 0.5, ...]
```

**Code Location**: `recommendation_service.py`, lines 385-387

---

#### Step 2: Aggregate Ingredient Embeddings → Dish Embedding

**Purpose**: Combine multiple ingredient embeddings into a single dish embedding using TF-IDF weighting.

**TF-IDF Aggregation Process**:

**A. Pre-compute IDF (Inverse Document Frequency)**

```
For each ingredient in dataset:
  IDF = log((total_dishes + 1) / (dishes_containing_ingredient + 1)) + 1
  Then square it: IDF² (to boost variance)
```

**Why IDF?**
- Common ingredients (salt, water) appear in many dishes → lower weight
- Rare ingredients (saffron, truffle) appear in few dishes → higher weight
- IDF² further emphasizes rare ingredients

**Example**:
```
Total dishes: 100
"tomato" appears in: 60 dishes → IDF = log(101/61) + 1 ≈ 1.51 → IDF² ≈ 2.28
"saffron" appears in: 2 dishes → IDF = log(101/3) + 1 ≈ 4.52 → IDF² ≈ 20.4
```

**B. Aggregate with TF-IDF Weighting**

```
For each dish:
  1. Get ingredient embeddings: [emb1, emb2, ..., embN]
  2. Get ingredient names: [name1, name2, ..., nameN]
  3. Get IDF weights: [idf1, idf2, ..., idfN]
  
  4. Weighted sum:
     weighted_sum = Σ(embedding[i] × idf[i])
  
  5. Normalize:
     dish_embedding = weighted_sum / Σ(idf[i])
  
  6. L2 normalize:
     dish_embedding = dish_embedding / ||dish_embedding||
```

**Example**:

```
Dish: "Pizza"
Ingredients: ["tomato", "cheese", "basil"]
Embeddings:
  tomato: [0.8, 0.6]
  cheese: [0.2, 0.9]
  basil: [0.7, 0.3]

IDF weights:
  tomato: 2.28
  cheese: 1.85
  basil: 3.12

Weighted sum:
  [0.8, 0.6] × 2.28 = [1.824, 1.368]
  [0.2, 0.9] × 1.85 = [0.370, 1.665]
  [0.7, 0.3] × 3.12 = [2.184, 0.936]
  ─────────────────────────────────
  Sum:              [4.378, 3.969]

Normalize by sum of weights:
  weight_sum = 2.28 + 1.85 + 3.12 = 7.25
  dish_embedding = [4.378, 3.969] / 7.25 = [0.604, 0.547]

L2 normalize:
  norm = sqrt(0.604² + 0.547²) = sqrt(0.365 + 0.299) = 0.815
  final = [0.604, 0.547] / 0.815 = [0.741, 0.671]
```

**Code Location**: 
- IDF calculation: `dish_aggregator.py`, lines 22-43
- Aggregation: `dish_aggregator.py`, lines 66-84

---

#### Step 3: Create User Profile

**Purpose**: Represent user's taste as a single vector (average of liked dish embeddings).

**Formula**:

```
user_profile = mean([dish_embedding_1, dish_embedding_2, ..., dish_embedding_N])

Where dish_embedding_i is the TF-IDF aggregated embedding of dish i
```

**Example**:

```
User liked 3 dishes:
  dish_1_embedding: [0.741, 0.671, ...]
  dish_2_embedding: [0.523, 0.812, ...]
  dish_3_embedding: [0.654, 0.589, ...]

User profile = mean([dish_1, dish_2, dish_3])
            = [(0.741+0.523+0.654)/3, (0.671+0.812+0.589)/3, ...]
            = [0.639, 0.691, ...]
```

**Code Location**: `recommendation_service.py`, line 418

---

#### Step 4: Get Candidate Dishes

**Purpose**: Find all dishes user hasn't rated, with their ingredient embeddings.

**Process**:
```
1. Get all dishes in database
2. Exclude dishes already rated by user
3. For each candidate, get ingredient embeddings
```

**Code Location**: `recommendation_service.py`, lines 422-424

---

#### Step 5: Compute Similarity Scores

**Purpose**: Measure how similar each candidate dish is to user profile.

**Process**:
```
For each candidate dish:
  1. Aggregate ingredient embeddings → dish_embedding (same as Step 2)
  2. Compute cosine similarity:
     similarity = dot(user_profile, dish_embedding) / 
                   (norm(user_profile) × norm(dish_embedding))
```

**Example**:

```
User profile: [0.639, 0.691] (norm = 0.941)
Candidate dish embedding: [0.523, 0.812] (norm = 0.965)

Dot product: (0.639 × 0.523) + (0.691 × 0.812) = 0.334 + 0.561 = 0.895
Similarity = 0.895 / (0.941 × 0.965) = 0.895 / 0.908 = 0.986
→ Very similar!
```

**Code Location**: `recommendation_service.py`, lines 430-459

---

#### Step 6: Sort and Return Top-K

**Process**:
```
1. Sort dishes by similarity score descending
2. Take top-K recommendations
3. Apply dietary restriction filter (if enabled)
```

**Code Location**: `recommendation_service.py`, lines 461-463

---

### Complete Ingredient Embedding Flow

```
┌─────────────────────────────────────────────────────────┐
│ Step 1: Get Liked Dishes with Embeddings              │
│ - Dishes rated ≥4                                       │
│ - Get ingredient names + embeddings                     │
└─────────────────────────────────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────────┐
│ Step 2: Aggregate → Dish Embeddings                    │
│ - For each liked dish:                                  │
│   • Get IDF weights for ingredients                     │
│   • Weighted sum: Σ(embedding × IDF)                    │
│   • Normalize: / Σ(IDF)                                 │
│   • L2 normalize                                        │
└─────────────────────────────────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────────┐
│ Step 3: Create User Profile                            │
│ - Mean of all liked dish embeddings                     │
│   user_profile = mean([dish_1, dish_2, ...])            │
└─────────────────────────────────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────────┐
│ Step 4: Get Candidate Dishes                           │
│ - All unrated dishes                                    │
│ - Get ingredient embeddings                             │
└─────────────────────────────────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────────┐
│ Step 5: Compute Similarity                             │
│ - Aggregate candidate dish embeddings                   │
│ - Cosine similarity:                                    │
│   sim = dot(profile, dish) / (norm(profile) × norm(dish))│
└─────────────────────────────────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────────┐
│ Step 6: Sort & Return                                  │
│ - Sort by similarity                                    │
│ - Apply dietary filter                                 │
│ - Return top-K                                          │
└─────────────────────────────────────────────────────────┘
```

---

## Cold Start Handling

**Problem**: New users have few or no ratings → CF cannot find similar users.

**Solution**: Fallback to **popular dishes** (dishes with highest average ratings).

### Process

```
1. Check user's rating count
2. If count < COLD_START_THRESHOLD (default: 3):
   → Use popular dish fallback
3. Get popular dishes:
   - Order by avg_rating DESC, rating_count DESC
   - Exclude dishes user already rated
   - Apply dietary restrictions
   - Return top-K
```

**Code Location**: `recommendation_service.py`, lines 336-350, 523-605

---

## Safety Gate Filtering

**Purpose**: Ensure recommendations don't violate user's dietary restrictions.

### Process

```
1. Get user's dietary restrictions from database
2. For each candidate dish:
   a. Get dish ingredients
   b. Check if any ingredient has NOT_SUITED_FOR relationship
      with user's restrictions
   c. If violation found → exclude dish
3. Return only safe dishes
```

**Example**:

```
User restriction: "seafood-allergy"
Candidate dish: "Pad Thai"
Ingredients: ["shrimp", "noodles", "peanuts"]

Check:
  shrimp → NOT_SUITED_FOR → seafood-allergy? YES
  → Dish excluded

Candidate dish: "Beef Pho"
Ingredients: ["beef", "noodles", "herbs"]

Check:
  beef → NOT_SUITED_FOR → seafood-allergy? NO
  noodles → NOT_SUITED_FOR → seafood-allergy? NO
  herbs → NOT_SUITED_FOR → seafood-allergy? NO
  → Dish safe, included in recommendations
```

**Code Location**: `recommendation_service.py`, lines 477-499 (CBF), 664-688 (CF)

---

## Summary Comparison

| Aspect | Collaborative Filtering | Content-Based (Jaccard) | Content-Based (Embedding) |
|--------|------------------------|-------------------------|---------------------------|
| **Data Source** | User ratings | Ingredient sets | Ingredient embeddings |
| **Similarity Metric** | Cosine (mean-centered) | Jaccard | Cosine |
| **User Profile** | Rating vector | Ingredient set | Mean of dish embeddings |
| **Dish Representation** | Rating scores | Ingredient set | TF-IDF aggregated embedding |
| **Cold Start** | Popular dishes | Popular dishes | Popular dishes |
| **Strengths** | Captures user preferences | Simple, interpretable | Semantic understanding |
| **Weaknesses** | Needs many ratings | Exact match only | More complex computation |

---

## Mathematical Formulas Reference

### Cosine Similarity (Mean-Centered)

```
Given two rating vectors v1, v2:

1. Find common items: common = {i | v1[i] > 0 AND v2[i] > 0}
2. Extract: v1_common = v1[common], v2_common = v2[common]
3. Mean-center:
   v1_centered = v1_common - mean(v1_common)
   v2_centered = v2_common - mean(v2_common)
4. Compute:
   similarity = dot(v1_centered, v2_centered) / 
                (norm(v1_centered) × norm(v2_centered))
```

### Jaccard Similarity

```
Given two ingredient sets A and B:

Jaccard(A, B) = |A ∩ B| / |A ∪ B|

Where:
  |A ∩ B| = size of intersection
  |A ∪ B| = size of union = |A| + |B| - |A ∩ B|
```

### TF-IDF Weighted Aggregation

```
Given ingredient embeddings [e1, e2, ..., eN] and names [n1, n2, ..., nN]:

1. Get IDF weights: w[i] = IDF²(n[i])
2. Weighted sum: sum = Σ(e[i] × w[i])
3. Normalize: dish_emb = sum / Σ(w[i])
4. L2 normalize: dish_emb = dish_emb / ||dish_emb||
```

### Predicted Score (CF)

```
For candidate dish d:

predicted_score = Σ(similarity[i] × rating[i]) / Σ(similarity[i])

Where:
  - i ranges over similar users who rated dish d
  - similarity[i] = cosine similarity between target user and user i
  - rating[i] = rating given by user i for dish d
```

---

## End-to-End Example: CF Recommendation

**Scenario**: Recommend 3 dishes for `user_1`

### Step 1: Build Rating Matrix

```
           dish_A  dish_B  dish_C  dish_D  dish_E
user_1:     5.0     4.0     0.0     3.0     0.0
user_2:     4.0     0.0     5.0     2.0     4.0
user_3:     0.0     3.0     4.0     5.0     0.0
user_4:     3.0     5.0     0.0     0.0     5.0
```

### Step 2: Compute Similarity (user_1 vs others)

**user_1 vs user_2**:
```
Common dishes: dish_A, dish_D
v1 = [5, 3], v2 = [4, 2]
v1_centered = [5-4, 3-4] = [1, -1]
v2_centered = [4-3, 2-3] = [1, -1]
similarity = dot([1,-1], [1,-1]) / (norm([1,-1]) × norm([1,-1]))
          = (1+1) / (√2 × √2) = 2/2 = 1.0
```

**user_1 vs user_3**:
```
Common dishes: dish_B, dish_D
v1 = [4, 3], v3 = [3, 5]
v1_centered = [4-3.5, 3-3.5] = [0.5, -0.5]
v3_centered = [3-4, 5-4] = [-1, 1]
similarity = (0.5×-1 + -0.5×1) / (√0.5 × √2) = -1 / 1 = -1.0
→ Negative similarity (opposite preferences)
```

**user_1 vs user_4**:
```
Common dishes: dish_A, dish_B
v1 = [5, 4], v4 = [3, 5]
v1_centered = [5-4.5, 4-4.5] = [0.5, -0.5]
v4_centered = [3-4, 5-4] = [-1, 1]
similarity = (0.5×-1 + -0.5×1) / (√0.5 × √2) = -1 / 1 = -1.0
```

**Similar users** (similarity > 0.5): `[user_2 (1.0)]`

### Step 3: Get Candidate Dishes

```
Dishes rated by user_2 that user_1 hasn't rated:
  - dish_C: rated 5.0 by user_2
  - dish_E: rated 4.0 by user_2
```

### Step 4: Compute Predicted Scores

**dish_C**:
```
Rated by: user_2 (similarity = 1.0, rating = 5.0)
predicted = (1.0 × 5.0) / 1.0 = 5.0
```

**dish_E**:
```
Rated by: user_2 (similarity = 1.0, rating = 4.0)
predicted = (1.0 × 4.0) / 1.0 = 4.0
```

### Step 5: Final Recommendations

```
1. dish_C (predicted: 5.0)
2. dish_E (predicted: 4.0)
```

---

## End-to-End Example: CBF (Jaccard)

**Scenario**: Recommend 3 dishes for `user_1` using Jaccard

### Step 1: Get User's Liked Ingredients

```
Dishes rated ≥4 by user_1:
  - dish_A: [tomato, basil, cheese]
  - dish_B: [tomato, onion, garlic]

User ingredients = {tomato, basil, cheese, onion, garlic}
```

### Step 2: Find Candidate Dishes

```
All dishes not rated by user_1:
  - dish_C: [tomato, cheese, pepper]
  - dish_D: [chicken, rice, soy_sauce]
  - dish_E: [tomato, basil, mozzarella]
```

### Step 3: Compute Jaccard Similarity

**dish_C**:
```
User: {tomato, basil, cheese, onion, garlic}
Dish: {tomato, cheese, pepper}
Intersection: {tomato, cheese} → size = 2
Union: {tomato, basil, cheese, onion, garlic, pepper} → size = 6
Jaccard = 2/6 = 0.333
```

**dish_D**:
```
User: {tomato, basil, cheese, onion, garlic}
Dish: {chicken, rice, soy_sauce}
Intersection: {} → size = 0
Union: {tomato, basil, cheese, onion, garlic, chicken, rice, soy_sauce} → size = 8
Jaccard = 0/8 = 0.0
```

**dish_E**:
```
User: {tomato, basil, cheese, onion, garlic}
Dish: {tomato, basil, mozzarella}
Intersection: {tomato, basil} → size = 2
Union: {tomato, basil, cheese, onion, garlic, mozzarella} → size = 6
Jaccard = 2/6 = 0.333
```

### Step 4: Final Recommendations

```
1. dish_C (Jaccard: 0.333)
2. dish_E (Jaccard: 0.333)
3. dish_D (Jaccard: 0.0) - excluded if threshold applied
```

---

## End-to-End Example: CBF (Ingredient Embedding)

**Scenario**: Recommend 3 dishes for `user_1` using embedding method

### Step 1: Get Liked Dishes

```
Dish A: ["tomato", "basil", "cheese"]
  Embeddings:
    tomato: [0.8, 0.6, ...]
    basil: [0.7, 0.3, ...]
    cheese: [0.2, 0.9, ...]
```

### Step 2: Aggregate to Dish Embedding

```
IDF weights:
  tomato: 2.28
  basil: 3.12
  cheese: 1.85

Weighted sum:
  [0.8, 0.6] × 2.28 = [1.824, 1.368]
  [0.7, 0.3] × 3.12 = [2.184, 0.936]
  [0.2, 0.9] × 1.85 = [0.370, 1.665]
  ────────────────────────────────
  Sum:              [4.378, 3.969]

Normalize: [4.378, 3.969] / 7.25 = [0.604, 0.547]
L2 normalize: [0.741, 0.671]
```

### Step 3: Create User Profile

```
User profile = mean([dish_A_embedding]) = [0.741, 0.671]
```

### Step 4: Compute Similarity with Candidates

```
Candidate dish_C:
  Ingredients: ["tomato", "pepper"]
  Aggregated embedding: [0.523, 0.812]
  
  Cosine similarity:
    dot = (0.741 × 0.523) + (0.671 × 0.812) = 0.895
    norm_user = 1.0, norm_dish = 0.965
    similarity = 0.895 / (1.0 × 0.965) = 0.928
```

### Step 5: Final Recommendations

```
1. dish_C (similarity: 0.928)
2. dish_E (similarity: 0.856)
3. dish_D (similarity: 0.234)
```

---

## Key Parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| `SIMILARITY_THRESHOLD` | 0.5 | Minimum similarity for CF to consider users as "similar" |
| `COLD_START_THRESHOLD` | 3 | Minimum ratings needed for CF (else use popular dishes) |
| `min_rating` | 4 | Minimum rating to consider a dish as "liked" in CBF |
| `k` | 10 (CF), 5×k (CBF) | Number of similar users (CF) or candidate dishes (CBF) |

---

## References

- **Cosine Similarity**: See `docs/COSINE_SIMILARITY_EXPLANATION.md`
- **Collaborative Filtering Formulas**: See `docs/COLLABORATIVE_FILTERING_FORMULAS.md`
- **Implementation**: `src/services/recommendation_service.py`
- **Neo4j Queries**: `src/services/neo4j_service.py`
- **Dish Aggregator**: `src/visualization/dish_aggregator.py`
