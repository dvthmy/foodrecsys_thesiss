# Công Thức Collaborative Filtering (CF)

## 1. Mean-Centered Cosine Similarity

### Công thức tính độ tương đồng giữa 2 users:

```
Sim(u, v) = ( Σ_{i ∈ I} (r_{u,i} - r̄_u)(r_{v,i} - r̄_v) ) / ( √( Σ_{i ∈ I} (r_{u,i} - r̄_u)² ) × √( Σ_{i ∈ I} (r_{v,i} - r̄_v)² ) )
```

### Trong đó:

**Ký hiệu:**
- `u, v`: User u và User v
- `I`: Tập hợp các món cả 2 user đều đã đánh giá (intersection)
- `r_{u,i}`: Rating của user u cho món i
- `r_{v,i}`: Rating của user v cho món i
- `r̄_u`: Trung bình ratings của user u trên các món chung
- `r̄_v`: Trung bình ratings của user v trên các món chung

**Giải thích:**
- **Tử số:** Tổng tích của độ lệch ratings (so với trung bình) của 2 users trên các món chung
- **Mẫu số:** Tích của độ dài (L2 norm) của 2 vector đã mean-centered

### Công thức tương đương (dạng vector):

```
Sim(u, v) = (v_u' · v_v') / (||v_u'|| × ||v_v'||)
```

Trong đó:
- `v_u' = [r_{u,i} - r̄_u]_{i ∈ I}` (vector đã mean-centered của user u)
- `v_v' = [r_{v,i} - r̄_v]_{i ∈ I}` (vector đã mean-centered của user v)

---

## 2. Weighted Prediction Score

### Công thức dự đoán rating của user u cho món i:

```
pred(u, i) = (Σⱼ∈N sim(u, uⱼ) × rⱼᵢ) / (Σⱼ∈N sim(u, uⱼ))
```

### Trong đó:
- `u`: User cần dự đoán
- `i`: Món cần dự đoán rating
- `N`: Tập hợp các similar users đã đánh giá món i
- `uⱼ`: User j trong tập N
- `sim(u, uⱼ)`: Độ tương đồng giữa user u và user j (Mean-Centered Cosine Similarity)
- `rⱼᵢ`: Rating của user j cho món i

### Điều kiện:
- Chỉ tính với các user có `sim(u, uⱼ) > threshold` (threshold = 0.5)
- Nếu `Σⱼ∈N sim(u, uⱼ) = 0`, fallback về `avg_score` của món i

---

## 3. Tóm tắt quy trình CF

```
1. Tính similarity matrix: sim(uᵢ, uⱼ) cho mọi cặp users
2. Với user u cần recommend:
   a. Tìm top-k similar users: N = {uⱼ | sim(u, uⱼ) > 0.5}
   b. Lấy các món mà N đã đánh giá nhưng u chưa đánh giá
   c. Với mỗi món i:
      pred(u, i) = weighted average ratings từ N
   d. Sắp xếp theo pred(u, i) giảm dần
   e. Trả về top-k món
```

---

## 4. Neo4j GDS Hybrid Approach (Hiện tại)

### Khác biệt với Python approach

**Python approach (cũ):**
- Tính similarity mỗi lần query
- Lưu trong memory (numpy arrays)
- Chậm, không scale tốt

**Neo4j GDS Hybrid approach (mới):**
- Tính 1 lần, lưu vào graph database
- Query từ cached `SIMILAR_TO` relationships
- Nhanh (10-100x), scale tốt

### Quy trình 2 phase

#### Phase 1: Compute (định kỳ - nightly)

```cypher
// 1. Project bipartite User-Dish graph
CALL gds.graph.project(
  'userSimilarityGraph',
  ['User', 'Dish'],
  {RATED: {properties: 'score'}}
)

// 2. Compute và write similarities
CALL gds.nodeSimilarity.write('userSimilarityGraph', {
  writeRelationshipType: 'SIMILAR_TO',
  writeProperty: 'similarity',
  similarityMetric: 'PEARSON',  // Tương đương Mean-Centered Cosine
  topK: 10,
  similarityCutoff: 0.5
})

// 3. Add metadata timestamp
MATCH ()-[s:SIMILAR_TO]->()
SET s.computed_at = datetime()

// 4. Drop projection
CALL gds.graph.drop('userSimilarityGraph')
```

**Kết quả:** Graph có relationships `(User)-[SIMILAR_TO {similarity, computed_at}]->(User)`

#### Phase 2: Query (real-time - mỗi request)

```cypher
// Tìm similar users (< 10ms)
MATCH (u:User {user_id: $user_id})-[s:SIMILAR_TO]->(similar:User)
WHERE s.similarity >= 0.5
RETURN similar, s.similarity
ORDER BY s.similarity DESC
LIMIT 10

// Get recommendations với weighted prediction (< 100ms)
MATCH (target:User {user_id: $user_id})-[s:SIMILAR_TO]->(similar:User)
WHERE s.similarity >= 0.5
MATCH (similar)-[r:RATED]->(d:Dish)
WHERE NOT EXISTS((target)-[:RATED]->(d))

WITH d,
     sum(s.similarity * r.score) AS weighted_sum,
     sum(s.similarity) AS weight_total

WHERE weight_total > 0

RETURN d.dish_id, d.name,
       weighted_sum / weight_total AS predicted_score
ORDER BY predicted_score DESC
LIMIT 10
```

### Similarity Metrics trong GDS

#### PEARSON (Default - khuyến nghị)
- **Công thức:** Pearson correlation = Cosine trên mean-centered vectors
- **Tương đương:** Mean-Centered Cosine Similarity trong Python code cũ
- **Ưu điểm:** Xử lý user bias tốt (harsh vs generous raters)

```python
# Code Python cũ (tương đương PEARSON):
v1_centered = v1 - np.mean(v1)
v2_centered = v2 - np.mean(v2)
similarity = dot(v1_centered, v2_centered) / (norm(v1_centered) * norm(v2_centered))
```

### Refresh Strategy

```python
service.refresh_cache()
```

### Performance

| Metric | Python (cũ) | Neo4j GDS (mới) | Improvement |
|--------|-------------|-----------------|-------------|
| Find similar users | ~500ms | <10ms | **50x faster** |
| Get recommendations | ~1000ms | <100ms | **10x faster** |
| Memory usage (10K users) | ~500MB | ~50MB | **10x less** |
| Scalability | Poor (>100K users) | Excellent (millions) | **Much better** |

### Xem thêm

Chi tiết setup và troubleshooting: [neo4j-gds-setup.md](./neo4j-gds-setup.md)

