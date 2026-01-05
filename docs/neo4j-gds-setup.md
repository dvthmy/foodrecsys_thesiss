# Collaborative Filtering - Hybrid Approach

This guide explains the hybrid approach for collaborative filtering: computing similarities in Python and caching in Neo4j.

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [Monitoring](#monitoring)
- [Troubleshooting](#troubleshooting)

## Overview

### Hybrid Approach

The system uses a **hybrid approach** that combines Python computation with Neo4j caching:

1. **Compute in Python**: Pearson correlation (mean-centered cosine similarity)
2. **Cache in Neo4j**: Store as `SIMILAR_TO` relationships
3. **Query from Graph**: Fast retrieval for recommendations

### Why Hybrid?

**Python Computation**:
- ✅ Proven Pearson correlation algorithm
- ✅ Flexible and easy to customize
- ✅ No external dependencies (just numpy)
- ✅ Exact match with research literature

**Neo4j Caching**:
- ✅ Fast queries (<10ms)
- ✅ Persistent storage
- ✅ Graph-native relationships
- ✅ No recomputation on every request

### Comparison

**Pure Python (Old)**:
- Compute on every request → ~30s per query
- Memory-intensive (full matrix)
- Not scalable

**Hybrid (Current)**:
- Compute once (nightly) → 40s for 10K users
- Query from cache → <10ms per query
- Scalable and maintainable

## Architecture

### Data Flow

```
┌─────────────────────────────────────┐
│  Python (Computation)               │
│                                     │
│  1. Load ratings from Neo4j         │
│  2. Build numpy matrix              │
│  3. Compute Pearson correlation     │
│  4. Get top-K per user              │
└──────────────┬──────────────────────┘
               │ Write SIMILAR_TO
               ▼
┌─────────────────────────────────────┐
│  Neo4j (Storage & Query)            │
│                                     │
│  (User1)-[SIMILAR_TO {0.87}]->()    │
│  (User2)-[SIMILAR_TO {0.65}]->()    │
│                                     │
│  Query time: <10ms ⚡                │
└─────────────────────────────────────┘
```

### Pearson Correlation Formula

```
similarity(u1, u2) = cosine(centered_ratings_u1, centered_ratings_u2)

where:
  centered_ratings = ratings - mean(ratings)
```

## Installation

### Requirements

- **Python**: numpy for matrix operations
- **Neo4j**: 5.x or later (no GDS plugin required)

The hybrid approach does NOT require Neo4j GDS plugin!

### Python Dependencies

Ensure numpy is installed:

```bash
pip install numpy
# or with uv:
uv pip install numpy
```

### Neo4j Setup

Standard Neo4j installation - no special plugins required!

```bash
docker-compose up -d neo4j
```

```bash
neo4j restart
```

## Configuration

### Similarity Settings

Configure in `src/config.py`:

```python
# User similarity computation
USER_SIMILARITY_TOP_K: int = 10           # Top K similar users per user
USER_SIMILARITY_THRESHOLD: float = 0.5    # Minimum similarity score
USER_SIMILARITY_METRIC: str = "PEARSON"   # Pearson correlation (matches Python implementation)
```

### Similarity Metric

#### PEARSON
- **Formula**: Pearson correlation coefficient
- **Use case**: Handles users with different rating scales (harsh vs generous raters)
- **Range**: -1 (opposite) to +1 (perfect match)
- **Best for**: Explicit ratings (1-5 stars)
- **Note**: Matches the original Python mean-centered cosine similarity implementation

```python
similarity_metric="PEARSON"  # Default and recommended
```

## Usage

### Initial Similarity Computation

When you first deploy or when you have new data:

**Method 1: Via RecommendationService**

```python
from src.services.recommendation_service import get_recommendation_service

service = get_recommendation_service()
result = service.refresh_cache()

print(f"Computed similarities for {result['nodes_compared']} users")
print(f"Created {result['relationships_written']} SIMILAR_TO relationships")
print(f"Took {result['duration_seconds']:.2f} seconds")
```

**Method 2: Via Neo4jService directly**

```python
from src.services.neo4j_service import Neo4jService

neo4j = Neo4jService()
result = neo4j.compute_and_persist_user_similarities(
    top_k=10,
    similarity_cutoff=0.5,
    similarity_metric="PEARSON"
)

print(f"Created {result['relationships_written']} similarities")
```

**Method 3: Via Python script**

Create a simple script `compute_similarities.py`:

```python
#!/usr/bin/env python3
from src.services.recommendation_service import get_recommendation_service

if __name__ == "__main__":
    service = get_recommendation_service()
    result = service.refresh_cache()
    
    print("✅ Similarity computation complete!")
    print(f"  Users: {result['nodes_compared']}")
    print(f"  Relationships: {result['relationships_written']}")
    print(f"  Duration: {result['duration_seconds']:.2f}s")
```

Run it:

```bash
python compute_similarities.py
```

### Scheduled Refresh

Set up a cron job to refresh similarities nightly:

```bash
# Edit crontab
crontab -e

# Add this line (runs at 2 AM daily)
0 2 * * * cd /path/to/food-recsys && python compute_similarities.py >> /var/log/similarity-refresh.log 2>&1
```

Or use a task scheduler like:
- **Celery**: For distributed task queues
- **APScheduler**: For simple in-process scheduling
- **Airflow**: For complex DAG workflows


## Monitoring

### Check Computed Similarities

```cypher
// Count similarity relationships
MATCH ()-[s:SIMILAR_TO]->()
RETURN count(s) AS total_similarities

// Check when last computed
MATCH ()-[s:SIMILAR_TO]->()
RETURN max(s.computed_at) AS last_computed,
       min(s.computed_at) AS oldest_computed

// View sample similarities
MATCH (u1:User)-[s:SIMILAR_TO]->(u2:User)
RETURN u1.name, u2.name, s.similarity, s.computed_at
ORDER BY s.similarity DESC
LIMIT 10
```

### Monitor GDS Memory Usage

```cypher
// List GDS graph projections in memory
CALL gds.graph.list()
YIELD graphName, memoryUsage

// If you see stale projections, drop them:
CALL gds.graph.drop('graphName')
```

### Performance Metrics

Track these metrics in production:

- **Similarity computation time**: Should be < 60s for 10K users
- **Query time for similar users**: Should be < 10ms
- **Query time for recommendations**: Should be < 100ms
- **Cache staleness**: How old are similarities?

## Troubleshooting

### Error: "There is no procedure with the name `gds.version`"

**Cause**: GDS plugin not installed or not loaded.

**Solution**:
1. Verify GDS JAR is in `plugins/` directory
2. Check `NEO4J_PLUGINS` environment variable includes `"graph-data-science"`
3. Restart Neo4j

### Error: "Procedure call cannot be executed"

**Cause**: GDS procedures not unrestricted.

**Solution**:
Add to `neo4j.conf` or docker-compose:
```
NEO4J_dbms_security_procedures_unrestricted=gds.*
```

### Error: "Java heap space"

**Cause**: Not enough memory for large graph projection.

**Solution**:
Increase Neo4j heap size in `neo4j.conf`:
```
dbms.memory.heap.max_size=4G
```

Or in docker-compose:
```yaml
environment:
  - NEO4J_dbms_memory_heap_max__size=4G
```

### Warning: "Similarity cache is stale"

**Cause**: Similarities haven't been refreshed in > 24 hours.

**Solution**:
Run refresh job:
```bash
python -m src.jobs.refresh_similarities
```

### Slow Similarity Computation

**Symptoms**: Refresh takes > 5 minutes for < 1000 users.

**Possible causes**:
1. Too many users/ratings (expected for large dataset)
2. Database not indexed properly
3. Insufficient memory

**Solutions**:
- Create indexes on User and Dish nodes
- Increase heap size
- Reduce `top_k` parameter

### No Recommendations Returned

**Symptoms**: `get_collaborative_recommendations_from_graph()` returns empty list.

**Debugging**:
```python
# Check if user has similar users
similar = neo4j.get_similar_users_from_graph(user_id, k=10)
print(similar)  # Should show some users

# Check if user has ratings
ratings = neo4j.get_user_ratings(user_id)
print(len(ratings))  # Should be > 0
```

## Best Practices

### 1. Refresh Strategy

**Small system (<1K users)**:
- Refresh after every batch import
- Or refresh hourly

**Medium system (1K-100K users)**:
- Refresh nightly at low-traffic hours
- Use incremental refresh for active users

**Large system (>100K users)**:
- Refresh weekly or bi-weekly
- Consider sampling or distributed computation
- Monitor cache hit rates

### 2. Performance Optimization

- Use `top_k=10` (rarely need more than 10 similar users)
- Set appropriate `similarity_cutoff` (0.5 is good default)
- Monitor and drop unused GDS projections
- Create indexes on User.user_id and Dish.dish_id

### 3. Testing

Before deploying to production:
```bash
# Run tests
pytest tests/test_gds_similarity.py -v

# Benchmark with your data size
python -m tests.test_gds_similarity::TestPerformanceBenchmark -s
```

## Additional Resources

- [Neo4j GDS Documentation](https://neo4j.com/docs/graph-data-science/current/)
- [Node Similarity Algorithm](https://neo4j.com/docs/graph-data-science/current/algorithms/node-similarity/)
- [GDS Community Forum](https://community.neo4j.com/c/neo4j-graph-platform/graph-data-science/78)

## Summary

✓ **Setup**: Add GDS plugin to docker-compose
✓ **Compute**: Run `refresh_cache()` to create SIMILAR_TO relationships
✓ **Query**: Fast lookups on cached similarities
✓ **Maintain**: Schedule regular refreshes
✓ **Monitor**: Check performance metrics

For questions or issues, see the [Troubleshooting](#troubleshooting) section above.

