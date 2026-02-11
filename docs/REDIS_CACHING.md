# Redis Caching Implementation

## Overview

This document explains the Redis caching implementation for the Production RAG system. Caching significantly improves query response times by storing and reusing results from previous identical queries.

## Architecture

### Components

1. **Redis Client** (`src/cache/redis_client.py`)
   - Manages Redis connections
   - Provides caching operations (get, set, delete, clear)
   - Handles cache key generation
   - Provides cache statistics

2. **Workflow Integration** (`src/graph/workflow.py`)
   - Caching integrated into `run_rag_query_sync()`
   - Checks cache before executing RAG pipeline
   - Stores results after successful execution

3. **API Endpoints** (`src/api/main.py`)
   - `/cache/stats` - Get cache statistics
   - `/cache/clear` - Clear cache entries

## How It Works

### Cache Flow

```
User Query
    ↓
Generate Cache Key (SHA256 hash of query)
    ↓
Check Redis Cache
    ↓
┌─────────────┬─────────────┐
│  Cache HIT  │ Cache MISS  │
│             │             │
│ Return      │ Execute     │
│ Cached      │ RAG         │
│ Result      │ Pipeline    │
│ (~50ms)     │ (~2-5s)     │
│             │     ↓       │
│             │ Cache       │
│             │ Result      │
│             │     ↓       │
│             │ Return      │
│             │ Result      │
└─────────────┴─────────────┘
```

### Cache Key Generation

Cache keys are generated using SHA256 hash of the query text:

```python
query_hash = hashlib.sha256(query.encode()).hexdigest()[:16]
cache_key = f"rag_query:{query_hash}"
```

**Example:**
- Query: "What is Gemini?"
- Cache Key: `rag_query:a3f5c8d9e2b1f4a7`

### Cached Data Structure

```json
{
  "query": "What is Gemini?",
  "response": "Gemini is...",
  "sources": [
    {
      "chunk_id": "123",
      "content": "...",
      "score": 0.95
    }
  ],
  "confidence_score": 0.92,
  "validation_results": {
    "gatekeeper": {"passed": true},
    "auditor": {"passed": true},
    "strategist": {"passed": true}
  },
  "query_type": "simple",
  "metadata": {
    "from_cache": false,
    "cache_key": "rag_query:a3f5c8d9e2b1f4a7"
  }
}
```

## Configuration

### Environment Variables

```bash
# Redis Configuration
REDIS_HOST=localhost          # Redis server host
REDIS_PORT=6379              # Redis server port
REDIS_PASSWORD=              # Redis password (optional)

# Feature Flags
ENABLE_CACHING=true          # Enable/disable caching
```

### Settings (src/config/settings.py)

```python
class RedisConfig(BaseSettings):
    host: str = "localhost"
    port: int = 6379
    password: Optional[str] = None
    db: int = 0
```

## Performance Benefits

### Without Caching
- Query Processing Time: **2-5 seconds**
- Components:
  - Query Analysis: ~100ms
  - Retrieval: ~200ms
  - Context Building: ~100ms
  - LLM Generation: ~1-3s
  - Validation: ~500ms

### With Caching (Cache Hit)
- Query Processing Time: **50-100ms**
- Improvement: **95-98% faster**
- Cost Savings: No LLM API calls

### Cache Hit Rate
- Expected: 30-50% for typical usage
- Higher for FAQ-style queries
- Lower for unique/complex queries

## Usage Examples

### Basic Query (Automatic Caching)

```python
from src.graph.workflow import run_rag_query_sync

# First call - Cache MISS (slow)
result1 = run_rag_query_sync("What is Gemini?")
# Takes ~2-5 seconds

# Second call - Cache HIT (fast)
result2 = run_rag_query_sync("What is Gemini?")
# Takes ~50ms
```

### Using the Decorator

```python
from src.cache.redis_client import cache_query_result

@cache_query_result(ttl=1800, prefix="custom")
def my_expensive_function(query: str):
    # Expensive operation
    return result
```

### API Usage

**Get Cache Statistics:**
```bash
curl http://localhost:8000/cache/stats
```

Response:
```json
{
  "enabled": true,
  "connected": true,
  "keys": 42,
  "memory_used": "2.5M",
  "hits": 150,
  "misses": 100,
  "hit_rate": 60.0
}
```

**Clear Cache:**
```bash
# Clear all query caches
curl -X DELETE http://localhost:8000/cache/clear

# Clear specific pattern
curl -X DELETE "http://localhost:8000/cache/clear?pattern=rag_query:*"
```

## Cache Management

### Time-To-Live (TTL)

Default TTL: **1 hour (3600 seconds)**

Rationale:
- Balances freshness vs. performance
- Suitable for most document-based queries
- Prevents stale data for updated documents

### Cache Invalidation

Cache should be cleared when:
1. **New documents are ingested** - Old results may be incomplete
2. **Documents are updated** - Cached results may be outdated
3. **System configuration changes** - Different models/settings
4. **Manual refresh needed** - User requests fresh results

### Memory Management

Redis automatically handles memory with:
- **LRU eviction** - Removes least recently used keys when memory is full
- **TTL expiration** - Automatically removes expired keys
- **Manual clearing** - Use `/cache/clear` endpoint

## Monitoring

### Key Metrics

1. **Hit Rate** - Percentage of queries served from cache
   - Target: >30%
   - Formula: `hits / (hits + misses) * 100`

2. **Memory Usage** - Redis memory consumption
   - Monitor: Keep below 80% of allocated memory
   - Alert: If approaching limit

3. **Cache Size** - Number of cached keys
   - Typical: 100-1000 keys
   - Alert: If growing unexpectedly

### Logging

Cache operations are logged:
```
✓ Cache HIT: rag_query:a3f5c8d9e2b1f4a7
✗ Cache MISS: rag_query:b2e4d7f1c3a8e9b5
✓ Cache SET: rag_query:b2e4d7f1c3a8e9b5 (TTL: 3600s)
```

## Troubleshooting

### Cache Not Working

**Symptom:** All queries show "Cache MISS"

**Solutions:**
1. Check Redis connection:
   ```bash
   redis-cli ping
   # Should return: PONG
   ```

2. Verify `ENABLE_CACHING=true` in `.env`

3. Check Redis logs:
   ```bash
   redis-cli info
   ```

### High Memory Usage

**Symptom:** Redis using too much memory

**Solutions:**
1. Reduce TTL (shorter cache lifetime)
2. Clear old caches: `curl -X DELETE http://localhost:8000/cache/clear`
3. Configure Redis maxmemory policy:
   ```bash
   redis-cli CONFIG SET maxmemory-policy allkeys-lru
   ```

### Stale Results

**Symptom:** Cached results don't reflect new documents

**Solutions:**
1. Clear cache after ingestion
2. Reduce TTL for frequently updated content
3. Implement cache invalidation in ingestion pipeline

## Best Practices

1. **Monitor Hit Rate** - Track cache effectiveness
2. **Clear After Updates** - Invalidate cache when documents change
3. **Adjust TTL** - Balance freshness vs. performance
4. **Use Patterns** - Organize cache keys with prefixes
5. **Handle Failures** - System works without Redis (degrades gracefully)

## Security Considerations

1. **Redis Password** - Set `REDIS_PASSWORD` in production
2. **Network Security** - Use firewall rules to restrict Redis access
3. **Data Sensitivity** - Cached data includes query results
4. **Access Control** - Protect `/cache/clear` endpoint in production

## Future Enhancements

1. **Semantic Caching** - Cache similar queries (not just exact matches)
2. **Selective Caching** - Cache only high-confidence results
3. **Distributed Caching** - Redis Cluster for scalability
4. **Cache Warming** - Pre-populate cache with common queries
5. **Analytics** - Track most cached queries for insights

## References

- Redis Documentation: https://redis.io/docs/
- Redis Python Client: https://redis-py.readthedocs.io/
- Caching Strategies: https://aws.amazon.com/caching/best-practices/

---

**Last Updated:** 2026-02-11  
**Version:** 1.0.0