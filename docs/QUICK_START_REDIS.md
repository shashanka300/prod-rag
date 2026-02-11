# Quick Start: Redis Caching

## Prerequisites

- Redis server installed and running
- Python environment with dependencies installed

## 1. Install Redis

### macOS
```bash
brew install redis
brew services start redis
```

### Ubuntu/Debian
```bash
sudo apt-get install redis-server
sudo systemctl start redis
```

### Docker
```bash
docker run -d -p 6379:6379 redis:latest
```

## 2. Configure Environment

Update your `.env` file:

```bash
# Redis Configuration
REDIS_HOST=localhost
REDIS_PORT=6379
REDIS_PASSWORD=

# Enable Caching
ENABLE_CACHING=true
```

## 3. Verify Redis Connection

```bash
# Test Redis is running
redis-cli ping
# Should return: PONG
```

## 4. Test Caching

### Python
```python
from src.graph.workflow import run_rag_query_sync

# First query - Cache MISS (slow ~2-5s)
result1 = run_rag_query_sync("What is Gemini?")

# Same query - Cache HIT (fast ~50ms)
result2 = run_rag_query_sync("What is Gemini?")
```

### API
```bash
# Start API
uvicorn src.api.main:app --reload

# Make query (Cache MISS)
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is Gemini?"}'

# Same query (Cache HIT - much faster!)
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is Gemini?"}'

# Check cache stats
curl http://localhost:8000/cache/stats

# Clear cache
curl -X DELETE http://localhost:8000/cache/clear
```

## 5. Monitor Cache Performance

### View Cache Statistics
```bash
curl http://localhost:8000/cache/stats
```

Expected output:
```json
{
  "enabled": true,
  "connected": true,
  "keys": 15,
  "memory_used": "1.2M",
  "hits": 45,
  "misses": 30,
  "hit_rate": 60.0
}
```

### Check Redis Directly
```bash
# View all keys
redis-cli KEYS "rag_query:*"

# Get cache entry
redis-cli GET "rag_query:a3f5c8d9e2b1f4a7"

# Monitor Redis operations
redis-cli MONITOR
```

## Performance Comparison

| Scenario | Without Cache | With Cache (Hit) | Improvement |
|----------|---------------|------------------|-------------|
| Simple Query | 2-3 seconds | 50-100ms | **95-98%** |
| Complex Query | 4-5 seconds | 50-100ms | **98-99%** |
| LLM API Calls | 3-4 calls | 0 calls | **100%** |
| Cost per Query | $0.001-0.005 | $0 | **100%** |

## Troubleshooting

### Cache Not Working

1. **Check Redis is running:**
   ```bash
   redis-cli ping
   ```

2. **Check environment variable:**
   ```bash
   echo $ENABLE_CACHING
   # Should be: true
   ```

3. **Check logs:**
   Look for cache messages in application logs:
   ```
   ✓ Redis connected: localhost:6379
   ✗ Cache MISS for query: What is...
   ✓ Cache SET: rag_query:... (TTL: 3600s)
   ```

### Clear Cache if Needed

```bash
# Clear all query caches
curl -X DELETE http://localhost:8000/cache/clear

# Or use Redis CLI
redis-cli FLUSHDB
```

## Next Steps

- Read full documentation: [REDIS_CACHING.md](./REDIS_CACHING.md)
- Configure TTL for your use case
- Monitor cache hit rates
- Set up Redis persistence for production

## Production Considerations

1. **Set Redis Password:**
   ```bash
   REDIS_PASSWORD=your_secure_password
   ```

2. **Configure Persistence:**
   ```bash
   # In redis.conf
   save 900 1
   save 300 10
   save 60 10000
   ```

3. **Set Memory Limit:**
   ```bash
   # In redis.conf
   maxmemory 2gb
   maxmemory-policy allkeys-lru
   ```

4. **Monitor Performance:**
   - Track hit rate (target: >30%)
   - Monitor memory usage
   - Set up alerts for connection failures

---

**Need Help?** See [REDIS_CACHING.md](./REDIS_CACHING.md) for detailed documentation.