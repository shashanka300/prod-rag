"""
Redis client for query result caching.
Provides caching functionality to reduce redundant LLM calls and database queries.
"""

import redis
import json
import hashlib
from typing import Optional, Dict, Any, Callable
from functools import wraps
from src.config.settings import settings
import logging

logger = logging.getLogger(__name__)


class RedisClient:
    """Redis client for caching query results"""
    
    def __init__(self):
        """Initialize Redis connection"""
        self._client = None
        self._enabled = settings.features.enable_caching
        
    def _get_client(self) -> Optional[redis.Redis]:
        """Get or create Redis client connection"""
        if not self._enabled:
            return None
            
        if self._client is None:
            try:
                self._client = redis.Redis(
                    host=settings.redis.host,
                    port=settings.redis.port,
                    password=settings.redis.password,
                    db=settings.redis.db,
                    decode_responses=True,
                    socket_connect_timeout=5,
                    socket_timeout=5
                )
                # Test connection
                self._client.ping()
                logger.info(f"✓ Redis connected: {settings.redis.host}:{settings.redis.port}")
            except Exception as e:
                logger.warning(f"Redis connection failed: {e}. Caching disabled.")
                self._client = None
                self._enabled = False
                
        return self._client
    
    def _generate_cache_key(self, query: str, prefix: str = "query") -> str:
        """
        Generate a cache key from query text
        
        Args:
            query: Query text
            prefix: Key prefix for namespacing
            
        Returns:
            Cache key string
        """
        # Create hash of query for consistent key
        query_hash = hashlib.sha256(query.encode()).hexdigest()[:16]
        return f"{prefix}:{query_hash}"
    
    def get(self, key: str) -> Optional[Dict[str, Any]]:
        """
        Get cached value by key
        
        Args:
            key: Cache key
            
        Returns:
            Cached value or None if not found
        """
        client = self._get_client()
        if not client:
            return None
            
        try:
            value = client.get(key)
            if value:
                logger.info(f"✓ Cache HIT: {key}")
                return json.loads(value)
            logger.info(f"✗ Cache MISS: {key}")
            return None
        except Exception as e:
            logger.error(f"Redis get error: {e}")
            return None
    
    def set(
        self, 
        key: str, 
        value: Dict[str, Any], 
        ttl: int = 3600
    ) -> bool:
        """
        Set cached value with TTL
        
        Args:
            key: Cache key
            value: Value to cache (must be JSON serializable)
            ttl: Time to live in seconds (default: 1 hour)
            
        Returns:
            True if successful, False otherwise
        """
        client = self._get_client()
        if not client:
            return False
            
        try:
            serialized = json.dumps(value)
            client.setex(key, ttl, serialized)
            logger.info(f"✓ Cache SET: {key} (TTL: {ttl}s)")
            return True
        except Exception as e:
            logger.error(f"Redis set error: {e}")
            return False
    
    def delete(self, key: str) -> bool:
        """
        Delete cached value
        
        Args:
            key: Cache key
            
        Returns:
            True if successful, False otherwise
        """
        client = self._get_client()
        if not client:
            return False
            
        try:
            client.delete(key)
            logger.info(f"✓ Cache DELETE: {key}")
            return True
        except Exception as e:
            logger.error(f"Redis delete error: {e}")
            return False
    
    def clear_pattern(self, pattern: str) -> int:
        """
        Clear all keys matching pattern
        
        Args:
            pattern: Key pattern (e.g., "query:*")
            
        Returns:
            Number of keys deleted
        """
        client = self._get_client()
        if not client:
            return 0
            
        try:
            keys = client.keys(pattern)
            if keys:
                deleted = client.delete(*keys)
                logger.info(f"✓ Cache CLEAR: {deleted} keys matching '{pattern}'")
                return deleted
            return 0
        except Exception as e:
            logger.error(f"Redis clear error: {e}")
            return 0
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get cache statistics
        
        Returns:
            Dictionary with cache stats
        """
        client = self._get_client()
        if not client:
            return {"enabled": False}
            
        try:
            info = client.info()
            return {
                "enabled": True,
                "connected": True,
                "keys": client.dbsize(),
                "memory_used": info.get("used_memory_human", "N/A"),
                "hits": info.get("keyspace_hits", 0),
                "misses": info.get("keyspace_misses", 0),
                "hit_rate": self._calculate_hit_rate(
                    info.get("keyspace_hits", 0),
                    info.get("keyspace_misses", 0)
                )
            }
        except Exception as e:
            logger.error(f"Redis stats error: {e}")
            return {"enabled": True, "connected": False, "error": str(e)}
    
    def _calculate_hit_rate(self, hits: int, misses: int) -> float:
        """Calculate cache hit rate percentage"""
        total = hits + misses
        if total == 0:
            return 0.0
        return round((hits / total) * 100, 2)


# Global Redis client instance
_redis_client = None


def get_redis_client() -> RedisClient:
    """Get or create global Redis client instance"""
    global _redis_client
    if _redis_client is None:
        _redis_client = RedisClient()
    return _redis_client


def cache_query_result(ttl: int = 3600, prefix: str = "query"):
    """
    Decorator to cache query results
    
    Usage:
        @cache_query_result(ttl=1800, prefix="rag_query")
        def my_query_function(query: str, **kwargs):
            # expensive operation
            return result
    
    Args:
        ttl: Cache time-to-live in seconds (default: 1 hour)
        prefix: Cache key prefix for namespacing
        
    Returns:
        Decorated function with caching
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            # Extract query from args or kwargs
            query = None
            if args and isinstance(args[0], str):
                query = args[0]
            elif 'query' in kwargs:
                query = kwargs['query']
            
            if not query:
                # Can't cache without query, execute normally
                return func(*args, **kwargs)
            
            # Get Redis client
            redis_client = get_redis_client()
            
            # Generate cache key
            cache_key = redis_client._generate_cache_key(query, prefix)
            
            # Try to get from cache
            cached_result = redis_client.get(cache_key)
            if cached_result is not None:
                logger.info(f"Returning cached result for query: {query[:50]}...")
                return cached_result
            
            # Execute function
            logger.info(f"Executing function for query: {query[:50]}...")
            result = func(*args, **kwargs)
            
            # Cache result
            redis_client.set(cache_key, result, ttl)
            
            return result
        
        return wrapper
    return decorator


__all__ = [
    'RedisClient',
    'get_redis_client',
    'cache_query_result'
]

# Made with Bob