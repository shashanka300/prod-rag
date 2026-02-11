"""Cache module for Redis-based query caching"""
from src.cache.redis_client import get_redis_client, cache_query_result

__all__ = ['get_redis_client', 'cache_query_result']

# Made with Bob
