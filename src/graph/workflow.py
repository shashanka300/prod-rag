"""
Complete LangGraph workflow for RAG system.
Orchestrates the entire query-to-response pipeline.
"""

from langgraph.graph import StateGraph, END
from src.graph.state import RAGState
from src.graph.nodes import (
    query_analyzer_node,
    retrieval_node,
    context_builder_node,
    generator_node,
    gatekeeper_node,
    auditor_node,
    strategist_node,
    should_validate,
    check_validation
)
from src.cache.redis_client import get_redis_client
import logging

logger = logging.getLogger(__name__)


def create_rag_workflow() -> StateGraph:
    """
    Create the complete RAG workflow graph
    
    Flow:
    1. Query Analysis
    2. Retrieval
    3. Context Building
    4. Generation
    5. Validation (optional)
       - Gatekeeper
       - Auditor
       - Strategist
    6. End
    """
    
    # Create graph
    workflow = StateGraph(RAGState)
    
    # Add nodes
    workflow.add_node("query_analyzer", query_analyzer_node)
    workflow.add_node("retrieval", retrieval_node)
    workflow.add_node("context_builder", context_builder_node)
    workflow.add_node("generator", generator_node)
    workflow.add_node("gatekeeper", gatekeeper_node)
    workflow.add_node("auditor", auditor_node)
    workflow.add_node("strategist", strategist_node)
    
    # Set entry point
    workflow.set_entry_point("query_analyzer")
    
    # Add edges
    workflow.add_edge("query_analyzer", "retrieval")
    workflow.add_edge("retrieval", "context_builder")
    workflow.add_edge("context_builder", "generator")
    
    # Conditional validation
    workflow.add_conditional_edges(
        "generator",
        should_validate,
        {
            "validate": "gatekeeper",
            "end": END
        }
    )
    
    # Validation pipeline
    workflow.add_edge("gatekeeper", "auditor")
    workflow.add_edge("auditor", "strategist")
    workflow.add_edge("strategist", END)
    
    return workflow.compile()


# Global workflow instance
_workflow = None


def get_rag_workflow():
    """Get or create global workflow instance"""
    global _workflow
    if _workflow is None:
        _workflow = create_rag_workflow()
    return _workflow


async def run_rag_query(
    query: str,
    user_id: str = None,
    session_id: str = None
) -> dict:
    """
    Run a complete RAG query through the workflow
    
    Args:
        query: User query
        user_id: Optional user ID
        session_id: Optional session ID
        
    Returns:
        Final state with response and metadata
    """
    workflow = get_rag_workflow()
    
    # Initial state
    initial_state = {
        "query": query,
        "user_id": user_id,
        "session_id": session_id,
        "query_type": "",
        "intent": "",
        "entities": [],
        "plan": [],
        "current_step": 0,
        "retrieved_chunks": [],
        "retrieval_scores": [],
        "context": "",
        "context_summary": "",
        "response": "",
        "sources": [],
        "validation_results": {},
        "confidence_score": 0.0,
        "passed_validation": False,
        "messages": [],
        "metadata": {},
        "error": None,
        "latency_ms": 0,
        "token_count": 0,
        "cost_usd": 0.0
    }
    
    # Run workflow
    result = await workflow.ainvoke(initial_state)
    
    return result


def run_rag_query_sync(
    query: str,
    user_id: str = None,
    session_id: str = None
) -> dict:
    """
    Synchronous version of run_rag_query with Redis caching
    
    Caching Strategy:
    - Cache key is generated from query text (SHA256 hash)
    - Cached results include: response, sources, confidence_score, validation_results
    - Cache TTL: 1 hour (3600 seconds)
    - Cache is bypassed if ENABLE_CACHING=false in settings
    
    Cache Hit: Returns cached result immediately (saves ~2-5 seconds per query)
    Cache Miss: Executes full RAG pipeline and caches result
    """
    redis_client = get_redis_client()
    
    # Generate cache key from query
    cache_key = redis_client._generate_cache_key(query, prefix="rag_query")
    
    # Try to get from cache
    cached_result = redis_client.get(cache_key)
    if cached_result is not None:
        logger.info(f"✓ Cache HIT for query: {query[:50]}...")
        # Add cache metadata
        cached_result["metadata"]["from_cache"] = True
        cached_result["metadata"]["cache_key"] = cache_key
        return cached_result
    
    logger.info(f"✗ Cache MISS for query: {query[:50]}...")
    
    # Execute workflow
    workflow = get_rag_workflow()
    
    initial_state = {
        "query": query,
        "user_id": user_id,
        "session_id": session_id,
        "query_type": "",
        "intent": "",
        "entities": [],
        "plan": [],
        "current_step": 0,
        "retrieved_chunks": [],
        "retrieval_scores": [],
        "context": "",
        "context_summary": "",
        "response": "",
        "sources": [],
        "validation_results": {},
        "confidence_score": 0.0,
        "passed_validation": False,
        "messages": [],
        "metadata": {},
        "error": None,
        "latency_ms": 0,
        "token_count": 0,
        "cost_usd": 0.0
    }
    
    result = workflow.invoke(initial_state)
    
    # Prepare cacheable result (exclude large/unnecessary fields)
    cacheable_result = {
        "query": result.get("query"),
        "response": result.get("response"),
        "sources": result.get("sources", []),
        "confidence_score": result.get("confidence_score", 0.0),
        "validation_results": result.get("validation_results", {}),
        "query_type": result.get("query_type"),
        "metadata": {
            "from_cache": False,
            "cache_key": cache_key,
            "cached_at": None
        }
    }
    
    # Cache the result (TTL: 1 hour)
    redis_client.set(cache_key, cacheable_result, ttl=3600)
    
    return result


__all__ = [
    'create_rag_workflow',
    'get_rag_workflow',
    'run_rag_query',
    'run_rag_query_sync'
]

# Made with Bob
