"""
LangGraph nodes for RAG workflow.
Each node performs a specific task in the pipeline.
"""

from typing import Dict, Any
from src.graph.state import RAGState
from src.llm.watsonx_client import get_watsonx_client
from src.embeddings.qwen_embedder import get_embedder
from src.database.postgres_client import get_postgres_client
from src.config.prompts import (
    QUERY_ANALYSIS_PROMPT,
    QUERY_PLANNING_PROMPT,
    RAG_GENERATION_PROMPT,
    GATEKEEPER_VALIDATION_PROMPT,
    AUDITOR_VALIDATION_PROMPT,
    STRATEGIST_VALIDATION_PROMPT,
    format_context
)
from src.monitoring.langfuse_client import trace_function
import time


@trace_function(name="query_analyzer_node")
def query_analyzer_node(state: RAGState) -> RAGState:
    """Analyze the query to understand intent and type"""
    query = state["query"]
    
    # Simple heuristic-based analysis
    query_lower = query.lower()
    
    # Determine query type
    if any(word in query_lower for word in ["compare", "versus", "vs", "difference"]):
        query_type = "complex"
    elif any(word in query_lower for word in ["calculate", "compute", "sum", "total"]):
        query_type = "calculation"
    elif "?" in query and len(query.split()) > 10:
        query_type = "multi_step"
    else:
        query_type = "simple"
    
    state["query_type"] = query_type
    state["intent"] = "information_retrieval"
    state["entities"] = []
    
    return state


@trace_function(name="retrieval_node")
def retrieval_node(state: RAGState) -> RAGState:
    """Retrieve relevant chunks from database"""
    query = state["query"]
    
    # Get embedder and database client
    embedder = get_embedder()
    db_client = get_postgres_client()
    
    # Generate query embedding
    query_embedding = embedder.embed_query(query)
    
    # Perform hybrid search
    results = db_client.hybrid_search(
        query_text=query,
        query_embedding=query_embedding,
        top_k=5
    )
    
    state["retrieved_chunks"] = results
    state["retrieval_scores"] = [r.get("combined_score", 0.0) for r in results]
    
    return state


@trace_function(name="context_builder_node")
def context_builder_node(state: RAGState) -> RAGState:
    """Build context from retrieved chunks"""
    chunks = state["retrieved_chunks"]
    
    # Format context
    context = format_context(chunks, max_length=4000)
    
    state["context"] = context
    state["sources"] = [
        {
            "chunk_id": str(chunk.get("chunk_id", "")),
            "content": chunk.get("content", "")[:200],
            "score": chunk.get("combined_score", 0.0)
        }
        for chunk in chunks
    ]
    
    return state


@trace_function(name="generator_node")
def generator_node(state: RAGState) -> RAGState:
    """Generate response using LLM"""
    query = state["query"]
    context = state["context"]
    
    # Create prompt
    prompt = RAG_GENERATION_PROMPT.format(
        context=context,
        query=query
    )
    
    # Generate response
    llm_client = get_watsonx_client()
    response = llm_client.generate(
        prompt=prompt,
        model_type="generation"
    )
    
    state["response"] = response
    
    return state


@trace_function(name="gatekeeper_node")
def gatekeeper_node(state: RAGState) -> RAGState:
    """Validate that response answers the question"""
    query = state["query"]
    response = state["response"]
    
    prompt = GATEKEEPER_VALIDATION_PROMPT.format(
        query=query,
        response=response
    )
    
    llm_client = get_watsonx_client()
    validation = llm_client.generate(prompt=prompt, model_type="generation")
    
    # Simple parsing
    passed = "PASS" in validation.upper()
    
    if "validation_results" not in state:
        state["validation_results"] = {}
    
    state["validation_results"]["gatekeeper"] = {
        "passed": passed,
        "reasoning": validation
    }
    
    return state


@trace_function(name="auditor_node")
def auditor_node(state: RAGState) -> RAGState:
    """Validate that response is grounded in context"""
    context = state["context"]
    response = state["response"]
    
    prompt = AUDITOR_VALIDATION_PROMPT.format(
        context=context,
        response=response
    )
    
    llm_client = get_watsonx_client()
    validation = llm_client.generate(prompt=prompt, model_type="generation")
    
    passed = "PASS" in validation.upper() and "FAIL" not in validation.upper()
    
    state["validation_results"]["auditor"] = {
        "passed": passed,
        "reasoning": validation
    }
    
    return state


@trace_function(name="strategist_node")
def strategist_node(state: RAGState) -> RAGState:
    """Validate logical consistency"""
    query = state["query"]
    response = state["response"]
    
    prompt = STRATEGIST_VALIDATION_PROMPT.format(
        query=query,
        response=response
    )
    
    llm_client = get_watsonx_client()
    validation = llm_client.generate(prompt=prompt, model_type="generation")
    
    passed = "PASS" in validation.upper() and "FAIL" not in validation.upper()
    
    state["validation_results"]["strategist"] = {
        "passed": passed,
        "reasoning": validation
    }
    
    # Calculate overall validation
    all_passed = all(
        v.get("passed", False) 
        for v in state["validation_results"].values()
    )
    state["passed_validation"] = all_passed
    state["confidence_score"] = 0.9 if all_passed else 0.5
    
    return state


# Conditional routing functions
def should_validate(state: RAGState) -> str:
    """Determine if validation is needed"""
    from src.config.settings import settings
    if settings.features.enable_validation:
        return "validate"
    return "end"


def check_validation(state: RAGState) -> str:
    """Check if validation passed"""
    if state.get("passed_validation", False):
        return "end"
    return "regenerate"


__all__ = [
    'query_analyzer_node',
    'retrieval_node',
    'context_builder_node',
    'generator_node',
    'gatekeeper_node',
    'auditor_node',
    'strategist_node',
    'should_validate',
    'check_validation'
]

# Made with Bob
