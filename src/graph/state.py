"""
LangGraph state definition for RAG workflow.
"""

from typing import TypedDict, List, Dict, Any, Optional
from typing_extensions import Annotated
from langgraph.graph.message import add_messages


class RAGState(TypedDict):
    """State for RAG workflow"""
    
    # Input
    query: str
    user_id: Optional[str]
    session_id: Optional[str]
    
    # Query Analysis
    query_type: str  # simple|complex|multi_step
    intent: str
    entities: List[str]
    
    # Planning
    plan: List[Dict[str, Any]]
    current_step: int
    
    # Retrieval
    retrieved_chunks: List[Dict[str, Any]]
    retrieval_scores: List[float]
    
    # Context
    context: str
    context_summary: str
    
    # Generation
    response: str
    sources: List[Dict[str, Any]]
    
    # Validation
    validation_results: Dict[str, Any]
    confidence_score: float
    passed_validation: bool
    
    # Metadata
    messages: Annotated[List[Dict], add_messages]
    metadata: Dict[str, Any]
    error: Optional[str]
    
    # Performance
    latency_ms: int
    token_count: int
    cost_usd: float

# Made with Bob
