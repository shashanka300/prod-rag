"""
FastAPI application for Production RAG System.
Provides REST API endpoints for document ingestion and querying.
"""

from fastapi import FastAPI, HTTPException, UploadFile, File, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from pathlib import Path
import uuid
import shutil

from src.graph.workflow import run_rag_query_sync
from src.ingestion.docling_parser import parse_document
from src.ingestion.chunker import chunk_document
from src.ingestion.metadata_generator import enrich_chunks
from src.embeddings.qwen_embedder import embed_documents
from src.database.postgres_client import get_postgres_client
from src.monitoring.langfuse_client import LangfuseSpan
from src.config.settings import settings
from src.cache.redis_client import get_redis_client

# Create FastAPI app
app = FastAPI(
    title="Production RAG System",
    description="Complete RAG system with Watson.ai, LangGraph, and Langfuse",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================================
# REQUEST/RESPONSE MODELS
# ============================================================================

class QueryRequest(BaseModel):
    """Request model for query endpoint"""
    query: str = Field(..., description="User query")
    user_id: Optional[str] = Field(None, description="User ID")
    session_id: Optional[str] = Field(None, description="Session ID")
    top_k: int = Field(5, description="Number of chunks to retrieve")


class QueryResponse(BaseModel):
    """Response model for query endpoint"""
    query: str
    response: str
    sources: List[Dict[str, Any]]
    confidence_score: float
    validation_results: Dict[str, Any]
    metadata: Dict[str, Any]


class IngestResponse(BaseModel):
    """Response model for document ingestion"""
    document_id: str
    filename: str
    chunks_created: int
    status: str
    message: str


class HealthResponse(BaseModel):
    """Response model for health check"""
    status: str
    database: bool
    embedding_service: bool
    llm_service: bool


# ============================================================================
# ENDPOINTS
# ============================================================================

@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint"""
    return {
        "message": "Production RAG System API",
        "version": "1.0.0",
        "docs": "/docs"
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    db_client = get_postgres_client()
    
    return HealthResponse(
        status="healthy",
        database=db_client.test_connection(),
        embedding_service=True,  # Assume healthy if loaded
        llm_service=True  # Assume healthy if configured
    )


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """
    Query endpoint - main RAG functionality
    
    Processes user query through complete RAG pipeline:
    1. Query analysis
    2. Retrieval
    3. Context building
    4. Generation
    5. Validation
    """
    with LangfuseTrace(
        name="api_query",
        user_id=request.user_id,
        session_id=request.session_id,
        metadata={"query": request.query}
    ) as trace:
        try:
            # Run RAG workflow
            result = run_rag_query_sync(
                query=request.query,
                user_id=request.user_id,
                session_id=request.session_id
            )
            
            # Extract response
            response = QueryResponse(
                query=request.query,
                response=result.get("response", ""),
                sources=result.get("sources", []),
                confidence_score=result.get("confidence_score", 0.0),
                validation_results=result.get("validation_results", {}),
                metadata={
                    "query_type": result.get("query_type", ""),
                    "retrieval_scores": result.get("retrieval_scores", [])
                }
            )
            
            # Add score to trace
            trace.add_score(
                "confidence",
                response.confidence_score,
                "System confidence score"
            )
            
            return response
            
        except Exception as e:
            trace.update(metadata={"error": str(e)})
            raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest", response_model=IngestResponse)
async def ingest_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...)
):
    """
    Document ingestion endpoint
    
    Uploads and processes a document:
    1. Parse document
    2. Chunk intelligently
    3. Generate metadata
    4. Create embeddings
    5. Store in database
    """
    with LangfuseTrace(
        name="api_ingest",
        metadata={"filename": file.filename}
    ) as trace:
        try:
            # Save uploaded file
            upload_dir = Path("data/uploads")
            upload_dir.mkdir(exist_ok=True)
            
            file_path = upload_dir / f"{uuid.uuid4()}_{file.filename}"
            
            with open(file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            
            # Process in background
            background_tasks.add_task(
                process_document,
                str(file_path),
                file.filename
            )
            
            return IngestResponse(
                document_id=str(uuid.uuid4()),
                filename=file.filename,
                chunks_created=0,  # Will be updated in background
                status="processing",
                message="Document uploaded and processing started"
            )
            
        except Exception as e:
            trace.update(metadata={"error": str(e)})
            raise HTTPException(status_code=500, detail=str(e))


@app.get("/documents", response_model=List[Dict[str, Any]])
async def list_documents():
    """List all documents in the system"""
    try:
        db_client = get_postgres_client()
        stats = db_client.get_document_stats()
        return stats
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/documents/{document_id}", response_model=Dict[str, Any])
async def get_document(document_id: str):
    """Get document details"""
    try:
        db_client = get_postgres_client()
        document = db_client.get_document(document_id)
        
        if not document:
            raise HTTPException(status_code=404, detail="Document not found")
        
        return document
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/cache/stats", response_model=Dict[str, Any])
async def get_cache_stats():
    """Get Redis cache statistics"""
    try:
        redis_client = get_redis_client()
        stats = redis_client.get_stats()
        return stats
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/cache/clear")
async def clear_cache(pattern: str = "rag_query:*"):
    """
    Clear cache entries matching pattern
    
    Args:
        pattern: Redis key pattern (default: "rag_query:*" clears all query caches)
    """
    try:
        redis_client = get_redis_client()
        deleted = redis_client.clear_pattern(pattern)
        return {
            "status": "success",
            "pattern": pattern,
            "deleted_keys": deleted,
            "message": f"Cleared {deleted} cache entries"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# BACKGROUND TASKS
# ============================================================================

def process_document(file_path: str, filename: str):
    """Background task to process uploaded document"""
    try:
        # Parse
        parsed = parse_document(file_path)
        
        # Chunk
        chunks = chunk_document(parsed)
        
        # Enrich (first 20 chunks for demo)
        enriched = enrich_chunks(chunks[:20], show_progress=False)
        
        # Generate embeddings
        texts = [c.content for c in enriched]
        embeddings = embed_documents(texts, show_progress=False)
        
        # Store in database
        db_client = get_postgres_client()
        
        doc_id = db_client.insert_document(
            filename=filename,
            file_type=Path(filename).suffix,
            file_path=file_path,
            metadata=parsed.get("metadata", {})
        )
        
        chunks_data = [{
            'document_id': doc_id,
            'content': chunk.content,
            'summary': chunk.metadata.get('summary'),
            'keywords': chunk.metadata.get('keywords', []),
            'hypothetical_questions': chunk.metadata.get('hypothetical_questions', []),
            'section_path': chunk.section_path,
            'chunk_index': chunk.chunk_index,
            'chunk_type': chunk.chunk_type,
            'embedding': emb,
            'token_count': chunk.token_count,
            'page': chunk.page,
            'metadata': chunk.metadata
        } for chunk, emb in zip(enriched, embeddings)]
        
        db_client.insert_chunks_batch(chunks_data)
        
        print(f"✓ Document processed: {filename} ({len(chunks_data)} chunks)")
        
    except Exception as e:
        print(f"✗ Error processing document: {e}")


# ============================================================================
# STARTUP/SHUTDOWN
# ============================================================================

@app.on_event("startup")
async def startup_event():
    """Initialize services on startup"""
    print("🚀 Starting Production RAG System API")
    print(f"   - Host: {settings.api.host}")
    print(f"   - Port: {settings.api.port}")
    print(f"   - Docs: http://{settings.api.host}:{settings.api.port}/docs")


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    print("👋 Shutting down Production RAG System API")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host=settings.api.host,
        port=settings.api.port,
        log_level=settings.api.log_level.lower()
    )

# Made with Bob
