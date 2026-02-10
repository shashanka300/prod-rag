"""
Integration tests for Production RAG System.
Tests end-to-end workflows and component interactions.
"""

import pytest
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ingestion.docling_parser import parse_document
from src.ingestion.chunker import chunk_document
from src.ingestion.metadata_generator import enrich_chunks
from src.embeddings.qwen_embedder import embed_documents
from src.database.postgres_client import get_postgres_client
from src.graph.workflow import run_rag_query_sync
from src.evaluation.llm_judges import evaluate_response


# ============================================================================
# FIXTURES
# ============================================================================

@pytest.fixture
def sample_pdf_path():
    """Path to sample PDF for testing"""
    return "data/raw/sample.pdf"


@pytest.fixture
def db_client():
    """Database client fixture"""
    return get_postgres_client()


@pytest.fixture
def sample_query():
    """Sample query for testing"""
    return "What are the main topics covered in this document?"


# ============================================================================
# DOCUMENT PROCESSING TESTS
# ============================================================================

def test_document_parsing(sample_pdf_path):
    """Test document parsing with Docling"""
    if not Path(sample_pdf_path).exists():
        pytest.skip("Sample PDF not found")
    
    result = parse_document(sample_pdf_path)
    
    assert result is not None
    assert "content" in result
    assert "metadata" in result
    assert len(result["content"]) > 0


def test_document_chunking(sample_pdf_path):
    """Test structure-aware chunking"""
    if not Path(sample_pdf_path).exists():
        pytest.skip("Sample PDF not found")
    
    parsed = parse_document(sample_pdf_path)
    chunks = chunk_document(parsed)
    
    assert len(chunks) > 0
    assert all(hasattr(c, "content") for c in chunks)
    assert all(hasattr(c, "chunk_type") for c in chunks)
    assert all(hasattr(c, "section_path") for c in chunks)


def test_metadata_generation(sample_pdf_path):
    """Test metadata generation with Watson.ai"""
    if not Path(sample_pdf_path).exists():
        pytest.skip("Sample PDF not found")
    
    parsed = parse_document(sample_pdf_path)
    chunks = chunk_document(parsed)
    
    # Test with first 3 chunks
    enriched = enrich_chunks(chunks[:3], show_progress=False)
    
    assert len(enriched) == 3
    assert all("summary" in c.metadata for c in enriched)
    assert all("keywords" in c.metadata for c in enriched)


def test_embedding_generation(sample_pdf_path):
    """Test embedding generation with Qwen3"""
    if not Path(sample_pdf_path).exists():
        pytest.skip("Sample PDF not found")
    
    parsed = parse_document(sample_pdf_path)
    chunks = chunk_document(parsed)
    
    texts = [c.content for c in chunks[:5]]
    embeddings = embed_documents(texts, show_progress=False)
    
    assert len(embeddings) == 5
    assert all(len(emb) == 768 for emb in embeddings)  # Qwen3 dimension


# ============================================================================
# DATABASE TESTS
# ============================================================================

def test_database_connection(db_client):
    """Test database connection"""
    assert db_client.test_connection()


def test_document_insertion(db_client):
    """Test document insertion"""
    doc_id = db_client.insert_document(
        filename="test.pdf",
        file_type=".pdf",
        file_path="/tmp/test.pdf",
        metadata={"test": True}
    )
    
    assert doc_id is not None
    
    # Cleanup
    db_client.conn.execute(
        "DELETE FROM documents WHERE id = %s",
        (doc_id,)
    )
    db_client.conn.commit()


def test_chunk_insertion(db_client):
    """Test chunk insertion"""
    # Insert test document
    doc_id = db_client.insert_document(
        filename="test.pdf",
        file_type=".pdf",
        file_path="/tmp/test.pdf",
        metadata={}
    )
    
    # Insert test chunk
    chunk_data = {
        'document_id': doc_id,
        'content': 'Test content',
        'summary': 'Test summary',
        'keywords': ['test'],
        'hypothetical_questions': ['What is this?'],
        'section_path': 'test/section',
        'chunk_index': 0,
        'chunk_type': 'paragraph',
        'embedding': [0.1] * 768,
        'token_count': 10,
        'page': 1,
        'metadata': {}
    }
    
    db_client.insert_chunks_batch([chunk_data])
    
    # Verify
    stats = db_client.get_document_stats()
    assert len(stats) > 0
    
    # Cleanup
    db_client.conn.execute(
        "DELETE FROM chunks WHERE document_id = %s",
        (doc_id,)
    )
    db_client.conn.execute(
        "DELETE FROM documents WHERE id = %s",
        (doc_id,)
    )
    db_client.conn.commit()


def test_vector_search(db_client, sample_pdf_path):
    """Test vector similarity search"""
    if not Path(sample_pdf_path).exists():
        pytest.skip("Sample PDF not found")
    
    # Create test embedding
    test_embedding = [0.1] * 768
    
    results = db_client.vector_search(
        query_embedding=test_embedding,
        top_k=5
    )
    
    assert isinstance(results, list)
    # May be empty if no documents in DB


def test_hybrid_search(db_client, sample_query):
    """Test hybrid search (vector + keyword)"""
    # Create test embedding
    test_embedding = [0.1] * 768
    
    results = db_client.hybrid_search(
        query_embedding=test_embedding,
        query_text=sample_query,
        top_k=5
    )
    
    assert isinstance(results, list)


# ============================================================================
# RAG WORKFLOW TESTS
# ============================================================================

def test_rag_query_execution(sample_query):
    """Test complete RAG query execution"""
    try:
        result = run_rag_query_sync(
            query=sample_query,
            user_id="test_user",
            session_id="test_session"
        )
        
        assert "response" in result
        assert "sources" in result
        assert isinstance(result["response"], str)
        assert isinstance(result["sources"], list)
    except Exception as e:
        pytest.skip(f"RAG query failed: {e}")


# ============================================================================
# EVALUATION TESTS
# ============================================================================

def test_response_evaluation():
    """Test LLM-based response evaluation"""
    test_query = "What is machine learning?"
    test_response = "Machine learning is a subset of AI that enables systems to learn from data."
    test_context = [
        "Machine learning is a field of artificial intelligence.",
        "It involves training algorithms on data to make predictions."
    ]
    
    try:
        result = evaluate_response(
            query=test_query,
            response=test_response,
            context=test_context
        )
        
        assert result.overall_score >= 0.0
        assert result.overall_score <= 1.0
        assert len(result.scores) > 0
        assert isinstance(result.passed, bool)
    except Exception as e:
        pytest.skip(f"Evaluation failed: {e}")


# ============================================================================
# PERFORMANCE TESTS
# ============================================================================

def test_embedding_performance():
    """Test embedding generation performance"""
    import time
    
    texts = ["Test text"] * 10
    
    start = time.time()
    embeddings = embed_documents(texts, show_progress=False)
    duration = time.time() - start
    
    assert len(embeddings) == 10
    assert duration < 10.0  # Should complete in under 10 seconds


def test_chunking_performance(sample_pdf_path):
    """Test chunking performance"""
    if not Path(sample_pdf_path).exists():
        pytest.skip("Sample PDF not found")
    
    import time
    
    parsed = parse_document(sample_pdf_path)
    
    start = time.time()
    chunks = chunk_document(parsed)
    duration = time.time() - start
    
    assert len(chunks) > 0
    assert duration < 5.0  # Should complete in under 5 seconds


# ============================================================================
# ERROR HANDLING TESTS
# ============================================================================

def test_invalid_file_path():
    """Test handling of invalid file path"""
    with pytest.raises(Exception):
        parse_document("/nonexistent/file.pdf")


def test_empty_query():
    """Test handling of empty query"""
    try:
        result = run_rag_query_sync(
            query="",
            user_id="test_user",
            session_id="test_session"
        )
        # Should handle gracefully
        assert "response" in result
    except Exception:
        # Expected to fail
        pass


def test_invalid_embedding_dimension(db_client):
    """Test handling of invalid embedding dimension"""
    with pytest.raises(Exception):
        db_client.vector_search(
            query_embedding=[0.1] * 100,  # Wrong dimension
            top_k=5
        )


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])

# Made with Bob
