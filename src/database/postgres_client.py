"""
PostgreSQL client for database operations using pgserver.
Handles connections, queries, and data persistence with embedded PostgreSQL.
"""

from typing import List, Dict, Any, Optional, Tuple
import psycopg2
from psycopg2.extras import RealDictCursor, execute_values
from psycopg2.extensions import register_adapter, AsIs
import json
from contextlib import contextmanager
from src.database.pgserver_manager import get_global_server
from src.monitoring.langfuse_client import trace_function
import numpy as np


# Register numpy array adapter for pgvector
def adapt_numpy_array(numpy_array):
    return AsIs(f"'{list(numpy_array)}'::vector")

register_adapter(np.ndarray, adapt_numpy_array)


class PostgresClient:
    """Client for PostgreSQL database operations using pgserver"""
    
    def __init__(self):
        """Initialize PostgreSQL client with pgserver"""
        # Get pgserver instance and connection URI
        self.pg_manager = get_global_server()
        self.db_uri = self.pg_manager.get_uri()
        
        # Store URI for direct connection (pgserver uses Unix sockets)
        self.connection_params = None  # Will use URI directly
        print("✓ PostgreSQL client initialized (using pgserver)")
    
    @contextmanager
    def get_connection(self):
        """Context manager for database connections"""
        # Use URI directly for pgserver (Unix socket connection)
        conn = psycopg2.connect(self.db_uri)
        try:
            yield conn
            conn.commit()
        except Exception as e:
            conn.rollback()
            raise e
        finally:
            conn.close()
    
    def test_connection(self) -> bool:
        """Test database connection"""
        try:
            with self.get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT 1")
                    return True
        except Exception as e:
            print(f"⚠ Database connection failed: {e}")
            return False
    
    @trace_function(name="insert_document")
    def insert_document(
        self,
        filename: str,
        file_type: str,
        file_path: str = None,
        file_size: int = None,
        metadata: Dict = None
    ) -> str:
        """Insert document and return ID"""
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO documents (filename, file_type, file_path, file_size, metadata)
                    VALUES (%s, %s, %s, %s, %s)
                    RETURNING id
                """, (filename, file_type, file_path, file_size, json.dumps(metadata or {})))
                return str(cur.fetchone()[0])
    
    @trace_function(name="insert_chunks_batch")
    def insert_chunks_batch(self, chunks: List[Dict[str, Any]]) -> List[str]:
        """Batch insert chunks with embeddings into documents table"""
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                # Prepare data for simple documents table schema
                values = [
                    (
                        chunk['content'],
                        chunk.get('embedding'),
                        json.dumps(chunk.get('metadata', {}))
                    )
                    for chunk in chunks
                ]
                
                # Execute batch insert into documents table
                execute_values(cur, """
                    INSERT INTO documents
                    (content, embedding, metadata)
                    VALUES %s
                    RETURNING id
                """, values)
                
                return [str(row[0]) for row in cur.fetchall()]
    
    @trace_function(name="vector_search")
    def vector_search(
        self,
        query_embedding: List[float],
        top_k: int = 10,
        threshold: float = 0.0
    ) -> List[Dict[str, Any]]:
        """Search for similar chunks using vector similarity"""
        with self.get_connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                # Direct vector similarity search using cosine distance
                # Get top-k results, then filter by threshold if needed
                cur.execute("""
                    SELECT
                        id,
                        content,
                        metadata,
                        1 - (embedding <=> %s::vector) as similarity
                    FROM documents
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s
                """, (query_embedding, query_embedding, top_k))
                
                results = [dict(row) for row in cur.fetchall()]
                
                # Filter by threshold if specified
                if threshold > 0:
                    results = [r for r in results if r['similarity'] >= threshold]
                
                return results
    
    @trace_function(name="keyword_search")
    def keyword_search(
        self,
        query_text: str,
        top_k: int = 10
    ) -> List[Dict[str, Any]]:
        """Search using full-text search"""
        with self.get_connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("""
                    SELECT 
                        id as chunk_id,
                        document_id,
                        content,
                        summary,
                        ts_rank(to_tsvector('english', content), 
                               plainto_tsquery('english', %s)) as keyword_score
                    FROM chunks
                    WHERE to_tsvector('english', content) @@ plainto_tsquery('english', %s)
                    ORDER BY keyword_score DESC
                    LIMIT %s
                """, (query_text, query_text, top_k))
                return [dict(row) for row in cur.fetchall()]
    
    @trace_function(name="hybrid_search")
    def hybrid_search(
        self,
        query_text: str,
        query_embedding: List[float],
        top_k: int = 10
    ) -> List[Dict[str, Any]]:
        """Hybrid search combining vector and keyword search"""
        with self.get_connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("""
                    SELECT * FROM hybrid_search(%s, %s::vector, %s)
                """, (query_text, query_embedding, top_k))
                return [dict(row) for row in cur.fetchall()]
    
    def get_document(self, document_id: str) -> Optional[Dict[str, Any]]:
        """Get document by ID"""
        with self.get_connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("SELECT * FROM documents WHERE id = %s", (document_id,))
                row = cur.fetchone()
                return dict(row) if row else None
    
    def get_chunks_by_document(self, document_id: str) -> List[Dict[str, Any]]:
        """Get all chunks for a document"""
        with self.get_connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("""
                    SELECT * FROM chunks 
                    WHERE document_id = %s 
                    ORDER BY chunk_index
                """, (document_id,))
                return [dict(row) for row in cur.fetchall()]
    
    @trace_function(name="log_query")
    def log_query(
        self,
        query: str,
        query_embedding: List[float],
        retrieved_chunk_ids: List[str],
        response: str,
        validation_results: Dict = None,
        user_id: str = None,
        session_id: str = None,
        latency_ms: int = None,
        token_count_input: int = None,
        token_count_output: int = None,
        cost_usd: float = None
    ) -> str:
        """Log query execution"""
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO query_logs 
                    (query, query_embedding, retrieved_chunk_ids, response, 
                     validation_results, user_id, session_id, latency_ms,
                     token_count_input, token_count_output, cost_usd, metadata)
                    VALUES (%s, %s::vector, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    RETURNING id
                """, (
                    query, query_embedding, retrieved_chunk_ids, response,
                    json.dumps(validation_results or {}), user_id, session_id,
                    latency_ms, token_count_input, token_count_output, cost_usd,
                    json.dumps({})
                ))
                return str(cur.fetchone()[0])
    
    def get_document_stats(self) -> List[Dict[str, Any]]:
        """Get document statistics"""
        with self.get_connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("SELECT * FROM document_stats ORDER BY created_at DESC")
                return [dict(row) for row in cur.fetchall()]
    
    def get_query_performance(self, hours: int = 24) -> List[Dict[str, Any]]:
        """Get query performance metrics"""
        with self.get_connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("""
                    SELECT * FROM query_performance 
                    WHERE hour >= NOW() - INTERVAL '%s hours'
                    ORDER BY hour DESC
                """, (hours,))
                return [dict(row) for row in cur.fetchall()]


# Global client instance
_client: Optional[PostgresClient] = None


def get_postgres_client() -> PostgresClient:
    """Get or create global PostgreSQL client instance"""
    global _client
    if _client is None:
        _client = PostgresClient()
    return _client


__all__ = ['PostgresClient', 'get_postgres_client']

# Made with Bob
