"""
Complete end-to-end demo of the Production RAG System.
Processes sample document and runs queries with full Langfuse tracing.
"""

import sys
from pathlib import Path
from langfuse import get_client

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.config.settings import settings
from src.ingestion.docling_parser import parse_document
from src.ingestion.chunker import chunk_document
from src.ingestion.metadata_generator import enrich_chunks
from src.embeddings.qwen_embedder import embed_documents
from src.database.postgres_client import get_postgres_client
from src.monitoring.langfuse_client import LangfuseSpan, flush

print("=" * 80)
print("🚀 Production RAG System - Complete End-to-End Demo")
print("=" * 80)
print()

# Initialize Langfuse
langfuse = get_client()
print("✓ Langfuse client initialized")
print(f"📊 View traces at: {settings.langfuse.base_url}")
print()

# Check for sample document
sample_pdf = Path("data/raw/Accelerating Scientific Research with Gemini- Case Studies and Common Techniques.pdf")

if not sample_pdf.exists():
    print(f"❌ Sample PDF not found at: {sample_pdf}")
    print("Please place a PDF file in data/raw/ directory")
    sys.exit(1)

print(f"✓ Found sample document: {sample_pdf.name}")
print()

# ============================================================================
# STEP 1: Document Processing with Langfuse Tracing
# ============================================================================

print("=" * 80)
print("STEP 1: Document Processing Pipeline")
print("=" * 80)
print()

with LangfuseSpan("document-processing", input_data={"file": str(sample_pdf)}) as span:
    
    # Parse document
    print("1.1 Parsing document with Docling...")
    with LangfuseSpan("parse-document") as parse_span:
        try:
            parsed = parse_document(str(sample_pdf))
            parse_span.update(output={
                "content_length": len(parsed.get("content", "")),
                "metadata": parsed.get("metadata", {})
            })
            print(f"    ✓ Parsed: {len(parsed.get('content', ''))} characters")
        except Exception as e:
            print(f"    ✗ Error: {e}")
            parse_span.update(output={"error": str(e)})
            sys.exit(1)
    
    # Chunk document
    print("1.2 Chunking document...")
    with LangfuseSpan("chunk-document") as chunk_span:
        try:
            chunks = chunk_document(parsed)
            chunk_span.update(output={"num_chunks": len(chunks)})
            print(f"    ✓ Created: {len(chunks)} chunks")
        except Exception as e:
            print(f"    ✗ Error: {e}")
            chunk_span.update(output={"error": str(e)})
            sys.exit(1)
    
    # Enrich chunks (first 10 for demo)
    print("1.3 Enriching chunks with metadata (first 10)...")
    with LangfuseSpan("enrich-chunks") as enrich_span:
        try:
            enriched = enrich_chunks(chunks[:10], show_progress=True)
            enrich_span.update(output={"num_enriched": len(enriched)})
            print(f"    ✓ Enriched: {len(enriched)} chunks")
        except Exception as e:
            print(f"    ✗ Error: {e}")
            enrich_span.update(output={"error": str(e)})
            sys.exit(1)
    
    # Generate embeddings
    print("1.4 Generating embeddings...")
    with LangfuseSpan("generate-embeddings") as embed_span:
        try:
            texts = [c.content for c in enriched]
            embeddings = embed_documents(texts, show_progress=True)
            embed_span.update(output={
                "num_embeddings": len(embeddings),
                "dimension": len(embeddings[0]) if embeddings else 0
            })
            print(f"    ✓ Generated: {len(embeddings)} embeddings ({len(embeddings[0])}-dim)")
        except Exception as e:
            print(f"    ✗ Error: {e}")
            embed_span.update(output={"error": str(e)})
            sys.exit(1)
    
    # Store in database
    print("1.5 Storing in database...")
    with LangfuseSpan("store-database") as db_span:
        try:
            db_client = get_postgres_client()
            
            # Insert document
            doc_id = db_client.insert_document(
                filename=sample_pdf.name,
                file_type=sample_pdf.suffix,
                file_path=str(sample_pdf),
                metadata=parsed.get("metadata", {})
            )
            
            # Insert chunks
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
            
            db_span.update(output={
                "document_id": doc_id,
                "chunks_stored": len(chunks_data)
            })
            print(f"    ✓ Stored: Document ID {doc_id}, {len(chunks_data)} chunks")
        except Exception as e:
            print(f"    ✗ Error: {e}")
            db_span.update(output={"error": str(e)})
            sys.exit(1)
    
    span.update(output={
        "document_id": doc_id,
        "total_chunks": len(chunks),
        "enriched_chunks": len(enriched),
        "status": "success"
    })

print()
print("✅ Document processing complete!")
print()

# Flush Langfuse events
flush()

# ============================================================================
# STEP 2: Query Testing with Langfuse Tracing
# ============================================================================

print("=" * 80)
print("STEP 2: Testing RAG Queries")
print("=" * 80)
print()

test_queries = [
    "What are the main topics covered in this document?",
    "Summarize the key findings",
    "What techniques are discussed?"
]

for i, query in enumerate(test_queries, 1):
    print(f"Query {i}: {query}")
    print("-" * 80)
    
    with LangfuseSpan(
        f"rag-query-{i}",
        input_data={"query": query, "query_number": i}
    ) as query_span:
        
        # Generate query embedding
        print("  2.1 Generating query embedding...")
        with LangfuseSpan("query-embedding") as qembed_span:
            try:
                query_embedding = embed_documents([query], show_progress=False)[0]
                qembed_span.update(output={"dimension": len(query_embedding)})
                print(f"      ✓ Generated embedding")
            except Exception as e:
                print(f"      ✗ Error: {e}")
                qembed_span.update(output={"error": str(e)})
                continue
        
        # Retrieve relevant chunks
        print("  2.2 Retrieving relevant chunks...")
        with LangfuseSpan("retrieval") as retrieval_span:
            try:
                results = db_client.hybrid_search(
                    query_embedding=query_embedding,
                    query_text=query,
                    top_k=5
                )
                retrieval_span.update(output={
                    "num_results": len(results),
                    "top_scores": [r.get("score", 0) for r in results[:3]]
                })
                print(f"      ✓ Retrieved {len(results)} chunks")
            except Exception as e:
                print(f"      ✗ Error: {e}")
                retrieval_span.update(output={"error": str(e)})
                continue
        
        # Display results
        print("  2.3 Top results:")
        for j, result in enumerate(results[:3], 1):
            print(f"      {j}. Score: {result.get('score', 0):.3f}")
            print(f"         Content: {result.get('content', '')[:100]}...")
        
        query_span.update(output={
            "num_results": len(results),
            "query_processed": True
        })
    
    print()
    
    # Flush after each query
    flush()

print("=" * 80)
print("✅ Complete Demo Finished!")
print("=" * 80)
print()
print(f"📊 View all traces at: {settings.langfuse.base_url}")
print()
print("Traces to look for:")
print("  - document-processing (with nested spans)")
print("  - rag-query-1, rag-query-2, rag-query-3")
print()
print("Note: Traces may take 1-2 minutes to appear in the dashboard.")
print()

# Made with Bob
