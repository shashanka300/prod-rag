"""
Complete ingestion pipeline using all-MiniLM-L6-v2 embeddings
Loads extracted text, chunks it, generates embeddings, and stores in database
"""

import sys
import json
import gc
from pathlib import Path
from langfuse import get_client

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.config.settings import settings
from src.ingestion.chunker import chunk_document
from src.embeddings.minilm_embedder import get_embedder
from src.database.postgres_client import get_postgres_client
from src.monitoring.langfuse_client import LangfuseSpan, flush

print("=" * 80)
print("🚀 Complete Ingestion Pipeline with all-MiniLM-L6-v2")
print("=" * 80)
print()

# Initialize Langfuse
langfuse = get_client()
print("✓ Langfuse client initialized")
print(f"📊 View traces at: {settings.langfuse.base_url}")
print()

# Load extracted text
extracted_file = Path("data/processed/extracted_text.json")
if not extracted_file.exists():
    print(f"❌ Extracted text not found: {extracted_file}")
    print("Please run 'uv run python step1_extract_text.py' first")
    sys.exit(1)

print(f"Loading extracted text from: {extracted_file}")
with open(extracted_file, 'r', encoding='utf-8') as f:
    parsed = json.load(f)

print(f"✓ Loaded {len(parsed['content'])} characters")
print()

# Chunk document
print("Chunking document...")
with LangfuseSpan("chunk-document") as chunk_span:
    try:
        chunks = chunk_document(parsed)
        print(f"✓ Created {len(chunks)} chunks")
        if len(chunks) > 0:
            print(f"  Average chunk size: {sum(len(c.content) for c in chunks) // len(chunks)} chars")
    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if len(chunks) == 0:
    print("❌ No chunks created. Check the chunking logic.")
    sys.exit(1)

print()

# Initialize components
print("Initializing embedding and database...")
embedder = get_embedder()
db = get_postgres_client()
print()

# Process in batches
print("Processing and storing chunks...")
BATCH_SIZE = 32  # MiniLM can handle larger batches
total_chunks = len(chunks)
total_inserted = 0

try:
    for batch_start in range(0, total_chunks, BATCH_SIZE):
        batch_end = min(batch_start + BATCH_SIZE, total_chunks)
        batch_chunks = chunks[batch_start:batch_end]
        
        batch_num = batch_start//BATCH_SIZE + 1
        total_batches = (total_chunks + BATCH_SIZE - 1)//BATCH_SIZE
        
        print(f"Batch {batch_num}/{total_batches} (chunks {batch_start+1}-{batch_end})...")
        
        # Generate embeddings for this batch
        with LangfuseSpan(f"embed-batch-{batch_start}") as embed_span:
            texts = [chunk.content for chunk in batch_chunks]
            embeddings = embedder.embed_documents(texts)
            print(f"  ✓ Generated {len(embeddings)} embeddings")
        
        # Prepare documents for insertion
        documents = []
        for i, (chunk, embedding) in enumerate(zip(batch_chunks, embeddings)):
            documents.append({
                'content': chunk.content,
                'embedding': embedding,
                'metadata': {
                    **chunk.metadata,
                    'source_file': parsed['metadata']['source_file'],
                    'chunk_index': batch_start + i,
                    'chunk_type': chunk.chunk_type,
                    'section_path': chunk.section_path
                }
            })
        
        # Insert batch
        inserted_ids = db.insert_chunks_batch(documents)
        total_inserted += len(inserted_ids)
        print(f"  ✓ Stored {len(inserted_ids)} documents")
        
        # Force garbage collection after each batch
        gc.collect()
    
    print()
    print(f"✓ Total: {total_inserted} documents stored in database")
    
except Exception as e:
    print(f"✗ Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Flush Langfuse traces
print()
print("Flushing Langfuse traces...")
flush()

print()
print("=" * 80)
print("✅ Ingestion Complete!")
print("=" * 80)
print()
print(f"Total documents in database: {total_inserted}")
print(f"Embedding model: all-MiniLM-L6-v2 (384 dimensions)")
print(f"Database: pgserver (embedded PostgreSQL)")
print()
print("Next step: Test retrieval with queries")

# Made with Bob
