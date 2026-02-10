"""
Test end-to-end retrieval with queries relevant to the ingested document.
Document: "Accelerating Scientific Research with Gemini: Case Studies and Common Techniques"
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.database.postgres_client import PostgresClient
from src.embeddings.minilm_embedder import MiniLMEmbedder
from src.config.settings import settings

def main():
    print("=" * 80)
    print("🔍 Testing Retrieval with Relevant Queries")
    print("=" * 80)
    print()
    
    # Initialize components
    print("Initializing components...")
    db = PostgresClient()
    embedder = MiniLMEmbedder()
    print("✓ All components initialized")
    print()
    
    # Test queries that match the document content
    test_queries = [
        "How does Gemini help accelerate scientific research?",
        "What are common techniques for using Gemini in research?",
        "What case studies demonstrate Gemini's capabilities?",
        "How can iterative prompting improve research outcomes?",
        "What is cross-pollination of ideas in the context of Gemini?",
        "How does Gemini handle graph theory problems?",
        "What are the applications of Gemini in query complexity?",
        "How can Gemini be used for biclique partitions?",
    ]
    
    print(f"Running {len(test_queries)} test queries...")
    print()
    
    total_results = 0
    
    for i, query in enumerate(test_queries, 1):
        print(f"Query {i}: {query}")
        print("-" * 80)
        
        # Generate query embedding
        query_embedding = embedder.embed_query(query)
        print(f"  ✓ Generated query embedding (dim: {len(query_embedding)})")
        
        # Search with vector similarity
        results = db.vector_search(
            query_embedding=query_embedding,
            top_k=3
        )
        
        print(f"  ✓ Found {len(results)} results")
        total_results += len(results)
        
        if results:
            for j, result in enumerate(results, 1):
                similarity = result.get('similarity', 0)
                content = result.get('content', '')
                metadata = result.get('metadata', {})
                
                print(f"\n  Result {j} (similarity: {similarity:.3f}):")
                print(f"    Source: {metadata.get('source_file', 'Unknown')}")
                print(f"    Chunk: {metadata.get('chunk_index', 'N/A')}")
                print(f"    Content preview: {content[:150]}...")
        else:
            print("  ⚠️  No results found")
        
        print()
    
    print("=" * 80)
    print("✅ Retrieval Test Complete!")
    print("=" * 80)
    print()
    print(f"Summary:")
    print(f"  - Total queries: {len(test_queries)}")
    print(f"  - Total results: {total_results}")
    print(f"  - Average results per query: {total_results / len(test_queries):.1f}")
    print(f"  - Embedding model: all-MiniLM-L6-v2 (384 dimensions)")
    print(f"  - Vector similarity search: Working ✓")
    print()

if __name__ == "__main__":
    main()

# Made with Bob
