"""
Complete database reset - delete data directory, restart pgserver, recreate schema
"""

import shutil
from pathlib import Path
import psycopg2
from psycopg2.extensions import ISOLATION_LEVEL_AUTOCOMMIT
from src.database.pgserver_manager import PgServerManager

print("=" * 80)
print("🔄 COMPLETE DATABASE RESET")
print("=" * 80)
print()

# Get data directory path
data_dir = Path("data/pgdata")

print(f"1. Deleting data directory: {data_dir}")
if data_dir.exists():
    shutil.rmtree(data_dir)
    print("   ✓ Deleted old data directory")
else:
    print("   ℹ Data directory doesn't exist")

print(f"\n2. Creating fresh data directory...")
data_dir.mkdir(parents=True, exist_ok=True)
print("   ✓ Created fresh data directory")

print(f"\n3. Starting new pgserver instance...")
pg_manager = PgServerManager(data_dir=str(data_dir))
db_uri = pg_manager.get_uri()
print("   ✓ Started fresh pgserver")

print(f"\n4. Connecting to database...")
conn = psycopg2.connect(db_uri)
conn.set_isolation_level(ISOLATION_LEVEL_AUTOCOMMIT)
cursor = conn.cursor()
print("   ✓ Connected")

print(f"\n5. Creating documents table (384-dimensional vectors)...")
cursor.execute("""
    CREATE TABLE documents (
        id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        content TEXT NOT NULL,
        embedding vector(384),
        metadata JSONB,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
""")
print("   ✓ documents table created")

print(f"\n6. Creating vector index...")
cursor.execute("""
    CREATE INDEX documents_embedding_idx 
    ON documents USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 100);
""")
print("   ✓ Vector index created")

print(f"\n7. Creating full-text search index...")
cursor.execute("""
    CREATE INDEX documents_content_idx 
    ON documents USING gin(to_tsvector('english', content));
""")
print("   ✓ Full-text search index created")

print(f"\n8. Creating query_logs table...")
cursor.execute("""
    CREATE TABLE query_logs (
        id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        query_text TEXT NOT NULL,
        response TEXT,
        retrieved_chunks JSONB,
        validation_results JSONB,
        user_id TEXT,
        session_id TEXT,
        latency_ms INTEGER,
        token_count_input INTEGER,
        token_count_output INTEGER,
        cost_usd DECIMAL(10, 6),
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
""")
print("   ✓ query_logs table created")

# Verify schema
print(f"\n9. Verifying schema...")
cursor.execute("""
    SELECT column_name, data_type 
    FROM information_schema.columns 
    WHERE table_name = 'documents'
    ORDER BY ordinal_position
""")
print("   Documents table columns:")
for row in cursor.fetchall():
    print(f"     - {row[0]}: {row[1]}")

cursor.close()
conn.close()

print()
print("=" * 80)
print("✅ COMPLETE RESET SUCCESSFUL!")
print("=" * 80)
print()
print("Database is now completely fresh with:")
print("  - 384-dimensional vector schema")
print("  - No old data")
print("  - Ready for all-MiniLM-L6-v2 embeddings")
print()
print("Next: Run 'uv run python ingest_with_minilm.py'")

# Made with Bob
