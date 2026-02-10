# Production RAG System with Watson.ai & LangGraph

A production-ready Retrieval-Augmented Generation (RAG) system built with IBM Watson.ai, LangGraph, pgserver, and comprehensive observability through Langfuse.

## 🎯 Overview

This system implements a complete production RAG architecture with:
- **Embedded PostgreSQL** using pgserver (no external DB needed)
- **Efficient embeddings** with all-MiniLM-L6-v2 (384-dim, 22MB)
- **Hybrid search** (semantic + keyword) with pgvector
- **Multi-agent orchestration** using LangGraph
- **Three-layer validation** (Gatekeeper, Auditor, Strategist)
- **Complete observability** with Langfuse tracing
- **Watson.ai LLM** for response generation

## 📊 System Status

**Current Implementation:**
- ✅ Database: 180 documents with 384-dimensional embeddings
- ✅ Embedding model: all-MiniLM-L6-v2 (22MB, fast, efficient)
- ✅ Vector search: Working with pgserver + pgvector
- ✅ Hybrid search: Implemented (vector 70% + keyword 30%)
- ✅ LLM integration: Watson.ai ready
- ✅ Orchestration: LangGraph workflows complete
- ✅ Monitoring: Langfuse tracing integrated
- ✅ API: FastAPI endpoints implemented

---

## 🚀 Quick Start

### Prerequisites
- Python 3.11+
- IBM Watson.ai account with API key
- Langfuse account (optional but recommended)

### Installation

```bash
# 1. Create virtual environment
uv venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# 2. Install dependencies
uv sync

# 3. Configure environment
cp .env.example .env
# Edit .env with your API keys

# 4. Reset database (first time or after model changes)
uv run python complete_reset.py

# 5. Extract text from PDFs
uv run python step1_extract_text.py

# 6. Ingest documents
uv run python ingest_with_minilm.py

# 7. Test retrieval
uv run python test_relevant_queries.py

# 8. Run complete demo
uv run python run_complete_demo.py

# 9. Start API server
uvicorn src.api.main:app --reload
```

---

## 🏗️ Architecture

### System Flow
```
Documents (PDF/DOCX/HTML)
    ↓
Docling Parser (structure extraction)
    ↓
Intelligent Chunking (512 tokens, 50 overlap)
    ↓
MiniLM Embeddings (384-dim)
    ↓
PostgreSQL + pgvector (embedded via pgserver)
    ↓
Hybrid Search (vector 70% + keyword 30%)
    ↓
LangGraph Orchestration
    ↓
Watson.ai Generation
    ↓
Three-Layer Validation
    ↓
Final Response
    ↓
Langfuse Observability
```

### Key Components

#### 1. Document Ingestion Pipeline
- **Docling Parser**: Extracts text, tables, and structure from documents
- **Structure-Aware Chunking**: Respects document boundaries (512 tokens, 50 overlap)
- **Metadata Generation**: Creates summaries, keywords, and hypothetical questions
- **Batch Processing**: Efficient embedding generation (batch size: 32)

#### 2. Database Layer (pgserver + pgvector)
```sql
-- Documents table
CREATE TABLE documents (
    id UUID PRIMARY KEY,
    filename VARCHAR(255),
    content TEXT,
    metadata JSONB,
    created_at TIMESTAMP
);

-- Chunks table with vector embeddings
CREATE TABLE chunks (
    id UUID PRIMARY KEY,
    document_id UUID REFERENCES documents(id),
    content TEXT,
    embedding vector(384),  -- MiniLM dimension
    metadata JSONB,
    created_at TIMESTAMP
);

-- Vector similarity index
CREATE INDEX idx_chunks_embedding ON chunks 
    USING ivfflat (embedding vector_cosine_ops);
```

#### 3. Hybrid Search System
- **Vector Search**: Semantic similarity using cosine distance (`<=>` operator)
- **Keyword Search**: PostgreSQL full-text search with BM25 ranking
- **Fusion Strategy**: Weighted combination (70% vector, 30% keyword)
- **Reranking**: Optional cross-encoder for improved precision

#### 4. LangGraph Workflow
```python
# State graph with conditional routing
User Query
    ↓
Query Analysis → Query Planner
    ↓
Conditional Router
    ├─→ Simple Query → Direct Retrieval
    ├─→ Complex Query → Multi-Agent System
    └─→ Calculation → Tool Execution
    ↓
Retrieval (parallel execution)
    ↓
Context Aggregation
    ↓
Watson.ai Generation
    ↓
Validation Pipeline
    ├─→ Gatekeeper (answers question?)
    ├─→ Auditor (grounded in context?)
    └─→ Strategist (makes sense?)
    ↓
Final Response
```

#### 5. Multi-Agent System
- **Retrieval Agent**: Finds relevant information
- **Summarization Agent**: Condenses long documents
- **Calculation Agent**: Performs numerical operations
- **Coordinator Agent**: Routes and combines outputs

#### 6. Validation Pipeline
- **Gatekeeper**: Checks if response answers the question
- **Auditor**: Verifies response is grounded in context
- **Strategist**: Evaluates logical coherence and completeness

---

## 📁 Project Structure

```
production_rag/
├── src/
│   ├── config/              # Configuration & prompts
│   ├── monitoring/          # Langfuse integration
│   ├── llm/                 # Watson.ai client
│   ├── embeddings/          # MiniLM embedder
│   ├── ingestion/           # Document processing
│   ├── database/            # PostgreSQL + pgvector
│   ├── retrieval/           # Hybrid search
│   ├── graph/               # LangGraph workflow
│   ├── agents/              # Multi-agent system
│   ├── validation/          # Validation nodes
│   ├── evaluation/          # Evaluation framework
│   └── api/                 # FastAPI endpoints
├── data/
│   ├── raw/                 # Raw documents
│   ├── processed/           # Processed chunks
│   └── pgserver_data/       # Embedded PostgreSQL data
├── tests/                   # Test suite
├── complete_reset.py        # Database reset script
├── step1_extract_text.py    # Text extraction
├── ingest_with_minilm.py    # Complete ingestion
├── test_relevant_queries.py # Retrieval testing
├── run_complete_demo.py     # End-to-end demo
├── .env                     # Environment variables
└── pyproject.toml           # UV project config
```

---

## 🔧 Configuration

### Environment Variables

```bash
# Watson.ai
WATSONX_APIKEY=your_api_key
WATSONX_PROJECT_ID=your_project_id
WATSONX_URL=https://us-south.ml.cloud.ibm.com

# Langfuse (optional)
LANGFUSE_SECRET_KEY=sk-lf-xxx
LANGFUSE_PUBLIC_KEY=pk-lf-xxx
LANGFUSE_BASE_URL=https://cloud.langfuse.com

# Embedding Model
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
EMBEDDING_DIMENSION=384

# Database (pgserver - auto-configured)
PGSERVER_DATA_DIR=./data/pgserver_data
```

### Watson.ai Models

```python
# Available models (configured in .env)
Generation: ibm/granite-3.1-8b-instruct      # 128K context
Summarization: meta-llama/llama-3.1-70b-instruct  # 128K context
Planning: mistralai/mixtral-8x7b-instruct-v01     # 32K context
```

---

## 📖 Usage Examples

### 1. Document Ingestion

```python
from src.ingestion.docling_parser import parse_document
from src.embeddings.minilm_embedder import MiniLMEmbedder
from src.database.postgres_client import PostgresClient

# Parse document
parsed = parse_document("path/to/document.pdf")

# Generate embeddings
embedder = MiniLMEmbedder()
embeddings = embedder.embed_batch(chunks, batch_size=32)

# Store in database
db = PostgresClient()
db.store_documents(documents, embeddings)
```

### 2. Querying the System

```python
from src.graph.workflow import run_rag_query_sync

# Run query with full pipeline
result = run_rag_query_sync(
    query="What is the parental leave policy?",
    user_id="user123",
    session_id="session456"
)

print(f"Answer: {result['response']}")
print(f"Sources: {len(result['sources'])}")
print(f"Confidence: {result['confidence_score']}")
```

### 3. API Usage

```bash
# Query endpoint
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What are the main topics?",
    "user_id": "user123",
    "top_k": 5
  }'

# Health check
curl "http://localhost:8000/health"
```

---

## 🧪 Testing

```bash
# Run all tests
uv run pytest

# Run specific test file
uv run pytest tests/test_embeddings.py

# Run with coverage
uv run pytest --cov=src --cov-report=html

# Test retrieval with relevant queries
uv run python test_relevant_queries.py
```

---

## 📊 Performance Metrics

### Current Performance
- **Query Latency**: ~0.5-1s (retrieval + generation)
- **Embedding Speed**: ~0.3s per batch (32 texts)
- **Database Size**: 180 documents, ~50MB
- **Memory Usage**: ~500MB (with model loaded)

### Optimization Strategies
1. **Batch Processing**: Process 32 chunks at once
2. **IVFFlat Indexing**: Fast approximate nearest neighbor search
3. **Hybrid Search**: Combines semantic and keyword matching
4. **Caching**: Reuse embeddings for repeated queries
5. **Connection Pooling**: Efficient database connections

---

## 🔍 Monitoring with Langfuse

### View Traces
1. Go to https://cloud.langfuse.com
2. Navigate to "Traces" in sidebar
3. Look for traces:
   - `document-processing` (ingestion pipeline)
   - `rag-query-*` (query processing)
   - `validation-*` (validation steps)

### Key Metrics Tracked
- Request latency (p50, p95, p99)
- Token usage and costs
- Retrieval precision/recall
- Validation scores
- Error rates

---

## 🚨 Troubleshooting

### Database Connection Issues

```bash
# Check if pgserver is running
ls data/pgserver_data/

# Reset database completely
uv run python complete_reset.py
```

### Embedding Model Issues

```bash
# Clear cache and re-download
rm -rf ~/.cache/huggingface/

# Manually download model
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"
```

### Low Similarity Scores

**Expected behavior**: all-MiniLM-L6-v2 produces scores in range 0.0-0.6 for general text. This is normal for this model.

**Solutions**:
- Use hybrid search (combines vector + keyword)
- Lower similarity threshold to 0.0
- Consider upgrading to bge-large-en-v1.5 for better quality

### Watson.ai Authentication

```bash
# Verify API key
echo $WATSONX_APIKEY

# Test connection
python -c "from src.llm.watsonx_client import get_watsonx_client; client = get_watsonx_client(); print('Connected!')"
```

---

## 🎯 Key Features

### 1. Embedded Database (pgserver)
- No external PostgreSQL installation needed
- Pip-installable: `pip install pgserver`
- Data stored in `./data/pgserver_data/`
- Full pgvector support

### 2. Efficient Embeddings
- Model: all-MiniLM-L6-v2
- Size: 22MB (100x smaller than alternatives)
- Speed: 6x faster than larger models
- Dimension: 384 (vs 768 or 1024)

### 3. Hybrid Search
- Vector search: Semantic similarity
- Keyword search: BM25 ranking
- Fusion: 70% vector + 30% keyword
- Reranking: Optional cross-encoder

### 4. Production-Ready
- Complete error handling
- Retry logic with exponential backoff
- Comprehensive logging
- Full observability with Langfuse
- API rate limiting
- Input validation

---

## 📚 Documentation

- **COMPLETE_BLOG_POST.md** - Comprehensive guide (1,450 lines)
- **PROJECT_STRUCTURE.md** - Clean project organization
- **TECHNICAL_SPECIFICATION.md** - Technical details
- **.env.example** - Configuration template

---

## 🔄 Complete Workflow

```bash
# 1. Setup environment
uv venv && source .venv/bin/activate && uv sync

# 2. Configure
cp .env.example .env  # Edit with API keys

# 3. Reset database (first time or after model changes)
uv run python complete_reset.py

# 4. Extract text from PDFs
uv run python step1_extract_text.py

# 5. Ingest documents with embeddings
uv run python ingest_with_minilm.py

# 6. Test retrieval
uv run python test_relevant_queries.py

# 7. Run complete demo
uv run python run_complete_demo.py

# 8. Start API server
uvicorn src.api.main:app --reload
```

---

## 🚀 Deployment

### Development
```bash
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
```

### Production
```bash
# Install production server
uv pip install gunicorn

# Run with Gunicorn
gunicorn src.api.main:app \
  --workers 4 \
  --worker-class uvicorn.workers.UvicornWorker \
  --bind 0.0.0.0:8000 \
  --timeout 120
```

### Docker
```bash
# Build image
docker build -t production-rag:latest .

# Run container
docker run -d \
  --name production-rag \
  -p 8000:8000 \
  --env-file .env \
  production-rag:latest
```

---

## 🎓 Learning Resources

### Key Concepts
- **RAG**: Retrieval-Augmented Generation
- **pgvector**: PostgreSQL extension for vector similarity search
- **LangGraph**: Framework for building stateful multi-agent applications
- **Langfuse**: LLM observability and tracing platform
- **Watson.ai**: IBM's enterprise LLM service

### Technical Deep Dives
- Vector embeddings and similarity search
- Hybrid search strategies (semantic + keyword)
- Multi-agent orchestration patterns
- LLM validation techniques
- Production RAG best practices

---

## 🤝 Contributing

Key areas for contribution:
- Additional document format support
- Enhanced chunking strategies
- Custom reranking models
- Evaluation metrics
- Performance optimizations

---

## 📝 License

[Your License Here]

---

## 🙏 Acknowledgments

- **IBM Watson.ai** - LLM provider
- **Docling** - Document processing
- **LangGraph** - Multi-agent orchestration
- **Langfuse** - Observability platform
- **pgserver** - Embedded PostgreSQL
- **sentence-transformers** - Embedding models

---

**Status**: Production Ready  
**Last Updated**: 2026-02-10  
**Version**: 1.0.0

For detailed implementation guide, see **COMPLETE_BLOG_POST.md** (1,450 lines with step-by-step instructions, challenges, and solutions).