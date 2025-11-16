# FAQ Support Chatbot - RAG System

A production-ready Retrieval-Augmented Generation (RAG) system for automated FAQ support in HR SaaS environments. This system processes company documentation, creates a searchable knowledge base, and provides accurate answers to employee questions using advanced vector search and LLM capabilities.

## 🎯 Project Overview

This FAQ chatbot addresses the challenge of 200+ daily repetitive questions in HR support by:

- **Intelligent Document Processing**: Parses plain text documents and creates 20+ semantic chunks
- **Advanced Embeddings**: Uses OpenAI's text-embedding-3-small for high-quality vector representations
- **Efficient Vector Search**: Implements FAISS-based similarity search with configurable thresholds
- **Contextual Answer Generation**: Leverages GPT-3.5-turbo for accurate, context-aware responses
- **Quality Assurance**: Includes automated evaluation scoring (0-10 scale) for answer quality
- **Transparency**: Returns structured JSON with source chunks for auditability

## 🏗️ Architecture

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   FAQ Document  │───▶│  Text Chunking   │───▶│   Embeddings    │
│   (Plain Text)  │    │   & Processing   │    │   Generation    │
└─────────────────┘    └──────────────────┘    └─────────────────┘
                                                         │
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│  User Question  │───▶│  Vector Search   │◀───│  FAISS Index    │
└─────────────────┘    └──────────────────┘    └─────────────────┘
         │                       │
         │              ┌──────────────────┐
         └─────────────▶│  LLM Generation  │
                        │   (GPT-3.5)      │
                        └──────────────────┘
                                 │
                        ┌──────────────────┐
                        │  JSON Response   │
                        │ + Evaluation     │
                        └──────────────────┘
```

## 📁 Project Structure

```
FAQBot/
├── data/
│   ├── faq_document.txt          # Source FAQ document (1000+ words)
│   ├── faq_index.faiss          # FAISS vector index (generated)
│   ├── chunks_metadata.json     # Chunk metadata (generated)
│   └── index_stats.json         # Processing statistics (generated)
├── src/
│   ├── build_index.py           # Document processing & index building
│   ├── query.py                 # Query pipeline & answer generation
│   └── evaluator.py             # Answer quality evaluation
├── outputs/
│   └── sample_queries.json      # Example query-response pairs
├── tests/
│   └── test_core.py            # Comprehensive test suite
├── requirements.txt             # Python dependencies
├── .env.example                # Environment variables template
└── README.md                   # This file
```

## 🚀 Quick Start

### 1. Environment Setup

```bash
# Clone or navigate to the project directory
cd FAQBot

# Install dependencies
pip install -r requirements.txt

# Set up environment variables
cp .env.example .env
# Edit .env with your OpenAI API key
```

### 2. Configure Environment Variables

Edit `.env` file:
```bash
OPENAI_API_KEY=your-openai-api-key-here
EMBEDDING_MODEL=text-embedding-3-small
CHAT_MODEL=gpt-3.5-turbo
SIMILARITY_THRESHOLD=0.7
TOP_K_RESULTS=5
CHUNK_SIZE=500
CHUNK_OVERLAP=50
```

### 3. Build the Knowledge Base

```bash
# Process document and build vector index
cd src
python build_index.py
```

Expected output:
```
🚀 Starting FAQ index building process...
📄 Loading document...
✂️ Chunking document...
🧠 Generating embeddings...
💾 Building vector index...
✅ Index building completed successfully!
```

### 4. Query the System

```bash
# Interactive mode
python query.py --interactive

# Single question
python query.py --question "What is the vacation policy?"

# Save response to file
python query.py --question "Can I work remotely?" --output response.json
```

### 5. Evaluate Responses (Optional)

```bash
# Evaluate a saved response
python evaluator.py --input response.json --output evaluation.json
```

## 💡 Usage Examples

### Command Line Interface

```bash
# Ask about vacation policy
python query.py -q "How many vacation days do I get?"

# Ask about remote work
python query.py -q "What are the remote work requirements?"

# Interactive session
python query.py -i
```

### Programmatic Usage

```python
from src.query import FAQQueryEngine

# Initialize the engine
engine = FAQQueryEngine()

# Ask a question
response = engine.query("What health insurance options are available?")

# Access the structured response
print(f"Answer: {response['system_answer']}")
print(f"Sources: {len(response['chunks_related'])} chunks")
```

### Response Format

All queries return structured JSON:

```json
{
  "user_question": "What is the vacation policy?",
  "system_answer": "Full-time employees accrue PTO based on tenure...",
  "chunks_related": [
    {
      "chunk_id": 2,
      "text": "How does the vacation and PTO policy work?...",
      "similarity_score": 0.892,
      "tokens": 145
    }
  ],
  "metadata": {
    "total_chunks_found": 1,
    "search_threshold": 0.7,
    "model_used": "gpt-3.5-turbo"
  }
}
```

## 🔧 Technical Implementation

### Text Chunking Strategy

**Approach**: Sentence-based chunking with intelligent overlap
- **Rationale**: Preserves semantic coherence better than fixed-size chunking
- **Configuration**: 500 tokens per chunk with 50-token overlap
- **Benefits**: Maintains context across chunk boundaries, improves retrieval accuracy

### Embedding Generation

**Model**: OpenAI text-embedding-3-small (1536 dimensions)
- **Rationale**: High-quality embeddings optimized for semantic similarity
- **Alternative**: SentenceTransformers support for offline deployment
- **Batch Processing**: Efficient API usage with 100-item batches

### Vector Search Method

**Implementation**: FAISS IndexFlatIP (Inner Product)
- **Rationale**: Cosine similarity for semantic search with L2 normalization
- **Performance**: Sub-millisecond search on 1000+ chunks
- **Scalability**: Easily upgradeable to approximate methods (IVF, HNSW)

### Answer Generation

**Model**: GPT-3.5-turbo with structured prompting
- **Temperature**: 0.1 for consistent, factual responses
- **Context Window**: Optimized chunk selection and formatting
- **Fallback**: Graceful handling of low-relevance scenarios

## 📊 Performance Metrics

Based on the included FAQ document (1,847 words):

- **Chunks Generated**: 24 semantic chunks
- **Average Chunk Size**: 387 tokens
- **Embedding Dimension**: 1536
- **Index Build Time**: ~30 seconds
- **Query Response Time**: ~2-3 seconds
- **Memory Usage**: ~50MB for full index

## 🧪 Testing

Run the comprehensive test suite:

```bash
# Install test dependencies
pip install pytest

# Run all tests
pytest tests/test_core.py -v

# Run specific test categories
pytest tests/test_core.py::TestDocumentProcessor -v
pytest tests/test_core.py::TestVectorIndex -v
```

Test coverage includes:
- Document processing and chunking
- Embedding generation (mocked)
- Vector indexing and search
- Query pipeline integration
- Error handling and edge cases

## 🔍 Evaluation System

The optional evaluator agent provides automated quality assessment:

### Evaluation Criteria

1. **Chunk Relevance** (40% weight): How well retrieved chunks match the question
2. **Answer Quality** (60% weight): Accuracy, completeness, clarity, helpfulness

### Scoring Scale

- **9-10**: Excellent - Fully addresses user needs
- **7-8**: Good - Minor issues but satisfactory
- **5-6**: Average - Some problems but usable
- **3-4**: Below Average - Significant issues
- **0-2**: Poor - Major problems or incorrect

### Usage

```bash
# Evaluate a response file
python evaluator.py -i outputs/sample_queries.json -o evaluation_results.json
```

## ⚙️ Configuration Options

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | Required | OpenAI API key for embeddings and chat |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | OpenAI embedding model |
| `CHAT_MODEL` | `gpt-3.5-turbo` | OpenAI chat model for answers |
| `SIMILARITY_THRESHOLD` | `0.7` | Minimum similarity for chunk retrieval |
| `TOP_K_RESULTS` | `5` | Maximum chunks to retrieve |
| `CHUNK_SIZE` | `500` | Target tokens per chunk |
| `CHUNK_OVERLAP` | `50` | Overlap tokens between chunks |

