"""
FAQ Bot Data Pipeline - Document Processing and Index Building

This module handles:
1. Loading and parsing the FAQ document
2. Intelligent text chunking with overlap
3. Generating embeddings for all chunks
4. Storing embeddings and metadata for retrieval

Technical choices:
- Sentence-based chunking with overlap to preserve context
- OpenAI text-embedding-3-small for high-quality embeddings
- FAISS for efficient vector similarity search
- JSON storage for chunk metadata and embeddings
"""

import os
import json
import numpy as np
import tiktoken
from typing import List, Dict, Tuple
from dotenv import load_dotenv
import openai
from sentence_transformers import SentenceTransformer
import faiss

# Load environment variables
load_dotenv()

class DocumentProcessor:
    """Handles document loading and text chunking operations."""
    
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        """
        Initialize the document processor.
        
        Args:
            chunk_size: Target size for each text chunk in tokens
            chunk_overlap: Number of tokens to overlap between chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.tokenizer = tiktoken.get_encoding("cl100k_base")
    
    def load_document(self, file_path: str) -> str:
        """Load document from file path."""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                return file.read()
        except FileNotFoundError:
            raise FileNotFoundError(f"Document not found at {file_path}")
        except Exception as e:
            raise Exception(f"Error loading document: {str(e)}")
    
    def count_tokens(self, text: str) -> int:
        """Count tokens in text using tiktoken."""
        return len(self.tokenizer.encode(text))
    
    def chunk_by_sentences(self, text: str) -> List[Dict]:
        """
        Chunk text by sentences with intelligent overlap.
        
        This method:
        1. Splits text into sentences
        2. Groups sentences into chunks of target size
        3. Adds overlap between chunks to preserve context
        4. Ensures minimum chunk quality and size
        
        Returns:
            List of chunk dictionaries with text, tokens, and metadata
        """
        # Split into sentences (simple approach - can be enhanced with spaCy/NLTK)
        sentences = [s.strip() for s in text.split('.') if s.strip()]
        
        chunks = []
        current_chunk = []
        current_tokens = 0
        chunk_id = 0
        
        for i, sentence in enumerate(sentences):
            sentence_tokens = self.count_tokens(sentence)
            
            # If adding this sentence exceeds chunk size, finalize current chunk
            if current_tokens + sentence_tokens > self.chunk_size and current_chunk:
                chunk_text = '. '.join(current_chunk) + '.'
                chunks.append({
                    'id': chunk_id,
                    'text': chunk_text,
                    'tokens': current_tokens,
                    'start_sentence': i - len(current_chunk),
                    'end_sentence': i - 1
                })
                
                # Start new chunk with overlap
                overlap_sentences = current_chunk[-self.chunk_overlap//50:] if len(current_chunk) > self.chunk_overlap//50 else current_chunk
                current_chunk = overlap_sentences
                current_tokens = sum(self.count_tokens(s) for s in current_chunk)
                chunk_id += 1
            
            current_chunk.append(sentence)
            current_tokens += sentence_tokens
        
        # Add final chunk if it exists
        if current_chunk:
            chunk_text = '. '.join(current_chunk) + '.'
            chunks.append({
                'id': chunk_id,
                'text': chunk_text,
                'tokens': current_tokens,
                'start_sentence': len(sentences) - len(current_chunk),
                'end_sentence': len(sentences) - 1
            })
        
        return chunks

class EmbeddingGenerator:
    """Handles embedding generation using OpenAI or SentenceTransformers."""
    
    def __init__(self, model_type: str = "openai", model_name: str = None):
        """
        Initialize embedding generator.
        
        Args:
            model_type: "openai" or "sentence_transformers"
            model_name: Specific model name to use
        """
        self.model_type = model_type
        
        if model_type == "openai":
            self.client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
            self.model_name = model_name or os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
        elif model_type == "sentence_transformers":
            self.model_name = model_name or "all-MiniLM-L6-v2"
            self.model = SentenceTransformer(self.model_name)
        else:
            raise ValueError("model_type must be 'openai' or 'sentence_transformers'")
    
    def generate_embedding(self, text: str) -> np.ndarray:
        """Generate embedding for a single text."""
        if self.model_type == "openai":
            response = self.client.embeddings.create(
                model=self.model_name,
                input=text
            )
            return np.array(response.data[0].embedding)
        else:
            return self.model.encode(text)
    
    def generate_embeddings_batch(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for multiple texts efficiently."""
        if self.model_type == "openai":
            embeddings = []
            # Process in batches to respect API limits
            batch_size = 100
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i + batch_size]
                response = self.client.embeddings.create(
                    model=self.model_name,
                    input=batch
                )
                batch_embeddings = [np.array(item.embedding) for item in response.data]
                embeddings.extend(batch_embeddings)
            return np.array(embeddings)
        else:
            return self.model.encode(texts)

class VectorIndex:
    """Handles vector storage and similarity search using FAISS."""
    
    def __init__(self, dimension: int):
        """Initialize FAISS index with given dimension."""
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)  # Inner product for cosine similarity
        self.chunks_metadata = []
    
    def add_embeddings(self, embeddings: np.ndarray, chunks: List[Dict]):
        """Add embeddings and corresponding chunk metadata to index."""
        # Ensure embeddings are float32 and contiguous
        embeddings = embeddings.astype('float32')
        if not embeddings.flags['C_CONTIGUOUS']:
            embeddings = np.ascontiguousarray(embeddings)
        
        # Manual L2 normalization for cosine similarity
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / (norms + 1e-8)  # Add small epsilon to avoid division by zero
        
        self.index.add(embeddings)
        self.chunks_metadata.extend(chunks)
    
    def search(self, query_embedding: np.ndarray, k: int = 5) -> Tuple[np.ndarray, np.ndarray]:
        """Search for similar embeddings."""
        # Normalize query embedding manually
        query_embedding = query_embedding.reshape(1, -1).astype('float32')
        norm = np.linalg.norm(query_embedding, axis=1, keepdims=True)
        query_embedding = query_embedding / (norm + 1e-8)
        
        scores, indices = self.index.search(query_embedding, k)
        return scores[0], indices[0]
    
    def save_index(self, index_path: str, metadata_path: str):
        """Save FAISS index and metadata to files."""
        faiss.write_index(self.index, index_path)
        with open(metadata_path, 'w') as f:
            json.dump(self.chunks_metadata, f, indent=2)
    
    def load_index(self, index_path: str, metadata_path: str):
        """Load FAISS index and metadata from files."""
        self.index = faiss.read_index(index_path)
        with open(metadata_path, 'r') as f:
            self.chunks_metadata = json.load(f)

def build_faq_index(
    document_path: str,
    output_dir: str = "data",
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    embedding_model: str = "openai"
) -> Dict:
    """
    Main function to build the FAQ index from document.
    
    Args:
        document_path: Path to the FAQ document
        output_dir: Directory to save index files
        chunk_size: Target chunk size in tokens
        chunk_overlap: Overlap between chunks in tokens
        embedding_model: "openai" or "sentence_transformers"
    
    Returns:
        Dictionary with processing statistics
    """
    print("🚀 Starting FAQ index building process...")
    
    # Initialize components
    processor = DocumentProcessor(chunk_size, chunk_overlap)
    embedder = EmbeddingGenerator(embedding_model)
    
    # Load and process document
    print("Loading document...")
    document_text = processor.load_document(document_path)
    print(f"Document loaded: {len(document_text)} characters")
    
    # Chunk the document
    print("Chunking document...")
    chunks = processor.chunk_by_sentences(document_text)
    print(f"Created {len(chunks)} chunks")
    
    # Validate minimum chunk requirement
    if len(chunks) < 20:
        raise ValueError(f"Only {len(chunks)} chunks created. Minimum 20 required. Consider reducing chunk_size.")
    
    # Generate embeddings
    print("Generating embeddings...")
    chunk_texts = [chunk['text'] for chunk in chunks]
    embeddings = embedder.generate_embeddings_batch(chunk_texts)
    print(f"Generated embeddings with dimension: {embeddings.shape[1]}")
    
    # Build and save index
    print("Building vector index...")
    vector_index = VectorIndex(embeddings.shape[1])
    vector_index.add_embeddings(embeddings, chunks)
    
    # Save to files
    os.makedirs(output_dir, exist_ok=True)
    index_path = os.path.join(output_dir, "faq_index.faiss")
    metadata_path = os.path.join(output_dir, "chunks_metadata.json")
    
    vector_index.save_index(index_path, metadata_path)
    
    # Save processing statistics
    stats = {
        "total_chunks": len(chunks),
        "embedding_dimension": embeddings.shape[1],
        "average_chunk_tokens": np.mean([chunk['tokens'] for chunk in chunks]),
        "model_used": embedder.model_name,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap
    }
    
    stats_path = os.path.join(output_dir, "index_stats.json")
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    
    print("Index building completed successfully!")
    print(f"Statistics: {stats}")
    
    return stats

if __name__ == "__main__":
    # Build the index with default settings
    try:
        stats = build_faq_index(
            document_path="data/faq_document.txt",
            output_dir="data",
            chunk_size=int(os.getenv("CHUNK_SIZE", 500)),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", 50)),
            embedding_model="openai"
        )
        print("🎉 FAQ index ready for queries!")
    except Exception as e:
        print(f"❌ Error building index: {str(e)}")
        raise
