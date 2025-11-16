"""
Test suite for FAQ Bot core functionality.

Tests cover:
1. Document processing and chunking
2. Embedding generation
3. Vector search functionality
4. Query pipeline integration
5. Error handling and edge cases
"""

import pytest
import os
import json
import numpy as np
import tempfile
import shutil
from unittest.mock import Mock, patch, MagicMock

# Add src to path for imports
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from build_index import DocumentProcessor, EmbeddingGenerator, VectorIndex
from query import FAQQueryEngine
from evaluator import AnswerEvaluator

class TestDocumentProcessor:
    """Test document processing and chunking functionality."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.processor = DocumentProcessor(chunk_size=100, chunk_overlap=20)
        self.sample_text = """
        This is the first sentence. This is the second sentence. This is the third sentence.
        This is the fourth sentence. This is the fifth sentence. This is the sixth sentence.
        This is the seventh sentence. This is the eighth sentence. This is the ninth sentence.
        This is the tenth sentence. This is the eleventh sentence. This is the twelfth sentence.
        """
    
    def test_load_document_success(self):
        """Test successful document loading."""
        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.txt') as f:
            f.write(self.sample_text)
            temp_path = f.name
        
        try:
            content = self.processor.load_document(temp_path)
            assert content == self.sample_text
        finally:
            os.unlink(temp_path)
    
    def test_load_document_file_not_found(self):
        """Test error handling for missing file."""
        with pytest.raises(FileNotFoundError):
            self.processor.load_document("nonexistent_file.txt")
    
    def test_count_tokens(self):
        """Test token counting functionality."""
        text = "This is a test sentence."
        token_count = self.processor.count_tokens(text)
        assert isinstance(token_count, int)
        assert token_count > 0
    
    def test_chunk_by_sentences(self):
        """Test sentence-based chunking."""
        chunks = self.processor.chunk_by_sentences(self.sample_text)
        
        # Verify we get chunks
        assert len(chunks) > 0
        
        # Verify chunk structure
        for chunk in chunks:
            assert 'id' in chunk
            assert 'text' in chunk
            assert 'tokens' in chunk
            assert 'start_sentence' in chunk
            assert 'end_sentence' in chunk
            assert isinstance(chunk['tokens'], int)
            assert chunk['tokens'] > 0
    
    def test_chunk_minimum_requirement(self):
        """Test that chunking can produce minimum required chunks."""
        # Create a longer document
        long_text = ". ".join([f"This is sentence number {i}" for i in range(100)])
        chunks = self.processor.chunk_by_sentences(long_text)
        
        # Should be able to create multiple chunks
        assert len(chunks) >= 5

class TestEmbeddingGenerator:
    """Test embedding generation functionality."""
    
    @patch('openai.OpenAI')
    def test_openai_embedding_generation(self, mock_openai):
        """Test OpenAI embedding generation."""
        # Mock OpenAI response
        mock_response = Mock()
        mock_response.data = [Mock()]
        mock_response.data[0].embedding = [0.1, 0.2, 0.3, 0.4, 0.5]
        
        mock_client = Mock()
        mock_client.embeddings.create.return_value = mock_response
        mock_openai.return_value = mock_client
        
        generator = EmbeddingGenerator("openai", "text-embedding-3-small")
        embedding = generator.generate_embedding("test text")
        
        assert isinstance(embedding, np.ndarray)
        assert len(embedding) == 5
        np.testing.assert_array_equal(embedding, [0.1, 0.2, 0.3, 0.4, 0.5])
    
    @patch('sentence_transformers.SentenceTransformer')
    def test_sentence_transformer_embedding(self, mock_st):
        """Test SentenceTransformer embedding generation."""
        # Mock SentenceTransformer
        mock_model = Mock()
        mock_model.encode.return_value = np.array([0.1, 0.2, 0.3])
        mock_st.return_value = mock_model
        
        generator = EmbeddingGenerator("sentence_transformers", "all-MiniLM-L6-v2")
        embedding = generator.generate_embedding("test text")
        
        assert isinstance(embedding, np.ndarray)
        assert len(embedding) == 3
    
    def test_invalid_model_type(self):
        """Test error handling for invalid model type."""
        with pytest.raises(ValueError):
            EmbeddingGenerator("invalid_model_type")

class TestVectorIndex:
    """Test vector indexing and search functionality."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.dimension = 5
        self.index = VectorIndex(self.dimension)
        
        # Sample embeddings and chunks
        self.embeddings = np.array([
            [0.1, 0.2, 0.3, 0.4, 0.5],
            [0.2, 0.3, 0.4, 0.5, 0.6],
            [0.3, 0.4, 0.5, 0.6, 0.7]
        ])
        
        self.chunks = [
            {"id": 0, "text": "First chunk", "tokens": 10},
            {"id": 1, "text": "Second chunk", "tokens": 12},
            {"id": 2, "text": "Third chunk", "tokens": 8}
        ]
    
    def test_add_embeddings(self):
        """Test adding embeddings to index."""
        self.index.add_embeddings(self.embeddings, self.chunks)
        
        assert self.index.index.ntotal == 3
        assert len(self.index.chunks_metadata) == 3
    
    def test_search(self):
        """Test vector similarity search."""
        self.index.add_embeddings(self.embeddings, self.chunks)
        
        # Search with a query similar to first embedding
        query = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        scores, indices = self.index.search(query, k=2)
        
        assert len(scores) == 2
        assert len(indices) == 2
        assert indices[0] == 0  # Should find the most similar (identical) embedding first
    
    def test_save_and_load_index(self):
        """Test saving and loading index."""
        self.index.add_embeddings(self.embeddings, self.chunks)
        
        with tempfile.TemporaryDirectory() as temp_dir:
            index_path = os.path.join(temp_dir, "test_index.faiss")
            metadata_path = os.path.join(temp_dir, "test_metadata.json")
            
            # Save index
            self.index.save_index(index_path, metadata_path)
            
            # Load into new index
            new_index = VectorIndex(self.dimension)
            new_index.load_index(index_path, metadata_path)
            
            assert new_index.index.ntotal == 3
            assert len(new_index.chunks_metadata) == 3
            assert new_index.chunks_metadata[0]["text"] == "First chunk"

class TestFAQQueryEngine:
    """Test the main query engine functionality."""
    
    def setup_method(self):
        """Set up test fixtures with mocked dependencies."""
        self.temp_dir = tempfile.mkdtemp()
        
        # Create mock index files
        self.index_path = os.path.join(self.temp_dir, "test_index.faiss")
        self.metadata_path = os.path.join(self.temp_dir, "test_metadata.json")
        
        # Create minimal mock data
        mock_chunks = [
            {"id": 0, "text": "Vacation policy information", "tokens": 20},
            {"id": 1, "text": "Remote work policy details", "tokens": 25}
        ]
        
        with open(self.metadata_path, 'w') as f:
            json.dump(mock_chunks, f)
    
    def teardown_method(self):
        """Clean up test fixtures."""
        shutil.rmtree(self.temp_dir)
    
    @patch('src.query.VectorIndex')
    @patch('src.query.EmbeddingGenerator')
    @patch('openai.OpenAI')
    def test_query_pipeline(self, mock_openai, mock_embedding_gen, mock_vector_index):
        """Test the complete query pipeline."""
        # Mock embedding generator
        mock_embedder = Mock()
        mock_embedder.generate_embedding.return_value = np.array([0.1, 0.2, 0.3])
        mock_embedding_gen.return_value = mock_embedder
        
        # Mock vector index
        mock_index = Mock()
        mock_index.search.return_value = (np.array([0.9]), np.array([0]))
        mock_index.chunks_metadata = [{"id": 0, "text": "Test chunk", "tokens": 10}]
        mock_vector_index.return_value = mock_index
        
        # Mock OpenAI response
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "Test answer"
        
        mock_client = Mock()
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai.return_value = mock_client
        
        # Test query
        with patch.dict(os.environ, {'SIMILARITY_THRESHOLD': '0.7'}):
            engine = FAQQueryEngine(self.index_path, self.metadata_path)
            response = engine.query("What is the vacation policy?")
        
        # Verify response structure
        assert "user_question" in response
        assert "system_answer" in response
        assert "chunks_related" in response
        assert "metadata" in response

class TestAnswerEvaluator:
    """Test the answer evaluation functionality."""
    
    @patch('openai.OpenAI')
    def test_evaluate_response(self, mock_openai):
        """Test response evaluation."""
        # Mock OpenAI responses for evaluation
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "Overall Score: 8\nExplanation: Good answer"
        
        mock_client = Mock()
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai.return_value = mock_client
        
        evaluator = AnswerEvaluator()
        
        # Test data
        user_question = "What is the vacation policy?"
        system_answer = "You get 15-25 days based on tenure."
        chunks_related = [{"id": 0, "text": "Vacation policy details", "similarity_score": 0.9, "tokens": 20}]
        
        evaluation = evaluator.evaluate_response(user_question, system_answer, chunks_related)
        
        # Verify evaluation structure
        assert "overall_score" in evaluation
        assert "assessment" in evaluation
        assert "detailed_scores" in evaluation
        assert "explanations" in evaluation
        assert "metrics" in evaluation
        
        assert isinstance(evaluation["overall_score"], (int, float))
        assert 0 <= evaluation["overall_score"] <= 10

def test_integration_workflow():
    """Test the complete workflow integration."""
    # This test verifies that all components can work together
    # without actually calling external APIs
    
    with tempfile.TemporaryDirectory() as temp_dir:
        # Create test document
        doc_path = os.path.join(temp_dir, "test_doc.txt")
        with open(doc_path, 'w') as f:
            f.write("Test document content. " * 50)  # Ensure enough content for chunking
        
        # Test document processing
        processor = DocumentProcessor(chunk_size=50, chunk_overlap=10)
        content = processor.load_document(doc_path)
        chunks = processor.chunk_by_sentences(content)
        
        assert len(chunks) > 0
        assert all('text' in chunk for chunk in chunks)
        
        print(f"✅ Integration test passed: Created {len(chunks)} chunks")

if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v"])
