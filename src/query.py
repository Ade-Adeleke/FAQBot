"""
FAQ Bot Query Pipeline - Question Answering with RAG

This module handles:
1. Converting user questions to embeddings
2. Performing vector similarity search
3. Retrieving relevant document chunks
4. Generating contextual answers using LLM
5. Returning structured JSON responses

Technical choices:
- Cosine similarity for semantic search
- Top-k retrieval with configurable threshold
- GPT-3.5-turbo for answer generation with context
- Structured JSON output for transparency
"""

import os
import json
import numpy as np
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv
import openai
import faiss
from build_index import EmbeddingGenerator, VectorIndex

# Load environment variables
load_dotenv()

class FAQQueryEngine:
    """Main query engine for the FAQ chatbot."""
    
    def __init__(self, 
                 index_path: str = "data/faq_index.faiss",
                 metadata_path: str = "data/chunks_metadata.json",
                 embedding_model: str = "openai"):
        """
        Initialize the query engine.
        
        Args:
            index_path: Path to the FAISS index file
            metadata_path: Path to the chunks metadata JSON
            embedding_model: Type of embedding model to use
        """
        self.embedding_generator = EmbeddingGenerator(embedding_model)
        self.vector_index = VectorIndex(dimension=1536)  # Will be updated when loading
        self.openai_client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        
        # Load the pre-built index
        self.load_index(index_path, metadata_path)
        
        # Configuration
        self.top_k = int(os.getenv("TOP_K_RESULTS", 5))
        self.similarity_threshold = float(os.getenv("SIMILARITY_THRESHOLD", 0.7))
        self.chat_model = os.getenv("CHAT_MODEL", "gpt-3.5-turbo")
    
    def load_index(self, index_path: str, metadata_path: str):
        """Load the pre-built FAISS index and metadata."""
        try:
            self.vector_index.load_index(index_path, metadata_path)
            print(f"✅ Loaded index with {len(self.vector_index.chunks_metadata)} chunks")
        except FileNotFoundError:
            raise FileNotFoundError(
                f"Index files not found. Please run build_index.py first to create the index."
            )
        except Exception as e:
            raise Exception(f"Error loading index: {str(e)}")
    
    def retrieve_relevant_chunks(self, query: str, k: Optional[int] = None) -> List[Dict]:
        """
        Retrieve relevant chunks for a given query using vector similarity.
        
        Args:
            query: User question
            k: Number of chunks to retrieve (defaults to self.top_k)
        
        Returns:
            List of relevant chunks with similarity scores
        """
        k = k or self.top_k
        
        # Generate embedding for the query
        query_embedding = self.embedding_generator.generate_embedding(query)
        
        # Search for similar chunks
        scores, indices = self.vector_index.search(query_embedding, k)
        
        # Filter by similarity threshold and prepare results
        relevant_chunks = []
        for score, idx in zip(scores, indices):
            if score >= self.similarity_threshold:
                chunk = self.vector_index.chunks_metadata[idx].copy()
                chunk['similarity_score'] = float(score)
                relevant_chunks.append(chunk)
        
        return relevant_chunks
    
    def generate_answer(self, query: str, relevant_chunks: List[Dict]) -> str:
        """
        Generate an answer using LLM with retrieved context.
        
        Args:
            query: User question
            relevant_chunks: List of relevant document chunks
        
        Returns:
            Generated answer string
        """
        if not relevant_chunks:
            return "I couldn't find relevant information to answer your question. Please try rephrasing or contact HR directly for assistance."
        
        # Prepare context from relevant chunks
        context_parts = []
        for i, chunk in enumerate(relevant_chunks, 1):
            context_parts.append(f"Context {i} (relevance: {chunk['similarity_score']:.3f}):\n{chunk['text']}")
        
        context = "\n\n".join(context_parts)
        
        # Create the prompt for answer generation
        system_prompt = """You are a helpful HR assistant for an HR SaaS company. Your job is to answer employee questions based on the provided company documentation context.

Instructions:
1. Answer questions accurately based ONLY on the provided context
2. Be helpful, professional, and concise
3. If the context doesn't contain enough information, say so clearly
4. Include specific details like numbers, dates, and procedures when available
5. Structure your answer clearly with bullet points or paragraphs as appropriate
6. Do not make up information not present in the context"""

        user_prompt = f"""Question: {query}

Context from company documentation:
{context}

Please provide a comprehensive answer based on the context above."""

        try:
            response = self.openai_client.chat.completions.create(
                model=self.chat_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.1,  # Low temperature for consistent, factual responses
                max_tokens=500
            )
            
            return response.choices[0].message.content.strip()
        
        except Exception as e:
            return f"I encountered an error while generating the answer: {str(e)}. Please try again or contact support."
    
    def query(self, user_question: str) -> Dict[str, Any]:
        """
        Main query method that orchestrates the entire RAG pipeline.
        
        Args:
            user_question: The user's question
        
        Returns:
            Dictionary with user_question, system_answer, and chunks_related
        """
        try:
            # Step 1: Retrieve relevant chunks
            relevant_chunks = self.retrieve_relevant_chunks(user_question)
            
            # Step 2: Generate answer using LLM
            system_answer = self.generate_answer(user_question, relevant_chunks)
            
            # Step 3: Prepare chunks_related for output (remove internal metadata)
            chunks_related = []
            for chunk in relevant_chunks:
                chunk_info = {
                    "chunk_id": chunk["id"],
                    "text": chunk["text"],
                    "similarity_score": chunk["similarity_score"],
                    "tokens": chunk["tokens"]
                }
                chunks_related.append(chunk_info)
            
            # Step 4: Return structured response
            response = {
                "user_question": user_question,
                "system_answer": system_answer,
                "chunks_related": chunks_related,
                "metadata": {
                    "total_chunks_found": len(chunks_related),
                    "search_threshold": self.similarity_threshold,
                    "model_used": self.chat_model,
                    "timestamp": None  # Could add timestamp if needed
                }
            }
            
            return response
        
        except Exception as e:
            # Return error response in same format
            return {
                "user_question": user_question,
                "system_answer": f"I encountered an error processing your question: {str(e)}",
                "chunks_related": [],
                "metadata": {
                    "error": str(e),
                    "total_chunks_found": 0
                }
            }

class QueryInterface:
    """Simple interface for running queries from command line or other scripts."""
    
    def __init__(self):
        self.engine = FAQQueryEngine()
    
    def ask(self, question: str, output_file: Optional[str] = None) -> Dict[str, Any]:
        """
        Ask a question and optionally save the response to a file.
        
        Args:
            question: The question to ask
            output_file: Optional file path to save the JSON response
        
        Returns:
            The query response dictionary
        """
        print(f"🤔 Question: {question}")
        print("🔍 Searching for relevant information...")
        
        response = self.engine.query(question)
        
        print(f"💡 Answer: {response['system_answer']}")
        print(f"📚 Found {len(response['chunks_related'])} relevant chunks")
        
        if output_file:
            with open(output_file, 'w') as f:
                json.dump(response, f, indent=2)
            print(f"💾 Response saved to {output_file}")
        
        return response
    
    def interactive_mode(self):
        """Run in interactive mode for testing."""
        print("🤖 FAQ Bot Interactive Mode")
        print("Type 'quit' to exit, 'help' for commands")
        
        while True:
            try:
                question = input("\n❓ Your question: ").strip()
                
                if question.lower() in ['quit', 'exit', 'q']:
                    print("👋 Goodbye!")
                    break
                elif question.lower() == 'help':
                    print("Commands:")
                    print("  - Ask any HR-related question")
                    print("  - 'quit' or 'exit' to leave")
                    print("  - 'help' for this message")
                    continue
                elif not question:
                    continue
                
                response = self.ask(question)
                
                # Show chunk details if requested
                show_chunks = input("📋 Show source chunks? (y/n): ").strip().lower()
                if show_chunks == 'y':
                    for i, chunk in enumerate(response['chunks_related'], 1):
                        print(f"\nChunk {i} (score: {chunk['similarity_score']:.3f}):")
                        print(f"  {chunk['text'][:200]}...")
                
            except KeyboardInterrupt:
                print("\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"❌ Error: {str(e)}")

def main():
    """Main function for command line usage."""
    import argparse
    
    parser = argparse.ArgumentParser(description="FAQ Bot Query Interface")
    parser.add_argument("--question", "-q", type=str, help="Question to ask")
    parser.add_argument("--output", "-o", type=str, help="Output file for JSON response")
    parser.add_argument("--interactive", "-i", action="store_true", help="Run in interactive mode")
    
    args = parser.parse_args()
    
    interface = QueryInterface()
    
    if args.interactive:
        interface.interactive_mode()
    elif args.question:
        interface.ask(args.question, args.output)
    else:
        print("Please provide a question with --question or use --interactive mode")
        print("Example: python query.py --question 'What is the vacation policy?'")

if __name__ == "__main__":
    main()
