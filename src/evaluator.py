"""
FAQ Bot Evaluator Agent - Answer Quality Assessment

This module provides automated evaluation of RAG system responses based on:
1. Chunk relevance to the user question
2. Answer accuracy and completeness
3. Answer coherence and helpfulness
4. Overall quality scoring (0-10 scale)

The evaluator uses LLM-based assessment with structured criteria.
"""

import os
import json
import numpy as np
from typing import Dict, List, Any, Tuple
from dotenv import load_dotenv
import openai

# Load environment variables
load_dotenv()

class AnswerEvaluator:
    """Evaluates the quality of FAQ bot responses."""
    
    def __init__(self, model: str = None):
        """
        Initialize the evaluator.
        
        Args:
            model: OpenAI model to use for evaluation (defaults to gpt-3.5-turbo)
        """
        self.client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.model = model or os.getenv("CHAT_MODEL", "gpt-3.5-turbo")
    
    def evaluate_chunk_relevance(self, user_question: str, chunks_related: List[Dict]) -> Tuple[float, str]:
        """
        Evaluate how relevant the retrieved chunks are to the user question.
        
        Args:
            user_question: The original user question
            chunks_related: List of retrieved chunks with similarity scores
        
        Returns:
            Tuple of (relevance_score, explanation)
        """
        if not chunks_related:
            return 0.0, "No chunks were retrieved for the question."
        
        # Prepare chunks text for evaluation
        chunks_text = "\n\n".join([
            f"Chunk {i+1} (similarity: {chunk['similarity_score']:.3f}):\n{chunk['text'][:300]}..."
            for i, chunk in enumerate(chunks_related)
        ])
        
        prompt = f"""Evaluate how relevant the retrieved document chunks are to answering the user's question.

User Question: {user_question}

Retrieved Chunks:
{chunks_text}

Rate the overall relevance on a scale of 0-10 where:
- 0-2: Completely irrelevant chunks
- 3-4: Somewhat related but missing key information
- 5-6: Moderately relevant with some useful information
- 7-8: Highly relevant with most needed information
- 9-10: Perfectly relevant chunks that fully address the question

Provide your rating as a single number (0-10) followed by a brief explanation."""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=200
            )
            
            content = response.choices[0].message.content.strip()
            
            # Extract score from response
            lines = content.split('\n')
            score_line = lines[0].strip()
            
            # Try to extract numeric score
            score = 0.0
            for char in score_line:
                if char.isdigit():
                    score = float(char)
                    break
            
            # Handle decimal scores like "7.5"
            try:
                if '.' in score_line:
                    score = float(score_line.split()[0])
                elif score_line.replace('.', '').isdigit():
                    score = float(score_line)
            except:
                pass
            
            explanation = '\n'.join(lines[1:]).strip() if len(lines) > 1 else content
            
            return min(max(score, 0.0), 10.0), explanation
        
        except Exception as e:
            return 5.0, f"Error evaluating chunk relevance: {str(e)}"
    
    def evaluate_answer_quality(self, user_question: str, system_answer: str, chunks_related: List[Dict]) -> Tuple[float, str]:
        """
        Evaluate the quality of the generated answer.
        
        Args:
            user_question: The original user question
            system_answer: The generated answer
            chunks_related: The chunks used to generate the answer
        
        Returns:
            Tuple of (quality_score, explanation)
        """
        # Prepare context for evaluation
        context_summary = f"Based on {len(chunks_related)} retrieved chunks with average similarity {np.mean([c['similarity_score'] for c in chunks_related]):.3f}" if chunks_related else "No context chunks available"
        
        prompt = f"""Evaluate the quality of this FAQ bot answer based on multiple criteria.

User Question: {user_question}

System Answer: {system_answer}

Context: {context_summary}

Evaluate the answer on these criteria (0-10 scale each):
1. Accuracy: Is the answer factually correct based on the context?
2. Completeness: Does it fully address the user's question?
3. Clarity: Is the answer clear and well-structured?
4. Helpfulness: Would this answer satisfy the user's information need?
5. Appropriateness: Is the tone and style appropriate for HR context?

Provide an overall quality score (0-10) where:
- 0-2: Poor answer with major issues
- 3-4: Below average with significant problems
- 5-6: Average answer with some issues
- 7-8: Good answer with minor issues
- 9-10: Excellent answer that fully meets user needs

Format your response as:
Overall Score: [0-10]
Explanation: [Brief explanation of the scoring]"""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=300
            )
            
            content = response.choices[0].message.content.strip()
            
            # Extract score
            score = 5.0  # Default score
            explanation = content
            
            for line in content.split('\n'):
                if 'Overall Score:' in line or 'Score:' in line:
                    try:
                        score_part = line.split(':')[1].strip()
                        score = float(score_part.split()[0])
                        break
                    except:
                        continue
            
            return min(max(score, 0.0), 10.0), explanation
        
        except Exception as e:
            return 5.0, f"Error evaluating answer quality: {str(e)}"
    
    def evaluate_response(self, user_question: str, system_answer: str, chunks_related: List[Dict]) -> Dict[str, Any]:
        """
        Comprehensive evaluation of a FAQ bot response.
        
        Args:
            user_question: The original user question
            system_answer: The generated answer
            chunks_related: The chunks used to generate the answer
        
        Returns:
            Dictionary with detailed evaluation results
        """
        print("🔍 Evaluating response quality...")
        
        # Evaluate chunk relevance
        relevance_score, relevance_explanation = self.evaluate_chunk_relevance(user_question, chunks_related)
        
        # Evaluate answer quality
        quality_score, quality_explanation = self.evaluate_answer_quality(user_question, system_answer, chunks_related)
        
        # Calculate overall score (weighted average)
        # 40% chunk relevance + 60% answer quality
        overall_score = (relevance_score * 0.4) + (quality_score * 0.6)
        
        # Determine overall assessment
        if overall_score >= 8.5:
            assessment = "Excellent"
        elif overall_score >= 7.0:
            assessment = "Good"
        elif overall_score >= 5.5:
            assessment = "Average"
        elif overall_score >= 3.0:
            assessment = "Below Average"
        else:
            assessment = "Poor"
        
        # Compile evaluation results
        evaluation = {
            "overall_score": round(overall_score, 1),
            "assessment": assessment,
            "detailed_scores": {
                "chunk_relevance": round(relevance_score, 1),
                "answer_quality": round(quality_score, 1)
            },
            "explanations": {
                "chunk_relevance": relevance_explanation,
                "answer_quality": quality_explanation,
                "overall": f"Overall assessment: {assessment} ({overall_score:.1f}/10). "
                          f"Chunk relevance: {relevance_score:.1f}/10, Answer quality: {quality_score:.1f}/10."
            },
            "metrics": {
                "chunks_used": len(chunks_related),
                "avg_chunk_similarity": round(np.mean([c['similarity_score'] for c in chunks_related]), 3) if chunks_related else 0.0,
                "answer_length": len(system_answer.split()),
                "model_used": self.model
            }
        }
        
        return evaluation

def evaluate_query_response(response_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Convenience function to evaluate a query response dictionary.
    
    Args:
        response_data: Dictionary from query.py with user_question, system_answer, chunks_related
    
    Returns:
        Evaluation results dictionary
    """
    evaluator = AnswerEvaluator()
    
    return evaluator.evaluate_response(
        user_question=response_data["user_question"],
        system_answer=response_data["system_answer"],
        chunks_related=response_data["chunks_related"]
    )

def main():
    """Main function for command line evaluation."""
    import argparse
    
    parser = argparse.ArgumentParser(description="FAQ Bot Response Evaluator")
    parser.add_argument("--input", "-i", type=str, required=True, 
                       help="JSON file containing query response to evaluate")
    parser.add_argument("--output", "-o", type=str, 
                       help="Output file for evaluation results")
    
    args = parser.parse_args()
    
    try:
        # Load response data
        with open(args.input, 'r') as f:
            response_data = json.load(f)
        
        # Evaluate the response
        evaluation = evaluate_query_response(response_data)
        
        # Print results
        print(f"\n📊 Evaluation Results:")
        print(f"Overall Score: {evaluation['overall_score']}/10 ({evaluation['assessment']})")
        print(f"Chunk Relevance: {evaluation['detailed_scores']['chunk_relevance']}/10")
        print(f"Answer Quality: {evaluation['detailed_scores']['answer_quality']}/10")
        print(f"\n💭 Explanation: {evaluation['explanations']['overall']}")
        
        # Save results if output file specified
        if args.output:
            with open(args.output, 'w') as f:
                json.dump(evaluation, f, indent=2)
            print(f"\n💾 Evaluation saved to {args.output}")
        
    except FileNotFoundError:
        print(f"❌ Error: Input file {args.input} not found")
    except json.JSONDecodeError:
        print(f"❌ Error: Invalid JSON in input file {args.input}")
    except Exception as e:
        print(f"❌ Error: {str(e)}")

if __name__ == "__main__":
    main()
