"""
LLM-based evaluation judges for RAG system quality assessment.
Uses Watson.ai models to evaluate responses on multiple dimensions.
"""

from typing import Dict, List, Any, Optional
from pydantic import BaseModel, Field
import json

from src.llm.watsonx_client import WatsonxClient
from src.monitoring.langfuse_client import trace_function
from src.config.settings import settings


# ============================================================================
# EVALUATION MODELS
# ============================================================================

class EvaluationScore(BaseModel):
    """Single evaluation score"""
    dimension: str
    score: float = Field(..., ge=0.0, le=1.0)
    reasoning: str
    confidence: float = Field(..., ge=0.0, le=1.0)


class EvaluationResult(BaseModel):
    """Complete evaluation result"""
    query: str
    response: str
    context: List[str]
    scores: List[EvaluationScore]
    overall_score: float
    passed: bool
    feedback: str


# ============================================================================
# EVALUATION PROMPTS
# ============================================================================

RELEVANCE_JUDGE_PROMPT = """You are an expert evaluator assessing the relevance of a response to a query.

Query: {query}

Response: {response}

Evaluate the response on a scale of 0.0 to 1.0 based on:
- How directly it answers the query
- Whether it addresses all parts of the question
- If it stays on topic

Provide your evaluation in JSON format:
{{
    "score": <float between 0.0 and 1.0>,
    "reasoning": "<brief explanation>",
    "confidence": <float between 0.0 and 1.0>
}}"""


FAITHFULNESS_JUDGE_PROMPT = """You are an expert evaluator assessing whether a response is faithful to the provided context.

Query: {query}

Context:
{context}

Response: {response}

Evaluate the response on a scale of 0.0 to 1.0 based on:
- Whether all claims are supported by the context
- If there are any hallucinations or unsupported statements
- How well it uses the provided information

Provide your evaluation in JSON format:
{{
    "score": <float between 0.0 and 1.0>,
    "reasoning": "<brief explanation>",
    "confidence": <float between 0.0 and 1.0>
}}"""


COHERENCE_JUDGE_PROMPT = """You are an expert evaluator assessing the coherence and quality of a response.

Response: {response}

Evaluate the response on a scale of 0.0 to 1.0 based on:
- Logical flow and structure
- Clarity and readability
- Grammar and language quality
- Overall coherence

Provide your evaluation in JSON format:
{{
    "score": <float between 0.0 and 1.0>,
    "reasoning": "<brief explanation>",
    "confidence": <float between 0.0 and 1.0>
}}"""


COMPLETENESS_JUDGE_PROMPT = """You are an expert evaluator assessing the completeness of a response.

Query: {query}

Response: {response}

Evaluate the response on a scale of 0.0 to 1.0 based on:
- Whether it fully addresses the query
- If important aspects are covered
- Depth and thoroughness of the answer

Provide your evaluation in JSON format:
{{
    "score": <float between 0.0 and 1.0>,
    "reasoning": "<brief explanation>",
    "confidence": <float between 0.0 and 1.0>
}}"""


# ============================================================================
# LLM JUDGE
# ============================================================================

class LLMJudge:
    """LLM-based judge for evaluating RAG responses"""
    
    def __init__(self):
        """Initialize LLM judge"""
        self.client = WatsonxClient()
        self.model = settings.watsonx.model_id
    
    @trace_function(name="llm_judge_evaluate")
    def evaluate_dimension(
        self,
        dimension: str,
        prompt: str,
        **kwargs
    ) -> EvaluationScore:
        """
        Evaluate a single dimension using LLM judge
        
        Args:
            dimension: Evaluation dimension name
            prompt: Prompt template
            **kwargs: Variables for prompt formatting
        
        Returns:
            EvaluationScore with score, reasoning, and confidence
        """
        # Format prompt
        formatted_prompt = prompt.format(**kwargs)
        
        # Generate evaluation
        response = self.client.generate(
            prompt=formatted_prompt,
            max_tokens=300,
            temperature=0.1  # Low temperature for consistent evaluation
        )
        
        # Parse JSON response
        try:
            result = json.loads(response)
            return EvaluationScore(
                dimension=dimension,
                score=float(result["score"]),
                reasoning=result["reasoning"],
                confidence=float(result["confidence"])
            )
        except (json.JSONDecodeError, KeyError, ValueError) as e:
            # Fallback if parsing fails
            return EvaluationScore(
                dimension=dimension,
                score=0.5,
                reasoning=f"Failed to parse evaluation: {str(e)}",
                confidence=0.0
            )
    
    @trace_function(name="llm_judge_full_evaluation")
    def evaluate_response(
        self,
        query: str,
        response: str,
        context: List[str],
        dimensions: Optional[List[str]] = None
    ) -> EvaluationResult:
        """
        Perform complete evaluation of a RAG response
        
        Args:
            query: User query
            response: Generated response
            context: Retrieved context chunks
            dimensions: Dimensions to evaluate (default: all)
        
        Returns:
            EvaluationResult with scores for all dimensions
        """
        if dimensions is None:
            dimensions = ["relevance", "faithfulness", "coherence", "completeness"]
        
        scores = []
        context_text = "\n\n".join(context)
        
        # Evaluate each dimension
        if "relevance" in dimensions:
            scores.append(self.evaluate_dimension(
                "relevance",
                RELEVANCE_JUDGE_PROMPT,
                query=query,
                response=response
            ))
        
        if "faithfulness" in dimensions:
            scores.append(self.evaluate_dimension(
                "faithfulness",
                FAITHFULNESS_JUDGE_PROMPT,
                query=query,
                response=response,
                context=context_text
            ))
        
        if "coherence" in dimensions:
            scores.append(self.evaluate_dimension(
                "coherence",
                COHERENCE_JUDGE_PROMPT,
                response=response
            ))
        
        if "completeness" in dimensions:
            scores.append(self.evaluate_dimension(
                "completeness",
                COMPLETENESS_JUDGE_PROMPT,
                query=query,
                response=response
            ))
        
        # Calculate overall score (weighted average)
        weights = {
            "relevance": 0.3,
            "faithfulness": 0.3,
            "coherence": 0.2,
            "completeness": 0.2
        }
        
        overall_score = sum(
            score.score * weights.get(score.dimension, 0.25)
            for score in scores
        )
        
        # Determine if passed (threshold: 0.7)
        passed = overall_score >= 0.7
        
        # Generate feedback
        feedback = self._generate_feedback(scores, overall_score, passed)
        
        return EvaluationResult(
            query=query,
            response=response,
            context=context,
            scores=scores,
            overall_score=overall_score,
            passed=passed,
            feedback=feedback
        )
    
    def _generate_feedback(
        self,
        scores: List[EvaluationScore],
        overall_score: float,
        passed: bool
    ) -> str:
        """Generate human-readable feedback"""
        feedback_parts = []
        
        if passed:
            feedback_parts.append(f"✓ Response passed evaluation (score: {overall_score:.2f})")
        else:
            feedback_parts.append(f"✗ Response failed evaluation (score: {overall_score:.2f})")
        
        # Add dimension-specific feedback
        for score in scores:
            status = "✓" if score.score >= 0.7 else "✗"
            feedback_parts.append(
                f"{status} {score.dimension.capitalize()}: {score.score:.2f} - {score.reasoning}"
            )
        
        return "\n".join(feedback_parts)


# ============================================================================
# BATCH EVALUATION
# ============================================================================

class BatchEvaluator:
    """Batch evaluation for multiple query-response pairs"""
    
    def __init__(self):
        """Initialize batch evaluator"""
        self.judge = LLMJudge()
    
    @trace_function(name="batch_evaluation")
    def evaluate_batch(
        self,
        test_cases: List[Dict[str, Any]],
        show_progress: bool = True
    ) -> Dict[str, Any]:
        """
        Evaluate multiple test cases
        
        Args:
            test_cases: List of dicts with 'query', 'response', 'context'
            show_progress: Whether to show progress
        
        Returns:
            Dict with aggregated results and statistics
        """
        results = []
        
        for i, case in enumerate(test_cases):
            if show_progress:
                print(f"Evaluating case {i+1}/{len(test_cases)}...")
            
            result = self.judge.evaluate_response(
                query=case["query"],
                response=case["response"],
                context=case.get("context", [])
            )
            results.append(result)
        
        # Calculate statistics
        stats = self._calculate_statistics(results)
        
        return {
            "results": results,
            "statistics": stats,
            "total_cases": len(test_cases),
            "passed_cases": sum(1 for r in results if r.passed),
            "failed_cases": sum(1 for r in results if not r.passed)
        }
    
    def _calculate_statistics(
        self,
        results: List[EvaluationResult]
    ) -> Dict[str, Any]:
        """Calculate aggregate statistics"""
        if not results:
            return {}
        
        # Overall scores
        overall_scores = [r.overall_score for r in results]
        
        # Dimension scores
        dimension_scores = {}
        for result in results:
            for score in result.scores:
                if score.dimension not in dimension_scores:
                    dimension_scores[score.dimension] = []
                dimension_scores[score.dimension].append(score.score)
        
        return {
            "overall": {
                "mean": sum(overall_scores) / len(overall_scores),
                "min": min(overall_scores),
                "max": max(overall_scores),
                "pass_rate": sum(1 for r in results if r.passed) / len(results)
            },
            "dimensions": {
                dim: {
                    "mean": sum(scores) / len(scores),
                    "min": min(scores),
                    "max": max(scores)
                }
                for dim, scores in dimension_scores.items()
            }
        }


# ============================================================================
# CONVENIENCE FUNCTIONS
# ============================================================================

def evaluate_response(
    query: str,
    response: str,
    context: List[str]
) -> EvaluationResult:
    """
    Convenience function to evaluate a single response
    
    Args:
        query: User query
        response: Generated response
        context: Retrieved context chunks
    
    Returns:
        EvaluationResult
    """
    judge = LLMJudge()
    return judge.evaluate_response(query, response, context)


def evaluate_batch(
    test_cases: List[Dict[str, Any]],
    show_progress: bool = True
) -> Dict[str, Any]:
    """
    Convenience function to evaluate multiple test cases
    
    Args:
        test_cases: List of test cases
        show_progress: Whether to show progress
    
    Returns:
        Dict with results and statistics
    """
    evaluator = BatchEvaluator()
    return evaluator.evaluate_batch(test_cases, show_progress)

# Made with Bob
