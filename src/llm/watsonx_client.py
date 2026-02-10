"""
Watson.ai LLM client for text generation.
Provides interface to IBM watsonx.ai foundation models.
"""

from typing import Optional, Dict, Any, List
from ibm_watsonx_ai import Credentials
from ibm_watsonx_ai.foundation_models import ModelInference
from ibm_watsonx_ai.metanames import GenTextParamsMetaNames as GenParams
from src.config.settings import settings
from src.monitoring.langfuse_client import trace_function
import time


class WatsonXClient:
    """Client for interacting with Watson.ai foundation models"""
    
    def __init__(self):
        """Initialize Watson.ai client"""
        self.credentials = Credentials(
            url=settings.watsonx.url,
            api_key=settings.watsonx.api_key
        )
        self.project_id = settings.watsonx.project_id
        
        # Initialize model instances
        self._generation_model = None
        self._summarization_model = None
        self._planning_model = None
        
        print("✓ WatsonX client initialized")
    
    def _get_model(
        self,
        model_id: str,
        params: Optional[Dict] = None
    ) -> ModelInference:
        """Get or create a model instance"""
        return ModelInference(
            model_id=model_id,
            credentials=self.credentials,
            project_id=self.project_id,
            params=params or {}
        )
    
    @property
    def generation_model(self) -> ModelInference:
        """Get generation model instance"""
        if self._generation_model is None:
            self._generation_model = self._get_model(
                model_id=settings.watsonx.generation_model,
                params=settings.watsonx.generation_params
            )
        return self._generation_model
    
    @property
    def summarization_model(self) -> ModelInference:
        """Get summarization model instance"""
        if self._summarization_model is None:
            self._summarization_model = self._get_model(
                model_id=settings.watsonx.summarization_model,
                params=settings.watsonx.summarization_params
            )
        return self._summarization_model
    
    @property
    def planning_model(self) -> ModelInference:
        """Get planning model instance"""
        if self._planning_model is None:
            self._planning_model = self._get_model(
                model_id=settings.watsonx.planning_model,
                params=settings.watsonx.planning_params
            )
        return self._planning_model
    
    @trace_function(name="watsonx_generate")
    def generate(
        self,
        prompt: str,
        model_type: str = "generation",
        params: Optional[Dict] = None,
        stream: bool = False
    ) -> str:
        """
        Generate text using Watson.ai model
        
        Args:
            prompt: Input prompt
            model_type: Type of model to use (generation/summarization/planning)
            params: Optional parameters to override defaults
            stream: Whether to stream the response
            
        Returns:
            Generated text
        """
        start_time = time.time()
        
        # Select model
        if model_type == "summarization":
            model = self.summarization_model
        elif model_type == "planning":
            model = self.planning_model
        else:
            model = self.generation_model
        
        try:
            # Override params if provided
            if params:
                model.params = params
            
            # Generate
            if stream:
                response = ""
                for chunk in model.generate_text_stream(prompt=prompt):
                    response += chunk
            else:
                response = model.generate_text(prompt=prompt)
            
            # Calculate metrics (for logging)
            latency_ms = (time.time() - start_time) * 1000
            
            # Note: Langfuse tracing is handled by @trace_function decorator
            # Metrics are automatically captured
            
            return response
            
        except Exception as e:
            print(f"⚠ Watson.ai generation error: {e}")
            raise
    
    @trace_function(name="watsonx_batch_generate")
    def batch_generate(
        self,
        prompts: List[str],
        model_type: str = "generation",
        params: Optional[Dict] = None
    ) -> List[str]:
        """
        Generate text for multiple prompts
        
        Args:
            prompts: List of input prompts
            model_type: Type of model to use
            params: Optional parameters
            
        Returns:
            List of generated texts
        """
        responses = []
        for prompt in prompts:
            response = self.generate(
                prompt=prompt,
                model_type=model_type,
                params=params
            )
            responses.append(response)
        
        return responses
    
    def generate_with_retry(
        self,
        prompt: str,
        model_type: str = "generation",
        max_retries: int = 3,
        params: Optional[Dict] = None
    ) -> str:
        """
        Generate with automatic retry on failure
        
        Args:
            prompt: Input prompt
            model_type: Type of model to use
            max_retries: Maximum number of retry attempts
            params: Optional parameters
            
        Returns:
            Generated text
        """
        last_error = None
        
        for attempt in range(max_retries):
            try:
                return self.generate(
                    prompt=prompt,
                    model_type=model_type,
                    params=params
                )
            except Exception as e:
                last_error = e
                print(f"⚠ Attempt {attempt + 1}/{max_retries} failed: {e}")
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)  # Exponential backoff
        
        raise Exception(f"Failed after {max_retries} attempts: {last_error}")
    
    def get_model_info(self, model_type: str = "generation") -> Dict[str, Any]:
        """Get information about a model"""
        if model_type == "summarization":
            model = self.summarization_model
        elif model_type == "planning":
            model = self.planning_model
        else:
            model = self.generation_model
        
        return {
            "model_id": model.model_id,
            "params": model.params,
            "project_id": self.project_id
        }


# Global client instance
_watsonx_client: Optional[WatsonXClient] = None


def get_watsonx_client() -> WatsonXClient:
    """Get or create global WatsonX client instance"""
    global _watsonx_client
    if _watsonx_client is None:
        _watsonx_client = WatsonXClient()
    return _watsonx_client


# Convenience functions
def generate_text(
    prompt: str,
    model_type: str = "generation",
    params: Optional[Dict] = None
) -> str:
    """Convenience function to generate text"""
    client = get_watsonx_client()
    return client.generate(prompt=prompt, model_type=model_type, params=params)


def generate_summary(text: str, max_tokens: int = 512) -> str:
    """Convenience function to generate summary"""
    from src.config.prompts import SUMMARY_GENERATION_PROMPT
    
    prompt = SUMMARY_GENERATION_PROMPT.format(text=text)
    params = {
        **settings.watsonx.summarization_params,
        "max_new_tokens": max_tokens
    }
    
    client = get_watsonx_client()
    return client.generate(prompt=prompt, model_type="summarization", params=params)


def extract_keywords(text: str) -> List[str]:
    """Convenience function to extract keywords"""
    from src.config.prompts import KEYWORD_EXTRACTION_PROMPT
    
    prompt = KEYWORD_EXTRACTION_PROMPT.format(text=text)
    client = get_watsonx_client()
    response = client.generate(prompt=prompt, model_type="generation")
    
    # Parse comma-separated keywords
    keywords = [k.strip() for k in response.split(',')]
    return keywords


def generate_hypothetical_questions(text: str) -> List[str]:
    """Convenience function to generate hypothetical questions"""
    from src.config.prompts import HYPOTHETICAL_QUESTIONS_PROMPT
    
    prompt = HYPOTHETICAL_QUESTIONS_PROMPT.format(text=text)
    client = get_watsonx_client()
    response = client.generate(prompt=prompt, model_type="generation")
    
    # Parse line-separated questions
    questions = [q.strip() for q in response.split('\n') if q.strip()]
    return questions


__all__ = [
    'WatsonXClient',
    'get_watsonx_client',
    'generate_text',
    'generate_summary',
    'extract_keywords',
    'generate_hypothetical_questions'
]

# Made with Bob
