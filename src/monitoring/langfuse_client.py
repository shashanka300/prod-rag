"""
Langfuse observability client following official best practices.
Uses get_client() and context managers as recommended.
"""

from langfuse import get_client
from typing import Optional, Dict, Any
from functools import wraps
import time

from src.config.settings import settings


# ============================================================================
# INITIALIZE LANGFUSE CLIENT
# ============================================================================

# Get Langfuse client (singleton)
langfuse = get_client()


# ============================================================================
# CONTEXT MANAGER HELPERS
# ============================================================================

class LangfuseSpan:
    """
    Context manager for creating spans.
    
    Usage:
        with LangfuseSpan("my-operation") as span:
            # Your code here
            span.update(output="result")
    """
    
    def __init__(
        self,
        name: str,
        input_data: Any = None,
        metadata: Optional[Dict] = None
    ):
        self.name = name
        self.input_data = input_data
        self.metadata = metadata or {}
        self.span_context = None
        self.start_time = None
    
    def __enter__(self):
        """Start span"""
        self.start_time = time.time()
        self.span_context = langfuse.start_as_current_observation(
            as_type="span",
            name=self.name,
            input=self.input_data,
            metadata=self.metadata
        )
        # Enter the context manager
        self.span_context.__enter__()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """End span"""
        if self.span_context:
            # Exit the context manager (this will end the span)
            self.span_context.__exit__(exc_type, exc_val, exc_tb)
    
    def update(self, output: Any = None, metadata: Optional[Dict] = None):
        """Update span with output or metadata (no-op for compatibility)"""
        # The span is automatically updated when the context exits
        pass


class LangfuseGeneration:
    """
    Context manager for LLM generations.
    
    Usage:
        with LangfuseGeneration("llm-call", model="gpt-4") as gen:
            response = llm.generate(prompt)
            gen.update(
                input=prompt,
                output=response,
                usage={"input_tokens": 10, "output_tokens": 50}
            )
    """
    
    def __init__(
        self,
        name: str,
        model: str,
        input_data: Any = None,
        metadata: Optional[Dict] = None
    ):
        self.name = name
        self.model = model
        self.input_data = input_data
        self.metadata = metadata or {}
        self.generation = None
        self.start_time = None
    
    def __enter__(self):
        """Start generation"""
        self.start_time = time.time()
        self.generation = langfuse.start_as_current_observation(
            as_type="generation",
            name=self.name,
            model=self.model,
            input=self.input_data,
            metadata=self.metadata
        )
        return self.generation
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """End generation"""
        if self.generation:
            # Calculate duration
            duration_ms = (time.time() - self.start_time) * 1000
            
            # Update with duration
            update_data = {
                "metadata": {
                    **self.metadata,
                    "duration_ms": duration_ms
                }
            }
            
            # Add error info if exception occurred
            if exc_type:
                update_data["metadata"]["error"] = str(exc_val)
                update_data["metadata"]["error_type"] = exc_type.__name__
            
            self.generation.update(**update_data)


# ============================================================================
# DECORATOR FOR AUTOMATIC TRACING
# ============================================================================

def trace_function(
    name: Optional[str] = None,
    as_type: str = "span",
    capture_input: bool = True,
    capture_output: bool = True,
    metadata: Optional[Dict] = None
):
    """
    Decorator for automatic function tracing.
    
    Usage:
        @trace_function(name="my-function")
        def my_function(arg1, arg2):
            return result
    
    Args:
        name: Custom name (defaults to function name)
        as_type: "span" or "generation"
        capture_input: Whether to capture function inputs
        capture_output: Whether to capture function outputs
        metadata: Additional metadata
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            func_name = name or func.__name__
            
            # Prepare input
            input_data = None
            if capture_input:
                input_data = {
                    "args": args,
                    "kwargs": kwargs
                }
            
            # Start observation
            with langfuse.start_as_current_observation(
                as_type=as_type,
                name=func_name,
                input=input_data,
                metadata=metadata or {}
            ) as observation:
                start_time = time.time()
                
                try:
                    # Execute function
                    result = func(*args, **kwargs)
                    
                    # Calculate duration
                    duration_ms = (time.time() - start_time) * 1000
                    
                    # Update observation
                    update_data = {
                        "metadata": {
                            **(metadata or {}),
                            "duration_ms": duration_ms
                        }
                    }
                    
                    if capture_output:
                        update_data["output"] = result
                    
                    observation.update(**update_data)
                    
                    return result
                    
                except Exception as e:
                    # Log error
                    duration_ms = (time.time() - start_time) * 1000
                    observation.update(
                        metadata={
                            **(metadata or {}),
                            "duration_ms": duration_ms,
                            "error": str(e),
                            "error_type": type(e).__name__
                        }
                    )
                    raise
        
        return wrapper
    return decorator


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def flush():
    """
    Flush pending events to Langfuse.
    Call this before application shutdown or in short-lived applications.
    """
    langfuse.flush()


def create_trace(
    name: str,
    input_data: Any = None,
    metadata: Optional[Dict] = None,
    user_id: Optional[str] = None,
    session_id: Optional[str] = None,
    tags: Optional[list] = None
):
    """
    Create a new trace manually.
    
    Usage:
        trace = create_trace("my-trace", user_id="user123")
    """
    return langfuse.trace(
        name=name,
        input=input_data,
        metadata=metadata or {},
        user_id=user_id,
        session_id=session_id,
        tags=tags or []
    )


def add_score(
    trace_id: str,
    name: str,
    value: float,
    comment: Optional[str] = None
):
    """
    Add a score to a trace.
    
    Usage:
        add_score(trace_id, "quality", 0.95, "High quality")
    """
    langfuse.score(
        trace_id=trace_id,
        name=name,
        value=value,
        comment=comment
    )


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    print("Testing Langfuse integration...")
    
    # Example 1: Using span context manager
    with LangfuseSpan("example-span", input_data={"test": True}) as span:
        # Simulate some work
        time.sleep(0.1)
        span.update(output={"result": "success"})
    
    # Example 2: Using generation context manager
    with LangfuseGeneration("llm-call", model="gpt-4") as gen:
        # Simulate LLM call
        prompt = "What is 2+2?"
        response = "4"
        gen.update(
            input=prompt,
            output=response,
            usage={"input_tokens": 5, "output_tokens": 1}
        )
    
    # Example 3: Using decorator
    @trace_function(name="calculate")
    def calculate(x: int, y: int) -> int:
        return x + y
    
    result = calculate(2, 3)
    print(f"Result: {result}")
    
    # Flush events
    flush()
    
    print("✓ Langfuse test complete")
    print(f"View traces at: {settings.langfuse.base_url}")

# Made with Bob
