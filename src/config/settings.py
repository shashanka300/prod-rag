"""
Configuration settings for the Production RAG system.
Loads environment variables and provides centralized configuration.
"""

import os
from typing import Optional
from pydantic import Field
from pydantic_settings import BaseSettings
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class WatsonXConfig(BaseSettings):
    """Watson.ai configuration"""
    api_key: str = Field(default_factory=lambda: os.getenv("WATSONX_API_KEY", ""))
    project_id: str = Field(default_factory=lambda: os.getenv("WATSONX_PROJECT_ID", ""))
    url: str = Field(default_factory=lambda: os.getenv("WATSONX_URL", "https://us-south.ml.cloud.ibm.com"))
    
    # Model configurations (Using Latest Models)
    generation_model: str = Field(
        default_factory=lambda: os.getenv("WATSONX_GENERATION_MODEL", "ibm/granite-3.1-8b-instruct")
    )
    summarization_model: str = Field(
        default_factory=lambda: os.getenv("WATSONX_SUMMARIZATION_MODEL", "meta-llama/llama-3.1-70b-instruct")
    )
    planning_model: str = Field(
        default_factory=lambda: os.getenv("WATSONX_PLANNING_MODEL", "mistralai/mixtral-8x7b-instruct-v01")
    )
    
    # Generation parameters
    generation_params: dict = {
        "decoding_method": "greedy",
        "max_new_tokens": 1024,
        "min_new_tokens": 1,
        "temperature": 0.7,
        "top_k": 50,
        "top_p": 0.95,
        "repetition_penalty": 1.1,
        "stop_sequences": ["</s>"]
    }
    
    summarization_params: dict = {
        "decoding_method": "greedy",
        "max_new_tokens": 512,
        "temperature": 0.5,
        "top_p": 0.9
    }
    
    planning_params: dict = {
        "decoding_method": "greedy",
        "max_new_tokens": 2048,
        "temperature": 0.3,
        "top_p": 0.85
    }


class LangfuseConfig(BaseSettings):
    """Langfuse observability configuration"""
    secret_key: str = Field(default_factory=lambda: os.getenv("LANGFUSE_SECRET_KEY", ""))
    public_key: str = Field(default_factory=lambda: os.getenv("LANGFUSE_PUBLIC_KEY", ""))
    base_url: str = Field(default_factory=lambda: os.getenv("LANGFUSE_BASE_URL", "https://cloud.langfuse.com"))
    host: str = Field(default_factory=lambda: os.getenv("LANGFUSE_BASE_URL", "https://cloud.langfuse.com"))  # Alias for base_url
    enabled: bool = True


class PostgresConfig(BaseSettings):
    """PostgreSQL database configuration"""
    host: str = Field(default_factory=lambda: os.getenv("POSTGRES_HOST", "localhost"))
    port: int = Field(default_factory=lambda: int(os.getenv("POSTGRES_PORT", "5432")))
    database: str = Field(default_factory=lambda: os.getenv("POSTGRES_DB", "production_rag"))
    user: str = Field(default_factory=lambda: os.getenv("POSTGRES_USER", "postgres"))
    password: str = Field(default_factory=lambda: os.getenv("POSTGRES_PASSWORD", ""))
    
    @property
    def connection_string(self) -> str:
        """Get PostgreSQL connection string"""
        return f"postgresql://{self.user}:{self.password}@{self.host}:{self.port}/{self.database}"


class RedisConfig(BaseSettings):
    """Redis cache configuration"""
    host: str = Field(default_factory=lambda: os.getenv("REDIS_HOST", "localhost"))
    port: int = Field(default_factory=lambda: int(os.getenv("REDIS_PORT", "6379")))
    password: Optional[str] = Field(default_factory=lambda: os.getenv("REDIS_PASSWORD"))
    db: int = 0


class EmbeddingConfig(BaseSettings):
    """Embedding model configuration"""
    model_name: str = Field(default_factory=lambda: os.getenv("EMBEDDING_MODEL", "google/embeddinggemma-300m"))
    dimension: int = Field(default_factory=lambda: int(os.getenv("EMBEDDING_DIMENSION", "768")))
    batch_size: int = 32
    max_seq_length: int = 8192


class ChunkingConfig(BaseSettings):
    """Document chunking configuration"""
    chunk_size: int = Field(default_factory=lambda: int(os.getenv("CHUNK_SIZE", "512")))
    chunk_overlap: int = Field(default_factory=lambda: int(os.getenv("CHUNK_OVERLAP", "100")))
    min_chunk_size: int = 50
    max_chunk_size: int = 1024


class APIConfig(BaseSettings):
    """API server configuration"""
    host: str = Field(default_factory=lambda: os.getenv("API_HOST", "0.0.0.0"))
    port: int = Field(default_factory=lambda: int(os.getenv("API_PORT", "8000")))
    workers: int = Field(default_factory=lambda: int(os.getenv("API_WORKERS", "4")))
    reload: bool = False
    log_level: str = Field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))


class FeatureFlags(BaseSettings):
    """Feature flags for enabling/disabling features"""
    enable_caching: bool = Field(
        default_factory=lambda: os.getenv("ENABLE_CACHING", "true").lower() == "true"
    )
    enable_reranking: bool = Field(
        default_factory=lambda: os.getenv("ENABLE_RERANKING", "true").lower() == "true"
    )
    enable_validation: bool = Field(
        default_factory=lambda: os.getenv("ENABLE_VALIDATION", "true").lower() == "true"
    )
    enable_red_teaming: bool = Field(
        default_factory=lambda: os.getenv("ENABLE_RED_TEAMING", "false").lower() == "true"
    )


class Settings(BaseSettings):
    """Main settings class combining all configurations"""
    watsonx: WatsonXConfig = Field(default_factory=WatsonXConfig)
    langfuse: LangfuseConfig = Field(default_factory=LangfuseConfig)
    postgres: PostgresConfig = Field(default_factory=PostgresConfig)
    redis: RedisConfig = Field(default_factory=RedisConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    api: APIConfig = Field(default_factory=APIConfig)
    features: FeatureFlags = Field(default_factory=FeatureFlags)
    
    # Retrieval settings
    retrieval_top_k: int = 10
    rerank_top_k: int = 5
    
    # Validation thresholds
    min_confidence_score: float = 0.7
    min_faithfulness_score: float = 0.75
    
    class Config:
        env_file = ".env"
        case_sensitive = False
        extra = "allow"  # Allow extra fields from .env


# Global settings instance
settings = Settings()


def get_settings() -> Settings:
    """Get global settings instance"""
    return settings


# Validate critical settings on import
def validate_settings():
    """Validate that critical settings are configured"""
    errors = []
    
    if not settings.watsonx.api_key:
        errors.append("WATSONX_API_KEY is not set")
    if not settings.watsonx.project_id:
        errors.append("WATSONX_PROJECT_ID is not set")
    if not settings.langfuse.secret_key:
        errors.append("LANGFUSE_SECRET_KEY is not set")
    if not settings.langfuse.public_key:
        errors.append("LANGFUSE_PUBLIC_KEY is not set")
    
    if errors:
        raise ValueError(f"Configuration errors: {', '.join(errors)}")


# Validate on import
try:
    validate_settings()
    print("✓ Configuration validated successfully")
except ValueError as e:
    print(f"⚠ Configuration warning: {e}")

# Made with Bob
