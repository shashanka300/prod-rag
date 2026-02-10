"""
Metadata generator using Watson.ai for creating rich chunk metadata.
Generates summaries, keywords, and hypothetical questions.
"""

from typing import List, Dict, Any
from src.llm.watsonx_client import get_watsonx_client, generate_summary, extract_keywords, generate_hypothetical_questions
from src.ingestion.chunker import Chunk
from src.monitoring.langfuse_client import trace_function, LangfuseSpan
from src.config.prompts import (
    SUMMARY_GENERATION_PROMPT,
    KEYWORD_EXTRACTION_PROMPT,
    HYPOTHETICAL_QUESTIONS_PROMPT
)
import time


class MetadataGenerator:
    """Generate metadata for document chunks using Watson.ai"""
    
    def __init__(self):
        """Initialize metadata generator"""
        self.client = get_watsonx_client()
        print("✓ Metadata generator initialized")
    
    @trace_function(name="generate_chunk_metadata")
    def generate_metadata(self, chunk: Chunk) -> Dict[str, Any]:
        """
        Generate complete metadata for a chunk
        
        Args:
            chunk: Chunk object
            
        Returns:
            Dictionary with summary, keywords, and hypothetical questions
        """
        metadata = {
            'summary': '',
            'keywords': [],
            'hypothetical_questions': [],
            'generation_time_ms': 0
        }
        
        start_time = time.time()
        
        try:
            # Generate summary
            metadata['summary'] = self._generate_summary(chunk.content)
            
            # Extract keywords
            metadata['keywords'] = self._extract_keywords(chunk.content)
            
            # Generate hypothetical questions
            metadata['hypothetical_questions'] = self._generate_questions(chunk.content)
            
            metadata['generation_time_ms'] = (time.time() - start_time) * 1000
            
        except Exception as e:
            print(f"⚠ Error generating metadata: {e}")
            metadata['error'] = str(e)
        
        return metadata
    
    def _generate_summary(self, text: str, max_tokens: int = 150) -> str:
        """Generate summary for text"""
        try:
            prompt = SUMMARY_GENERATION_PROMPT.format(text=text[:2000])  # Limit input
            summary = self.client.generate(
                prompt=prompt,
                model_type="summarization",
                params={"max_new_tokens": max_tokens}
            )
            return summary.strip()
        except Exception as e:
            print(f"⚠ Summary generation error: {e}")
            return ""
    
    def _extract_keywords(self, text: str) -> List[str]:
        """Extract keywords from text"""
        try:
            prompt = KEYWORD_EXTRACTION_PROMPT.format(text=text[:2000])
            response = self.client.generate(
                prompt=prompt,
                model_type="generation"
            )
            # Parse comma-separated keywords
            keywords = [k.strip() for k in response.split(',') if k.strip()]
            return keywords[:10]  # Limit to 10 keywords
        except Exception as e:
            print(f"⚠ Keyword extraction error: {e}")
            return []
    
    def _generate_questions(self, text: str) -> List[str]:
        """Generate hypothetical questions"""
        try:
            prompt = HYPOTHETICAL_QUESTIONS_PROMPT.format(text=text[:2000])
            response = self.client.generate(
                prompt=prompt,
                model_type="generation"
            )
            # Parse line-separated questions
            questions = [q.strip() for q in response.split('\n') if q.strip() and '?' in q]
            return questions[:5]  # Limit to 5 questions
        except Exception as e:
            print(f"⚠ Question generation error: {e}")
            return []
    
    @trace_function(name="generate_batch_metadata")
    def generate_batch_metadata(
        self,
        chunks: List[Chunk],
        show_progress: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Generate metadata for multiple chunks
        
        Args:
            chunks: List of Chunk objects
            show_progress: Whether to show progress
            
        Returns:
            List of metadata dictionaries
        """
        metadata_list = []
        total = len(chunks)
        
        for i, chunk in enumerate(chunks, 1):
            if show_progress and i % 10 == 0:
                print(f"Generating metadata: {i}/{total}")
            
            metadata = self.generate_metadata(chunk)
            metadata_list.append(metadata)
        
        if show_progress:
            print(f"✓ Generated metadata for {total} chunks")
        
        return metadata_list
    
    def enrich_chunk(self, chunk: Chunk) -> Chunk:
        """
        Enrich a chunk with generated metadata
        
        Args:
            chunk: Chunk object
            
        Returns:
            Enriched chunk with metadata
        """
        metadata = self.generate_metadata(chunk)
        
        # Update chunk metadata
        chunk.metadata.update({
            'summary': metadata['summary'],
            'keywords': metadata['keywords'],
            'hypothetical_questions': metadata['hypothetical_questions']
        })
        
        return chunk
    
    def enrich_chunks(
        self,
        chunks: List[Chunk],
        show_progress: bool = True
    ) -> List[Chunk]:
        """
        Enrich multiple chunks with metadata
        
        Args:
            chunks: List of Chunk objects
            show_progress: Whether to show progress
            
        Returns:
            List of enriched chunks
        """
        enriched_chunks = []
        total = len(chunks)
        
        for i, chunk in enumerate(chunks, 1):
            if show_progress and i % 10 == 0:
                print(f"Enriching chunks: {i}/{total}")
            
            enriched_chunk = self.enrich_chunk(chunk)
            enriched_chunks.append(enriched_chunk)
        
        if show_progress:
            print(f"✓ Enriched {total} chunks with metadata")
        
        return enriched_chunks


# Global generator instance
_generator: MetadataGenerator = None


def get_metadata_generator() -> MetadataGenerator:
    """Get or create global metadata generator instance"""
    global _generator
    if _generator is None:
        _generator = MetadataGenerator()
    return _generator


# Convenience functions
def generate_metadata(chunk: Chunk) -> Dict[str, Any]:
    """Convenience function to generate metadata for a chunk"""
    generator = get_metadata_generator()
    return generator.generate_metadata(chunk)


def enrich_chunk(chunk: Chunk) -> Chunk:
    """Convenience function to enrich a chunk with metadata"""
    generator = get_metadata_generator()
    return generator.enrich_chunk(chunk)


def enrich_chunks(chunks: List[Chunk], show_progress: bool = True) -> List[Chunk]:
    """Convenience function to enrich multiple chunks"""
    generator = get_metadata_generator()
    return generator.enrich_chunks(chunks, show_progress=show_progress)


__all__ = [
    'MetadataGenerator',
    'get_metadata_generator',
    'generate_metadata',
    'enrich_chunk',
    'enrich_chunks'
]

# Made with Bob
