"""
Structure-aware chunking engine for intelligent document splitting.
Respects document boundaries and maintains context.
"""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from src.config.settings import settings
from src.monitoring.langfuse_client import trace_function
import re


@dataclass
class Chunk:
    """Represents a document chunk"""
    content: str
    chunk_index: int
    chunk_type: str  # paragraph, table, code, heading, etc.
    section_path: str  # e.g., "Introduction > Background"
    page: Optional[int] = None
    token_count: int = 0
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}
        if self.token_count == 0:
            self.token_count = self._estimate_tokens()
    
    def _estimate_tokens(self) -> int:
        """Rough token count estimation"""
        return len(self.content.split())


class StructureAwareChunker:
    """Intelligent chunking that respects document structure"""
    
    def __init__(
        self,
        chunk_size: int = None,
        chunk_overlap: int = None,
        min_chunk_size: int = None,
        max_chunk_size: int = None
    ):
        """
        Initialize chunker with configuration
        
        Args:
            chunk_size: Target chunk size in tokens
            chunk_overlap: Overlap between chunks in tokens
            min_chunk_size: Minimum chunk size
            max_chunk_size: Maximum chunk size
        """
        self.chunk_size = chunk_size or settings.chunking.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunking.chunk_overlap
        self.min_chunk_size = min_chunk_size or settings.chunking.min_chunk_size
        self.max_chunk_size = max_chunk_size or settings.chunking.max_chunk_size
        
        print(f"✓ Chunker initialized (size={self.chunk_size}, overlap={self.chunk_overlap})")
    
    @trace_function(name="chunk_document")
    def chunk_document(self, parsed_document: Dict[str, Any]) -> List[Chunk]:
        """
        Chunk a parsed document intelligently
        
        Args:
            parsed_document: Output from DoclingParser
            
        Returns:
            List of Chunk objects
        """
        chunks = []
        structure = parsed_document.get('structure', {})
        
        # Process sections (maintains heading-content relationship)
        sections = structure.get('sections', [])
        if sections:
            for section in sections:
                section_chunks = self._chunk_section(section)
                chunks.extend(section_chunks)
        else:
            # Fallback: chunk paragraphs
            paragraphs = structure.get('paragraphs', [])
            if paragraphs:
                for i, para in enumerate(paragraphs):
                    chunk = Chunk(
                        content=para.get('text', ''),
                        chunk_index=i,
                        chunk_type='paragraph',
                        section_path='',
                        page=para.get('page'),
                        metadata={'source': 'paragraph'}
                    )
                    if chunk.token_count >= self.min_chunk_size:
                        chunks.append(chunk)
            else:
                # Final fallback: chunk plain text
                text = parsed_document.get('content') or parsed_document.get('text', '')
                if text:
                    chunks = self._chunk_plain_text(text)
        
        # Process tables separately (keep intact)
        tables = parsed_document.get('tables', [])
        for i, table in enumerate(tables):
            table_chunk = self._chunk_table(table, len(chunks) + i)
            if table_chunk:
                chunks.append(table_chunk)
        
        # Process code blocks separately (keep intact)
        code_blocks = parsed_document.get('code_blocks', [])
        for i, code in enumerate(code_blocks):
            code_chunk = self._chunk_code(code, len(chunks) + i)
            if code_chunk:
                chunks.append(code_chunk)
        
        # Add overlap between chunks
        chunks = self._add_overlap(chunks)
        
        # Renumber chunks
        for i, chunk in enumerate(chunks):
            chunk.chunk_index = i
        
        return chunks
    
    def _chunk_section(self, section: Dict[str, Any]) -> List[Chunk]:
        """Chunk a document section while preserving structure"""
        chunks = []
        heading = section.get('heading', {})
        content = section.get('content', [])
        
        heading_text = heading.get('text', '')
        section_path = heading_text
        
        # Combine content items
        combined_text = []
        current_tokens = 0
        
        for item in content:
            item_text = item.get('text', '')
            item_tokens = len(item_text.split())
            
            # If adding this item exceeds chunk size, create a chunk
            if current_tokens + item_tokens > self.chunk_size and combined_text:
                chunk_content = '\n\n'.join(combined_text)
                chunk = Chunk(
                    content=chunk_content,
                    chunk_index=len(chunks),
                    chunk_type='section',
                    section_path=section_path,
                    page=item.get('page'),
                    metadata={
                        'heading': heading_text,
                        'heading_level': heading.get('level', 1)
                    }
                )
                chunks.append(chunk)
                
                # Start new chunk with overlap
                overlap_text = self._get_overlap_text(combined_text)
                combined_text = [overlap_text, item_text] if overlap_text else [item_text]
                current_tokens = len(' '.join(combined_text).split())
            else:
                combined_text.append(item_text)
                current_tokens += item_tokens
        
        # Add remaining content
        if combined_text:
            chunk_content = '\n\n'.join(combined_text)
            if len(chunk_content.split()) >= self.min_chunk_size:
                chunk = Chunk(
                    content=chunk_content,
                    chunk_index=len(chunks),
                    chunk_type='section',
                    section_path=section_path,
                    metadata={
                        'heading': heading_text,
                        'heading_level': heading.get('level', 1)
                    }
                )
                chunks.append(chunk)
        
        return chunks
    
    def _chunk_table(self, table: Dict[str, Any], index: int) -> Optional[Chunk]:
        """Create chunk for a table (keep intact)"""
        # Tables should not be split
        table_text = table.get('text', '')
        caption = table.get('caption', '')
        
        if not table_text:
            return None
        
        # Format table content
        content = f"Table: {caption}\n\n{table_text}" if caption else table_text
        
        return Chunk(
            content=content,
            chunk_index=index,
            chunk_type='table',
            section_path='',
            page=table.get('page'),
            metadata={
                'caption': caption,
                'rows': table.get('rows', 0),
                'columns': table.get('columns', [])
            }
        )
    
    def _chunk_code(self, code: Dict[str, Any], index: int) -> Optional[Chunk]:
        """Create chunk for code block (keep intact)"""
        code_text = code.get('code', '')
        language = code.get('language', 'unknown')
        
        if not code_text:
            return None
        
        # Format code content
        content = f"```{language}\n{code_text}\n```"
        
        return Chunk(
            content=content,
            chunk_index=index,
            chunk_type='code',
            section_path='',
            page=code.get('page'),
            metadata={'language': language}
        )
    def _chunk_plain_text(self, text: str) -> List[Chunk]:
        """
        Chunk plain text when structure is not available.
        Simple sliding window approach with overlap.
        """
        chunks = []
        words = text.split()
        
        if not words:
            return chunks
        
        current_pos = 0
        chunk_index = 0
        
        while current_pos < len(words):
            # Take chunk_size words
            chunk_words = words[current_pos:current_pos + self.chunk_size]
            chunk_text = ' '.join(chunk_words)
            
            # Only create chunk if it meets minimum size
            if len(chunk_words) >= self.min_chunk_size:
                chunk = Chunk(
                    content=chunk_text,
                    chunk_index=chunk_index,
                    chunk_type='text',
                    section_path='',
                    page=None,
                    metadata={'source': 'plain_text'}
                )
                chunks.append(chunk)
                chunk_index += 1
            
            # Move forward by (chunk_size - overlap)
            current_pos += max(1, self.chunk_size - self.chunk_overlap)
        
        return chunks
    
    
    def _get_overlap_text(self, text_list: List[str]) -> str:
        """Get overlap text from previous chunk"""
        if not text_list:
            return ''
        
        # Take last few sentences for overlap
        combined = ' '.join(text_list)
        sentences = re.split(r'[.!?]+', combined)
        
        # Calculate overlap tokens
        overlap_sentences = []
        overlap_tokens = 0
        
        for sentence in reversed(sentences):
            sentence_tokens = len(sentence.split())
            if overlap_tokens + sentence_tokens <= self.chunk_overlap:
                overlap_sentences.insert(0, sentence)
                overlap_tokens += sentence_tokens
            else:
                break
        
        return '. '.join(overlap_sentences).strip()
    
    def _add_overlap(self, chunks: List[Chunk]) -> List[Chunk]:
        """Add overlap between consecutive chunks"""
        if len(chunks) <= 1:
            return chunks
        
        overlapped_chunks = []
        
        for i, chunk in enumerate(chunks):
            if i == 0:
                overlapped_chunks.append(chunk)
                continue
            
            # Get overlap from previous chunk
            prev_chunk = chunks[i - 1]
            overlap = self._get_overlap_text([prev_chunk.content])
            
            if overlap:
                # Prepend overlap to current chunk
                chunk.content = f"{overlap}\n\n{chunk.content}"
                chunk.token_count = len(chunk.content.split())
                chunk.metadata['has_overlap'] = True
            
            overlapped_chunks.append(chunk)
        
        return overlapped_chunks
    
    @trace_function(name="chunk_text")
    def chunk_text(
        self,
        text: str,
        chunk_type: str = 'text',
        metadata: Optional[Dict] = None
    ) -> List[Chunk]:
        """
        Simple text chunking (fallback method)
        
        Args:
            text: Input text
            chunk_type: Type of chunk
            metadata: Optional metadata
            
        Returns:
            List of chunks
        """
        # Split into sentences
        sentences = re.split(r'[.!?]+', text)
        
        chunks = []
        current_chunk = []
        current_tokens = 0
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            
            sentence_tokens = len(sentence.split())
            
            if current_tokens + sentence_tokens > self.chunk_size and current_chunk:
                # Create chunk
                chunk_content = '. '.join(current_chunk) + '.'
                chunk = Chunk(
                    content=chunk_content,
                    chunk_index=len(chunks),
                    chunk_type=chunk_type,
                    section_path='',
                    metadata=metadata or {}
                )
                chunks.append(chunk)
                
                # Start new chunk with overlap
                overlap_sentences = current_chunk[-2:] if len(current_chunk) >= 2 else current_chunk
                current_chunk = overlap_sentences + [sentence]
                current_tokens = sum(len(s.split()) for s in current_chunk)
            else:
                current_chunk.append(sentence)
                current_tokens += sentence_tokens
        
        # Add remaining
        if current_chunk:
            chunk_content = '. '.join(current_chunk) + '.'
            if len(chunk_content.split()) >= self.min_chunk_size:
                chunk = Chunk(
                    content=chunk_content,
                    chunk_index=len(chunks),
                    chunk_type=chunk_type,
                    section_path='',
                    metadata=metadata or {}
                )
                chunks.append(chunk)
        
        return chunks


# Global chunker instance
_chunker: Optional[StructureAwareChunker] = None


def get_chunker() -> StructureAwareChunker:
    """Get or create global chunker instance"""
    global _chunker
    if _chunker is None:
        _chunker = StructureAwareChunker()
    return _chunker


# Convenience functions
def chunk_document(parsed_document: Dict[str, Any]) -> List[Chunk]:
    """Convenience function to chunk a document"""
    chunker = get_chunker()
    return chunker.chunk_document(parsed_document)


def chunk_text(text: str, chunk_type: str = 'text') -> List[Chunk]:
    """Convenience function to chunk plain text"""
    chunker = get_chunker()
    return chunker.chunk_text(text, chunk_type=chunk_type)


__all__ = [
    'Chunk',
    'StructureAwareChunker',
    'get_chunker',
    'chunk_document',
    'chunk_text'
]

# Made with Bob
