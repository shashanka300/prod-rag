"""
Docling-based document parser for structure-aware document processing.
Supports PDF, DOCX, HTML, and Markdown with OCR and table extraction.
"""

from typing import Dict, List, Optional, Any
from pathlib import Path
import json
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from src.monitoring.langfuse_client import trace_function, LangfuseSpan
import time


class DoclingParser:
    """Document parser using Docling for structure extraction"""
    
    def __init__(self):
        """Initialize Docling parser with format options"""
        # Configure PDF pipeline options
        pipeline_options = PdfPipelineOptions()
        pipeline_options.do_ocr = False  # Disable OCR to reduce memory usage
        pipeline_options.do_table_structure = False  # Disable table structure to reduce memory
        
        # Initialize document converter with format_options
        self.converter = DocumentConverter(
            allowed_formats=[
                InputFormat.PDF,
                InputFormat.DOCX,
                InputFormat.HTML,
                InputFormat.MD
            ],
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
            }
        )
        
        print("✓ Docling parser initialized")
    
    @trace_function(name="parse_document")
    def parse_document(self, file_path: str) -> Dict[str, Any]:
        """
        Parse document and extract structure
        
        Args:
            file_path: Path to document file
            
        Returns:
            Dictionary containing:
                - text: Full document text
                - structure: Hierarchical structure
                - metadata: Document metadata
                - tables: Extracted tables
                - images: Image metadata
        """
        start_time = time.time()
        
        try:
            # Convert document
            result = self.converter.convert(file_path)
            document = result.document
            
            # Extract text content
            text_content = self._extract_text(document)
            
            # Extract components
            parsed_data = {
                'content': text_content,  # Main content for chunking
                'text': text_content,  # Alias for compatibility
                'structure': self._extract_structure(document),
                'metadata': self._extract_metadata(document, file_path),
                'tables': self._extract_tables(document),
                'images': self._extract_images(document),
                'code_blocks': self._extract_code_blocks(document)
            }
            
            # Add processing metadata
            parsed_data['processing_time_ms'] = (time.time() - start_time) * 1000
            parsed_data['file_path'] = file_path
            
            return parsed_data
            
        except Exception as e:
            print(f"⚠ Error parsing document {file_path}: {e}")
            raise
    
    def _extract_text(self, document) -> str:
        """Extract full text from document"""
        try:
            # Use markdown export which works reliably
            return document.export_to_markdown()
        except Exception as e:
            print(f"⚠ Error extracting text: {e}")
            # Fallback to text export
            try:
                return document.export_to_text()
            except:
                return ""
    
    def _extract_structure(self, document) -> Dict[str, List[Dict]]:
        """
        Extract hierarchical document structure
        
        Returns structure with:
            - headings: List of headings with levels
            - paragraphs: List of paragraphs with context
            - lists: List items
            - sections: Document sections
        """
        structure = {
            'headings': [],
            'paragraphs': [],
            'lists': [],
            'sections': []
        }
        
        current_section = None
        section_content = []
        
        try:
            for element in document.iterate_items():
                element_data = {
                    'text': getattr(element, 'text', ''),
                    'page': getattr(element, 'page_no', None),
                    'bbox': getattr(element, 'bbox', None)
                }
                
                if element.label == 'heading':
                    # Save previous section
                    if current_section:
                        structure['sections'].append({
                            'heading': current_section,
                            'content': section_content
                        })
                    
                    # Start new section
                    heading_data = {
                        **element_data,
                        'level': getattr(element, 'level', 1)
                    }
                    structure['headings'].append(heading_data)
                    current_section = heading_data
                    section_content = []
                    
                elif element.label == 'paragraph':
                    para_data = element_data
                    structure['paragraphs'].append(para_data)
                    if current_section:
                        section_content.append(para_data)
                        
                elif element.label == 'list_item':
                    list_data = element_data
                    structure['lists'].append(list_data)
                    if current_section:
                        section_content.append(list_data)
            
            # Save last section
            if current_section:
                structure['sections'].append({
                    'heading': current_section,
                    'content': section_content
                })
                
        except Exception as e:
            print(f"⚠ Error extracting structure: {e}")
        
        return structure
    
    def _extract_tables(self, document) -> List[Dict]:
        """Extract tables with structure preserved"""
        tables = []
        
        try:
            for element in document.iterate_items():
                if element.label == 'table':
                    table_data = {
                        'caption': getattr(element, 'caption', ''),
                        'page': getattr(element, 'page_no', None),
                        'data': None,
                        'text': getattr(element, 'text', '')
                    }
                    
                    # Try to export as DataFrame
                    try:
                        df = element.export_to_dataframe()
                        table_data['data'] = df.to_dict('records')
                        table_data['columns'] = df.columns.tolist()
                        table_data['rows'] = len(df)
                    except:
                        pass
                    
                    tables.append(table_data)
                    
        except Exception as e:
            print(f"⚠ Error extracting tables: {e}")
        
        return tables
    
    def _extract_images(self, document) -> List[Dict]:
        """Extract image metadata"""
        images = []
        
        try:
            for element in document.iterate_items():
                if element.label == 'figure':
                    image_data = {
                        'caption': getattr(element, 'caption', ''),
                        'page': getattr(element, 'page_no', None),
                        'bbox': getattr(element, 'bbox', None)
                    }
                    images.append(image_data)
                    
        except Exception as e:
            print(f"⚠ Error extracting images: {e}")
        
        return images
    
    def _extract_code_blocks(self, document) -> List[Dict]:
        """Extract code blocks"""
        code_blocks = []
        
        try:
            for element in document.iterate_items():
                if element.label == 'code':
                    code_data = {
                        'code': getattr(element, 'text', ''),
                        'language': getattr(element, 'language', 'unknown'),
                        'page': getattr(element, 'page_no', None)
                    }
                    code_blocks.append(code_data)
                    
        except Exception as e:
            print(f"⚠ Error extracting code blocks: {e}")
        
        return code_blocks
    
    def _extract_metadata(self, document, file_path: str) -> Dict[str, Any]:
        """Extract document metadata"""
        metadata = {
            'filename': Path(file_path).name,
            'file_type': Path(file_path).suffix.lower(),
            'file_size': Path(file_path).stat().st_size if Path(file_path).exists() else 0
        }
        
        try:
            # Try to get document properties
            if hasattr(document, 'metadata'):
                doc_meta = document.metadata
                metadata.update({
                    'title': getattr(doc_meta, 'title', ''),
                    'author': getattr(doc_meta, 'author', ''),
                    'created_date': getattr(doc_meta, 'created_date', ''),
                    'modified_date': getattr(doc_meta, 'modified_date', ''),
                    'page_count': getattr(doc_meta, 'page_count', 0)
                })
            
            # Count elements
            if hasattr(document, 'iterate_items'):
                element_counts = {}
                for element in document.iterate_items():
                    label = element.label
                    element_counts[label] = element_counts.get(label, 0) + 1
                metadata['element_counts'] = element_counts
                
        except Exception as e:
            print(f"⚠ Error extracting metadata: {e}")
        
        return metadata
    
    @trace_function(name="parse_batch")
    def parse_batch(
        self,
        file_paths: List[str],
        show_progress: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Parse multiple documents
        
        Args:
            file_paths: List of file paths
            show_progress: Whether to show progress
            
        Returns:
            List of parsed document data
        """
        results = []
        total = len(file_paths)
        
        for i, file_path in enumerate(file_paths, 1):
            if show_progress:
                print(f"Parsing {i}/{total}: {Path(file_path).name}")
            
            try:
                result = self.parse_document(file_path)
                results.append(result)
            except Exception as e:
                print(f"⚠ Failed to parse {file_path}: {e}")
                results.append({
                    'error': str(e),
                    'file_path': file_path
                })
        
        return results
    
    def get_supported_formats(self) -> List[str]:
        """Get list of supported file formats"""
        return ['.pdf', '.docx', '.doc', '.html', '.htm', '.md', '.markdown']
    
    def is_supported(self, file_path: str) -> bool:
        """Check if file format is supported"""
        suffix = Path(file_path).suffix.lower()
        return suffix in self.get_supported_formats()


# Global parser instance
_parser: Optional[DoclingParser] = None


def get_parser() -> DoclingParser:
    """Get or create global parser instance"""
    global _parser
    if _parser is None:
        _parser = DoclingParser()
    return _parser


# Convenience functions
def parse_document(file_path: str) -> Dict[str, Any]:
    """Convenience function to parse a document"""
    parser = get_parser()
    return parser.parse_document(file_path)


def parse_documents(file_paths: List[str], show_progress: bool = True) -> List[Dict[str, Any]]:
    """Convenience function to parse multiple documents"""
    parser = get_parser()
    return parser.parse_batch(file_paths, show_progress=show_progress)


def save_parsed_document(parsed_data: Dict[str, Any], output_path: str):
    """Save parsed document data to JSON"""
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(parsed_data, f, indent=2, ensure_ascii=False)


def load_parsed_document(input_path: str) -> Dict[str, Any]:
    """Load parsed document data from JSON"""
    with open(input_path, 'r', encoding='utf-8') as f:
        return json.load(f)


__all__ = [
    'DoclingParser',
    'get_parser',
    'parse_document',
    'parse_documents',
    'save_parsed_document',
    'load_parsed_document'
]

# Made with Bob
