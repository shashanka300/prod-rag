"""
Step 1: Extract text from PDF using Docling
Saves extracted text to avoid loading Docling and embeddings together
"""

import sys
import json
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions

print("=" * 80)
print("📄 Step 1: Extract Text from PDF")
print("=" * 80)
print()

# Check for sample document
sample_pdf = Path("data/raw/Accelerating Scientific Research with Gemini- Case Studies and Common Techniques.pdf")

if not sample_pdf.exists():
    print(f"❌ Sample PDF not found at: {sample_pdf}")
    sys.exit(1)

print(f"✓ Found document: {sample_pdf.name}")
print(f"  Size: {sample_pdf.stat().st_size / 1024 / 1024:.2f} MB")
print()

# Initialize Docling
print("Initializing Docling...")
pipeline_options = PdfPipelineOptions()
pipeline_options.do_ocr = False
pipeline_options.do_table_structure = False

converter = DocumentConverter(
    allowed_formats=[InputFormat.PDF],
    format_options={
        InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
    }
)
print("✓ Docling initialized")
print()

# Convert document
print("Converting PDF to text (this may take a few minutes)...")
result = converter.convert(str(sample_pdf))
document = result.document

# Export to markdown
text_content = document.export_to_markdown()
print(f"✓ Extracted {len(text_content)} characters")
print()

# Save to file
output_file = Path("data/processed/extracted_text.json")
output_file.parent.mkdir(parents=True, exist_ok=True)

parsed_data = {
    'content': text_content,
    'text': text_content,
    'metadata': {
        'source_file': sample_pdf.name,
        'file_size_mb': sample_pdf.stat().st_size / 1024 / 1024,
        'char_count': len(text_content)
    },
    'structure': {},
    'tables': [],
    'images': [],
    'code_blocks': []
}

with open(output_file, 'w', encoding='utf-8') as f:
    json.dump(parsed_data, f, indent=2, ensure_ascii=False)

print(f"✓ Saved extracted text to: {output_file}")
print()
print("=" * 80)
print("✅ Text Extraction Complete!")
print("=" * 80)
print()
print("Next step: Run 'uv run python ingest_with_minilm.py'")
print()

# Made with Bob
