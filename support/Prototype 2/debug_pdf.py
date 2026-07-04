"""Debug script with fallback extraction."""
import sys
sys.path.insert(0, '.')

import fitz  # PyMuPDF

pdf_path = 'Attention.pdf'
doc = fitz.open(pdf_path)

print(f'PDF: {pdf_path}')
print(f'Pages: {doc.page_count}')
print()

# Try direct text extraction
page = doc[0]
text = page.get_text()
print(f'First page text (first 500 chars):')
print(text[:500])
print('...')
print()

# Check if PDF has native text (not scanned)
has_text = bool(text.strip())
print(f'Has native text: {has_text}')

if has_text:
    print('\nPDF has native text - OCR may not be needed!')
    print('Consider using PyMuPDF text extraction directly.')
else:
    print('\nPDF appears to be scanned - OCR is required.')
    print('Check that PaddleOCR is installed correctly:')
    print('  pip install paddlepaddle paddleocr')

doc.close()
