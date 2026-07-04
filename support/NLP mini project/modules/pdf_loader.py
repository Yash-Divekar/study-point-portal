import fitz  # PyMuPDF

def extract_text_from_pdf(path: str) -> str:
    text = ""
    with fitz.open(path) as pdf:
        for page in pdf:
            text += page.get_text("text") + "\n"
    return text
