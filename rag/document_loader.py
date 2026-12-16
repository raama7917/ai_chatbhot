from pypdf import PdfReader
from pathlib import Path


def load_pdf(file_path):

    recorder = PdfReader(file_path)
    documents = []

    for page_number, page in enumerate(recorder.pages):
        text = page.extract_text() or ""
        if text.strip():
            documents.append({
                "page_number": page_number + 1,
                "text": text
            })

    if not documents:
        raise ValueError(f"No text found in the PDF file: {file_path}")

    return documents

def load_document(file_path):
    extension = Path(file_path).suffix.lower()

    if extension == ".pdf":
        return load_pdf(file_path)

    if extension == ".txt":
        text = Path(file_path).read_text(encoding="utf-8", errors="ignore")
    elif extension == ".docx":
        from docx import Document
        text = "\n".join(p.text for p in Document(str(file_path)).paragraphs)
    else:
        raise ValueError(f"Unsupported file type: {extension}")

    if not text.strip():
        raise ValueError("No text found in the file.")

    # Word and text files have no pages, so make pseudo-pages for the sources
    return [
        {"page_number": i // 3000 + 1, "text": text[i:i + 3000]}
        for i in range(0, len(text), 3000)
    ]