from pypdf import PdfReader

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