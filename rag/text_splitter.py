def split_text(text, chunk_size=1000, overlap=200):
  
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if overlap < 0:
        raise ValueError("overlap must be a non-negative integer.")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size.")
    
    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + chunk_size, text_length)
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end == text_length:
            break  # Exit if we've reached the end of the text

        start += chunk_size - overlap

    return chunks


def split_document(document):

    all_chunks = []
    for page in document:
        chunks = split_text(page["text"])

        for chunk in chunks:
            all_chunks.append({
                "page_number": page["page_number"],
                "text": chunk
            })
    return all_chunks