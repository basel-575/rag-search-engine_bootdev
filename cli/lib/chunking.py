def chunk_text(text: str, chunk_size: int = 200 , overlap: int = 0) -> list[str]:
    x = text.split()
    chunks = []
    
    for i in range(0, len(x), chunk_size - overlap):
        if i + overlap >= len(x):
            break
        chunk = x[i:i + chunk_size]
        chunks.append(" ".join(chunk))
    return chunks