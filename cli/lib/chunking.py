def chunk_text(text: str, chunk_size: int = 200) -> list[str]:
    x = text.split()
    chunks = []
    for i in range(0, len(x), chunk_size):
        chunk = " ".join(x[i:i + chunk_size])
        chunks.append(chunk)
    return chunks