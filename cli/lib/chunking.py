import re
from lib.semantic_search import SemanticSearch
from lib.search_utils import load_movies
import json
import numpy as np
import os


def chunk_text(text: str, chunk_size: int = 200 , overlap: int = 0) -> list[str]:
    x = text.split()
    chunks = []
    
    for i in range(0, len(x), chunk_size - overlap):
        if i>0 and i + overlap >= len(x):
            break
        chunk = x[i:i + chunk_size]
        chunks.append(" ".join(chunk))
    return chunks

def semantic_chunk_text(text: str, max_chunk_size: int = 4, overlap: int = 0) -> list[str]:
    x = re.split(r"(?<=[.!?])\s+",text)
    chunks = []
    
    for i in range(0, len(x), max_chunk_size - overlap):
        if i>0 and i + overlap >= len(x):
            break
        chunk = x[i:i + max_chunk_size]
        chunks.append(" ".join(chunk))
    return chunks


class ChunkedSemanticSearch(SemanticSearch):
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        super().__init__(model_name)
        self.chunk_embeddings = None
        self.chunk_metadata = None
        
    def build_chunk_embeddings(self, documents: list[dict]) -> np.ndarray:
        if not documents:
            raise ValueError("Documents cannot be empty.")
        self.documents = documents
        self.document_map = {doc["id"]: doc for doc in documents}
        self.chunk_metadata = []
        chunks = []
        for movie_idx, doc in enumerate(documents):
            if doc['description'] is None:
                continue
            doc_chunks = semantic_chunk_text(doc['description'], max_chunk_size=4, overlap=1)
            chunks.extend(doc_chunks)
            for chunk_idx, _ in enumerate(doc_chunks):
                self.chunk_metadata.append({
                    "movie_idx": movie_idx,
                    "chunk_idx": chunk_idx,
                    "total_chunks": len(doc_chunks)
                })
        self.chunk_embeddings = self.model.encode(chunks, show_progress_bar=True)
        np.save("cache/chunk_embeddings.npy", self.chunk_embeddings)
        with open("cache/chunk_metadata.json", "w") as f:
            json.dump({"chunks": self.chunk_metadata, "total_chunks": len(chunks)}, f, indent=2)
        return self.chunk_embeddings
    
    
    def load_or_create_chunk_embeddings(self, documents: list[dict]) -> np.ndarray:
        if not documents:
            raise ValueError("Documents cannot be empty.")
        self.documents = documents
        self.document_map = {doc["id"]: doc for doc in documents}

        cache_path = "cache/chunk_embeddings.npy"
        cache_metadata_path = "cache/chunk_metadata.json"
        if os.path.exists(cache_path) and os.path.exists(cache_metadata_path):
            self.chunk_embeddings = np.load(cache_path)
            with open(cache_metadata_path, "r") as f:
                self.chunk_metadata = json.load(f)["chunks"]
            return self.chunk_embeddings

        return self.build_chunk_embeddings(documents)
    
def embed_chunks():
    css = ChunkedSemanticSearch()
    documents = load_movies().get("movies", [])
    embeddings = css.load_or_create_chunk_embeddings(documents)
    print(f"Generated {len(embeddings)} chunked embeddings")