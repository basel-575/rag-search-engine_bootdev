import os
import numpy as np
from lib.search_utils import load_movies
class SemanticSearch:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.embeddings = None
        self.documents = None
        self.document_map = {}
        self.model = SentenceTransformer(model_name, device="cuda" if os.environ.get("USE_CUDA", "0") == "1" else "cpu",local_files_only=True)
    
    def generate_embedding(self, text) -> list[float]:
        if not text:
            raise ValueError("Input text cannot be empty.")
        return self.model.encode([text])[0]
    
    def build_embeddings(self, documents):
        if not documents:
            raise ValueError("Documents cannot be empty.")
        self.documents = documents
        movies = []
        for doc in documents:
            movies.append(f"{doc['title']}: {doc['description']}")
            self.document_map[doc['id']] = doc
        self.embeddings = self.model.encode(movies,show_progress_bar=True)
        np.save("cache/movie_embeddings.npy", self.embeddings)
        return self.embeddings

    def load_or_create_embeddings(self, documents: list[dict]) -> np.ndarray:
        if not documents:
            raise ValueError("Documents cannot be empty.")
        self.documents = documents
        self.document_map = {doc["id"]: doc for doc in documents}

        cache_path = "cache/movie_embeddings.npy"
        if os.path.exists(cache_path):
            self.embeddings = np.load(cache_path)
            if len(self.embeddings) == len(documents):
                return self.embeddings

        return self.build_embeddings(documents)

def verify_model (model_name:str = "all-MiniLM-L6-v2") -> bool:
    ss = SemanticSearch(model_name)
    print(f'Model loaded: {ss.model} \n Max sequence length: {ss.model.max_seq_length}')
    return True

def embed_text(text: str) -> list[float]:
    ss = SemanticSearch()
    embedding = ss.generate_embedding(text)
    print(f"Text: {text}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Dimensions: {embedding.shape[0]}")
    
def verify_embeddings():
    ss = SemanticSearch()
    documents = load_movies().get("movies", [])
    embeddings = ss.load_or_create_embeddings(documents)
    print(f"Number of docs:   {len(documents)}")
    print(
        f"Embeddings shape: {embeddings.shape[0]} vectors in {embeddings.shape[1]} dimensions"
    )
    
def embed_query_text(query):
    ss = SemanticSearch()
    embedding = ss.generate_embedding(query)
    print(f"Query: {query}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Shape: {embedding.shape}")