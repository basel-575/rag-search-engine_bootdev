from PIL import Image
from sentence_transformers import SentenceTransformer
import numpy as np
from lib.search_utils import load_movies


class MultimodalSearch:
    def __init__(self, model_name: str = "clip-ViT-B-32",documents: list[dict] = None) -> None:
        self.documents = documents
        self.model = SentenceTransformer(model_name)
        self.texts = [f"{doc['title']}: {doc['description']}" for doc in documents] if documents else []
        self.text_embeddings = self.model.encode(self.texts, show_progress_bar=True) 
        
    def encode_text(self, text: str):
        return self.model.encode(text, show_progress_bar=True) if text else np.array([])

    def embed_image(self, image_path: str):
        image = Image.open(image_path)
        return self.model.encode(image, show_progress_bar=True)

    def cosine_similarity(self, vec1: np.ndarray, vec2: list[np.ndarray]) -> list[float]:
        vec1_norm = np.linalg.norm(vec1)
        vec2_norms = np.linalg.norm(vec2, axis=1)
        dot_products = vec2 @ vec1

        return np.divide(
            dot_products,
            vec2_norms * vec1_norm,
            out=np.zeros_like(dot_products, dtype=float),
            where=(vec2_norms * vec1_norm) != 0,
        )

    
    def search_with_image(self, image_path: str, top_k: int = 5):
        image_embedding = self.embed_image(image_path)
        similarities = self.cosine_similarity(image_embedding, self.text_embeddings)
        sorted_indices = similarities.argsort()[::-1][:top_k]
        return [{
            "id": self.documents[i]["id"],
            "title": self.documents[i]["title"],
            "description": self.documents[i]["description"],
            "similarity_score": similarities[i]
        } for i in sorted_indices]
    
def verify_image_embedding(image_path: str):
    search = MultimodalSearch()
    embedding = search.embed_image(image_path)
    print(f"Embedding shape: {embedding.shape[0]} dimensions")
    
def image_search_command(image_path: str, top_k: int = 5):
    movies = load_movies().get("movies", [])
    search = MultimodalSearch(documents=movies)
    return search.search_with_image(image_path, top_k)
