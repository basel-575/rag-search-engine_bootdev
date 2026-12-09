import os

from lib.keyword_search import InvertedIndex
from lib.chunking import ChunkedSemanticSearch
from lib.search_utils import load_movies
import lib.constants as CONST

def normalize_scores(scores: list[float]) -> list[float]:
    if not scores:
        return []
    min_score = min(scores)
    max_score = max(scores)
    new_scores = []
    if max_score - min_score == 0:
        new_scores = [1.0] * len(scores)
    else:
        new_scores = [(score - min_score) / (max_score - min_score) for score in scores]
    # for i, score in enumerate(new_scores):
    #     print(f"Score {i}: {score:.4f}")
    return new_scores

def rrf_score(rank: int, k: int = 60) -> float:
    return 1 / (k + rank)


def hybrid_score(bm25_score: float, semantic_score: float, alpha: float = 0.5) -> float:
    return alpha * bm25_score + (1 - alpha) * semantic_score

class HybridSearch:
    def __init__(self, documents: list[dict]) -> None:
        self.documents = documents
        self.semantic_search = ChunkedSemanticSearch()
        self.semantic_search.load_or_create_chunk_embeddings(documents)

        self.idx = InvertedIndex()
        if not os.path.exists(self.idx.index_path):
            self.idx.build()
            self.idx.save()
        self.idx.load()


    def _bm25_search(self, query: str, limit: int) -> list[dict]:
        return self.idx.bm25_search(query, limit)

    def weighted_search(self, query: str, alpha: float, limit: int = 5) -> list[dict]:
        bm25_results = self._bm25_search(query, limit * 500)
        semantic_results = self.semantic_search.search_chunks(query, limit * 500)

        norm_bm25_scores = normalize_scores([score for _, score in bm25_results])
        norm_semantic_scores = normalize_scores([doc["score"] for doc in semantic_results])

        hybrid_results = {}

        for i, (doc, _) in enumerate(bm25_results):
            doc_id = doc["id"]
            norm_score = norm_bm25_scores[i]
            hybrid_results[doc_id] = {
                "doc": doc,
                "keyword_score": norm_score,
                "semantic_score": 0.0,
                "hybrid_score": hybrid_score(norm_score, 0.0, alpha),
            }

        for i, doc in enumerate(semantic_results):
            doc_id = doc["id"]
            norm_score = norm_semantic_scores[i]
            if doc_id not in hybrid_results:
                hybrid_results[doc_id] = {
                    "doc": doc,
                    "keyword_score": 0.0,
                    "semantic_score": norm_score,
                    "hybrid_score": hybrid_score(0.0, norm_score, alpha),
                }
            else:
                kw_score = hybrid_results[doc_id]["keyword_score"]
                hybrid_results[doc_id]["semantic_score"] = norm_score
                hybrid_results[doc_id]["hybrid_score"] = hybrid_score(kw_score, norm_score, alpha)

        sorted_results = sorted(
            hybrid_results.items(),
            key=lambda item: item[1]["hybrid_score"],
            reverse=True,
        )

        return_res = []
        for doc_id, data in sorted_results[:limit]:
            doc_obj = data["doc"]
            return_res.append({
                "id": doc_id,
                "title": doc_obj["title"],
                "hybrid_score": round(float(data["hybrid_score"]), 3),
                "bm25_score": round(float(data["keyword_score"]), 3),
                "semantic_score": round(float(data["semantic_score"]), 3),
                "description": doc_obj.get("description", "")[:100],
            })

        return return_res

    def rrf_search(self, query: str, k: int = 60, limit: int = 10) -> list[dict]:
        bm25_results = self._bm25_search(query, limit * 500)
        semantic_results = self.semantic_search.search_chunks(query, limit * 500)

        rrf_results = {}

        for rank, (doc, _) in enumerate(bm25_results, start=1):
            doc_id = doc["id"]
            rrf_results[doc_id] = {
                "doc": doc,
                "bm25_rank": rank,
                "semantic_rank": None,
                "rrf_score": rrf_score(rank, k),
            }

        for rank, doc in enumerate(semantic_results, start=1):
            doc_id = doc["id"]
            score = rrf_score(rank, k)
            if doc_id not in rrf_results:
                rrf_results[doc_id] = {
                    "doc": doc,
                    "bm25_rank": None,
                    "semantic_rank": rank,
                    "rrf_score": score,
                }
            else:
                rrf_results[doc_id]["semantic_rank"] = rank
                rrf_results[doc_id]["rrf_score"] += score

        sorted_results = sorted(
            rrf_results.items(),
            key=lambda item: item[1]["rrf_score"],
            reverse=True,
        )

        return_res = []
        for doc_id, data in sorted_results[:limit]:
            doc_obj = data["doc"]
            return_res.append({
                "id": doc_id,
                "title": doc_obj["title"],
                "rrf_score": data["rrf_score"],
                "bm25_rank": data["bm25_rank"],
                "semantic_rank": data["semantic_rank"],
                "description": doc_obj.get("description", "")[:100],
            })

        return return_res
    
def weighted_search( query: str, alpha: float, limit: int = 5) -> list[dict]:
    documents = load_movies().get("movies", [])
    hf = HybridSearch(documents)
    return hf.weighted_search(query, alpha, limit)

def rrf_search(query: str, k: int = 60, limit: int = 10) -> list[dict]:
    documents = load_movies().get("movies", [])
    hf = HybridSearch(documents)
    return hf.rrf_search(query, k, limit)
    
    