from lib.search_utils import load_movies
from lib.hybrid_search import HybridSearch
from lib.llm import rag_answer


def rag_stuff(query: str,method : str , limit =5) -> tuple[list[str], str]:
    movies = load_movies().get("movies", [])
    hs = HybridSearch(movies)
    results = hs.rrf_search(query, k=60, limit=limit)
    answer = rag_answer(query, results, method)
    titles = [result['title'] for result in results]
    return titles, answer


    