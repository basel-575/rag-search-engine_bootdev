from lib.search_utils import load_golden_dataset
from lib.hybrid_search import HybridSearch
from lib.search_utils import load_movies


def _calculate_precision_at_k(retrieved_titles: list[str], expected_titles: list[str],k: int) -> float:
    if not expected_titles:
        return 0.0
    retrieved_set = set(retrieved_titles[:k])
    expected_set = set(expected_titles)
    true_positives = len(retrieved_set.intersection(expected_set))
    precision = true_positives / k if k > 0 else 0.0
    return precision

def _calculate_recall_at_k(retrieved_titles: list[str], expected_titles: list[str],k: int) -> float:
    if not expected_titles:
        return 0.0
    retrieved_set = set(retrieved_titles[:k])
    expected_set = set(expected_titles)
    true_positives = len(retrieved_set.intersection(expected_set))
    recall = true_positives / len(expected_set) if len(expected_set) > 0 else 0.0
    return recall

def evaluate_search_rrf(limit: int = 5):
    data = load_golden_dataset()
    documents = load_movies().get("movies", [])
    hf = HybridSearch(documents)
    print(f"k={limit} \n")
    for case  in data['test_cases']:
        query, relevant_docs = case['query'], case['relevant_docs']
        rrf_results = hf.rrf_search(query, k=60, limit=limit)
        titles = [result['title'] for result in rrf_results]
        precision = _calculate_precision_at_k(titles, relevant_docs, limit)
        recall = _calculate_recall_at_k(titles, relevant_docs, limit)
        f1_score = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        print(f"Query: {query}")
        print(f"Precision@{limit}: {precision:.4f}")
        print(f"Recall@{limit}: {recall:.4f}")
        print(f"F1 Score: {f1_score:.4f}")
        print(f"Retrieved: {', '.join(titles)}")
        print(f"Relevant: {', '.join(relevant_docs)}")
        print()