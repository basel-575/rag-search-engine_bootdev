import argparse

from lib.hybrid_search import normalize_scores , weighted_search , rrf_search
from lib.llm import enhance_query

def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    normalize_parser = subparsers.add_parser("normalize", help="Normalize a list of scores")
    normalize_parser.add_argument("scores", type=float, nargs='*', help="List of scores to normalize")
    weighted_search_parser = subparsers.add_parser("weighted-search", help="Perform a weighted hybrid search")
    weighted_search_parser.add_argument("query", type=str, help="Search query")
    weighted_search_parser.add_argument("--alpha", type=float, default=0.5, help="Weight for BM25 score")
    weighted_search_parser.add_argument("--limit", type=int, default=5, help="Number of results to return")
    rrf_parser = subparsers.add_parser("rrf-search", help="Compute RRF score for a given rank")
    rrf_parser.add_argument("query", type=str, help="Search query")
    rrf_parser.add_argument("-k", type=int,nargs='?', default=60, help="RRF parameter k")
    rrf_parser.add_argument("--limit", type=int,nargs='?', default=5, help="Number of results to return")
    rrf_parser.add_argument("--enhance",type=str,nargs='?',const="spell",choices=["spell","rewrite","expand"],default=None,help="Query enhancement method")
    args = parser.parse_args()

    match args.command:
        case "normalize":
            normalized_scores = normalize_scores(args.scores)
        case "weighted-search":
            results = weighted_search(args.query, args.alpha, args.limit)
            for idx, result in enumerate(results):
                print(f"{idx + 1}. {result['title']}")
                print(f"   Hybrid Score: {result['hybrid_score']:.3f}")
                print(f"   BM25: {result['bm25_score']:.3f}, Semantic: {result['semantic_score']:.3f}")
                print(f"   {result['description'][:500]}\n")
        case "rrf-search":
            query = enhance_query(args.query, method=args.enhance) 
            results = rrf_search(query, args.k, args.limit)
            for idx, result in enumerate(results):
                print(f"{idx + 1}. {result['title']}")
                print(f"   RRF Score: {result['rrf_score']:.3f}")
                print(f"   BM25 Rank: {result['bm25_rank']}, Semantic Rank: {result['semantic_rank']}")
                print(f"   {result['description'][:500]}\n")
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()