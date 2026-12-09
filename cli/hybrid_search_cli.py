import argparse

from lib.hybrid_search import normalize_scores , weighted_search , rrf_search
from lib.llm import enhance_query,rerank_documents,evaluate_search
import lib.constants as CONST
import logging



logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[logging.FileHandler(CONST.LOG_FILE_hs)]
    )
logger = logging.getLogger(__name__)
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
    rrf_parser.add_argument("--rerank-method",type=str,nargs='?',const="individual",choices=["individual","batch","cross_encoder"],default=None,help="Document reranking method")
    rrf_parser.add_argument("--evaluate",action="store_true", help="Evaluate the search results using precision, recall, and F1 score")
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
            logger.debug(f"Orignal query: {args.query}")
            
            query = enhance_query(args.query, method=args.enhance) 
            logger.debug(f"Enhanced query: {query}")
            
            limit = args.limit 
            new_limit = limit *5  if args.rerank_method is not None else limit
            
            results = rrf_search(query, args.k, new_limit)
            logger.debug(f"Retrieved {len(results)} results: {results}")
            
            results = rerank_documents(query, results, method=args.rerank_method) [:limit]
            logger.debug(f"Retrieved {len(results)} results after rerank with '{args.rerank_method}': {[result['title'] for result in results]}")

            if args.rerank_method is not None:
                print(f"Re-ranking top {limit} results using '{args.rerank_method}' method...\n")
            print(f"Reciprocal Rank Fusion Results for '{query}' (k={args.k}):\n")
            for idx, result in enumerate(results):
                print(f"{idx + 1}. {result['title']}")
                if 'llm_score' in result:
                    print(f"   Re-rank Score: {result['llm_score']:.3f}/10")
                if 'new_rank' in result:
                    print(f"   Re-rank Rank: {result['new_rank']}")
                if 'CE_score' in result:
                    print(f"   Cross-Encoder Score: {result['CE_score']:.3f}")
                print(f"   RRF Score: {result['rrf_score']:.3f}")
                print(f"   BM25 Rank: {result['bm25_rank']}, Semantic Rank: {result['semantic_rank']}")
                print(f"   {result['description'][:100]}\n")
            if args.evaluate:
                scores = evaluate_search(query, results)
                logger.debug(f"Evaluation scores for query '{query}': {scores}")
                if scores is None or len(scores) == 0:
                    print(f"Evaluation scores for query '{query}': No relevant documents found.")
                else:
                    for idx, result in enumerate(scores):
                        title = result['title']
                        score = result['score']
                        print(f"{idx + 1}. {title}: {score}/3")
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()