import argparse
from lib.evaluation import evaluate_search_rrf
def main() -> None:
    parser = argparse.ArgumentParser(description="Search Evaluation CLI")
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Number of results to evaluate (k for precision@k, recall@k)",
    )

    args = parser.parse_args()
    limit = args.limit
    evaluate_search_rrf(limit=limit)  
        

    # run evaluation logic here


if __name__ == "__main__":
    main()
    