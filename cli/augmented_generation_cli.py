import argparse
from lib.augmented_generation import rag_stuff

def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieval Augmented Generation CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    summary_parser = subparsers.add_parser("summarize", help="Perform RAG (search + generate summary)")
    summary_parser.add_argument("query", type=str, help="Search query for RAG")
    summary_parser.add_argument("--limit", type=int, default=5, help="Number of top documents to retrieve (default: 5)")
    rag_parser = subparsers.add_parser("rag", help="Perform RAG (search + generate answer)")
    rag_parser.add_argument("query", type=str, help="Search query for RAG")
    citation_parser = subparsers.add_parser("citations", help="Perform RAG (search + generate citation)")
    citation_parser.add_argument("query", type=str, help="Search query for RAG")
    citation_parser.add_argument("--limit", type=int, default=5, help="Number of top documents to retrieve (default: 5)")
    question_parser = subparsers.add_parser("question", help="Perform RAG (search + generate answer)")
    question_parser.add_argument("query", type=str, help="Search query for RAG")
    question_parser.add_argument("--limit", type=int, default=5, help="Number of top documents to retrieve (default: 5)")
    args = parser.parse_args()

    match args.command:
        case "rag":
            rag_results, answer = rag_stuff(args.query , method="answer", limit=args.limit)
            print(f"Search Results:")
            for title in rag_results:
                print(f"- {title}")
            print(f"\nRAG Response:\n{answer}")
        case "summarize":
            rag_results, answer = rag_stuff(args.query , method="summarize", limit=args.limit)
            print(f"Search Results:")
            for title in rag_results:
                print(f"- {title}")
            print(f"\nLLM Summary::\n{answer}")
        case "citations":
            rag_results, answer = rag_stuff(args.query , method="citation", limit=args.limit)
            print(f"Search Results:")
            for title in rag_results:
                print(f"- {title}")
            print(f"\nLLM Answer:\n{answer}")
        case "question":
            rag_results, answer = rag_stuff(args.query , method="question", limit=args.limit)
            print(f"Search Results:")
            for title in rag_results:
                print(f"- {title}")
            print(f"\nAnswer:\n{answer}")
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()