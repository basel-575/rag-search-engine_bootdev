import argparse
from lib.semantic_search import verify_model

def main() -> None:
    parser = argparse.ArgumentParser(description="Semantic Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    verify_parser = subparsers.add_parser("verify", help="Verify the semantic search model")
    verify_parser.add_argument("model_name", nargs='?', default="all-MiniLM-L6-v2", type=str, help="Name of the model to verify")
    args = parser.parse_args()

    match args.command:
        case "verify":
            verify_model(args.model_name)
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()