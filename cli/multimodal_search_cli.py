import argparse
from lib.multimodal_search import verify_image_embedding, image_search_command


def main() -> None:
    parser = argparse.ArgumentParser(description="Search Evaluation CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    verify_parser = subparsers.add_parser("verify-image-embedding", help="Verify image embedding")
    verify_parser.add_argument("image_path", type=str, help="Path to the image file for embedding verification")
    search_parser = subparsers.add_parser("image-search", help="Search with an image")
    search_parser.add_argument("image_path", type=str, help="Path to the image file for searching")
    search_parser.add_argument("--top-k", type=int, default=5,nargs = "?", help="Number of top results to return")
    args = parser.parse_args()
    
    match args.command:
        case "verify-image-embedding":
            verify_image_embedding(args.image_path)
        case "image-search":
            results =image_search_command(args.image_path, args.top_k)
            for i, result in enumerate(results, start=1):
                print(f"{i}. {result['title']} (similarity: {result['similarity_score']:.3f})")
                print(f"    {result['description'][:100]}...\n")
                
        case _:
            parser.print_help()

if __name__ == "__main__":
    main()
    