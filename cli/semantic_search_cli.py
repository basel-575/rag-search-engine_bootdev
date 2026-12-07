import argparse
from lib.semantic_search import verify_model , embed_text , verify_embeddings , embed_query_text , semantic_search
from lib.chunking import chunk_text , semantic_chunk_text, embed_chunks , search_chunks



def main() -> None:
    parser = argparse.ArgumentParser(description="Semantic Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    verify_parser = subparsers.add_parser("verify", help="Verify the semantic search model")
    verify_parser.add_argument("model_name", nargs='?', default="all-MiniLM-L6-v2", type=str, help="Name of the model to verify")
    embed_text_parser = subparsers.add_parser("embed-text", help="Generate embedding for a given text")
    embed_text_parser.add_argument("text", type=str, help="Text to generate embedding for")
    embed_query_parser = subparsers.add_parser("embed-query", help="Generate embedding for a given query")
    embed_query_parser.add_argument("query", type=str, help="Query to generate embedding for")
    search_parser = subparsers.add_parser("search", help="Perform semantic search for a given query")
    search_parser.add_argument("query", type=str, help="Query to search for")
    search_parser.add_argument("--limit", type=int, nargs='?', default=5, help="Number of results to return")
    chunk_parser = subparsers.add_parser("chunk", help="Chunk a given text into smaller pieces")
    chunk_parser.add_argument("text", type=str, help="Text to chunk")
    chunk_parser.add_argument("--chunk-size", type=int, nargs='?', default=200, help="Size of each chunk")
    chunk_parser.add_argument("--overlap", type=int, nargs='?', default=0, help="Number of overlapping words between chunks")
    verify_embeddings_parser = subparsers.add_parser("verify-embeddings", help="Verify embeddings for the documents")
    search_chunks_parser = subparsers.add_parser("search-chunked", help="Search for chunks matching a query")
    search_chunks_parser.add_argument("query", type=str, help="Query to search for")
    search_chunks_parser.add_argument("--limit", type=int, nargs='?', default=5, help="Number of results to return")
    semantic_chunk_parser = subparsers.add_parser("semantic-chunk", help="Chunk a given text into smaller pieces and generate embeddings for each chunk")
    semantic_chunk_parser.add_argument("text", type=str, help="Text to chunk and generate embeddings for")
    semantic_chunk_parser.add_argument("--max-chunk-size", type=int, nargs='?', default=4, help="Size of each chunk")
    semantic_chunk_parser.add_argument("--overlap", type=int, nargs='?', default=0, help="Number of overlapping words between chunks")
    embed_chunks_parser = subparsers.add_parser("embed-chunks", help="Generate embeddings for a list of chunks")
    
    args = parser.parse_args()

    match args.command:
        case "verify":
            verify_model(args.model_name)
        case "embed-text":
            embed_text(args.text)
        case "embed-query":
            embed_query_text(args.query)
        case "verify-embeddings":
            verify_embeddings()
        case "search":
            semantic_search(args.query, args.limit)
        case "search-chunked":
            search_chunks(args.query, args.limit)
        case "chunk":
            chunks = chunk_text(args.text, args.chunk_size, args.overlap)
            print(f"Chunking {len(args.text)} characters")
            for i, chunk in enumerate(chunks, start=1):
                print(f"{i}. {chunk}")
            pass
        case "semantic-chunk":
            chunks = semantic_chunk_text(args.text, args.max_chunk_size, args.overlap)
            print(f"Semantically chunking {len(args.text)} characters")
            for i, chunk in enumerate(chunks, start=1):
                print(f"{i}. {chunk}")
            pass
        case "embed-chunks":
            embed_chunks()
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()