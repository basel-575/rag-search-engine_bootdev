import argparse
from lib.keyword_search import InvertedIndex, build_command,  match,  stemmer,  tokenize_text
from lib.search_utils import load_movies, load_stopwords



def main() -> None:
    
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    search_parser = subparsers.add_parser("search", help="Search movies using keywords")
    search_parser.add_argument("query", type=str, help="Search query")
    subparsers.add_parser("build", help="Build the inverted index")
    args = parser.parse_args()
    index = InvertedIndex()
    match args.command:
        case "search":

            print("Searching for: " + args.query)
            
            try:
                index.load()
            except FileNotFoundError:
                print("Index not found. Please run 'build' command first.")
                return
            res = []
            query_tokens = tokenize_text(args.query)
            
            for token in query_tokens:
                for doc_id in index.get_documents(token):
                    movie = index.docmap[doc_id]
                    if movie not in res:
                        res.append(movie)
                        if len(res) == 5:
                            break
                if len(res) == 5:
                    break

            for i, movie in enumerate(res, start=1):
                print(f"{i}. {movie['title']}")
            pass
        case "build":
            build_command()
            pass
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
