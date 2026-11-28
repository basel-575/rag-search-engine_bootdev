import argparse
from lib.keyword_search import InvertedIndex, build_command, filterstops, match, preprocess, stemmer, stem_tokens, tokenize
from lib.search_utils import load_movies, load_stopwords



def main() -> None:
    
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    search_parser = subparsers.add_parser("search", help="Search movies using keywords")
    search_parser.add_argument("query", type=str, help="Search query")
    subparsers.add_parser("build", help="Build the inverted index")
    args = parser.parse_args()
    index = InvertedIndex()
    stopwords = load_stopwords()
    stopwords = preprocess(stopwords).splitlines()
    match args.command:
        case "search":

            print("Searching for: " + args.query)
            
            data = load_movies()
            try:
                index.load()
            except FileNotFoundError:
                print("Index not found. Please run 'build' command first.")
                return
            res = []
            query_tokens_nstemmed = filterstops(tokenize(args.query),stopwords)
            query_tokens = stem_tokens(query_tokens_nstemmed,stemmer)
            
            for movie in data.get("movies",[]):
                title = movie.get("title","")
                tit_tokens_nstem = filterstops(tokenize(title),stopwords)
                tit_tokens = stem_tokens(tit_tokens_nstem,stemmer)
                if match(query_tokens, tit_tokens):
                    res.append(movie)
            res = res[:5]
            for i, movie in enumerate(res,start=1):
                print(f"{i}. {movie['title']}")
            pass
        case "build":
            build_command()
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
