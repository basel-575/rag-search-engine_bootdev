import argparse
import lib.constants as CONST
from lib.keyword_search import InvertedIndex, build_command, bm25_idf_command
from lib.keyword_search import tokenize_text ,single_token,bm25_tf_command , bm25_search_command



def main() -> None:
    
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    search_parser = subparsers.add_parser("search", help="Search movies using keywords")
    search_parser.add_argument("query", type=str, help="Search query")
    subparsers.add_parser("build", help="Build the inverted index")
    tf_parser = subparsers.add_parser("tf", help="Get term frequency for a specific term in a document")
    tf_parser.add_argument("doc_id", type=int, help="Document ID")
    tf_parser.add_argument("term", type=str, help="Term")
    idf_parser = subparsers.add_parser("idf", help="Get inverse document frequency for a specific term")
    idf_parser.add_argument("term", type=str, help="Term")
    tf_idf_parser = subparsers.add_parser("tfidf", help="Get TF-IDF for a specific term in a document")
    tf_idf_parser.add_argument("doc_id", type=int, help="Document ID")
    tf_idf_parser.add_argument("term", type=str, help="Term")
    bm25_idf_parser = subparsers.add_parser("bm25idf", help="Get BM25 IDF score for a given term")
    bm25_idf_parser.add_argument("term", type=str, help="Term to get BM25 IDF score for")
    bm25_tf_parser = subparsers.add_parser("bm25tf", help="Get BM25 TF score for a given document ID and term")
    bm25_tf_parser.add_argument("doc_id", type=int, help="Document ID")
    bm25_tf_parser.add_argument("term", type=str, help="Term to get BM25 TF score for")
    bm25_tf_parser.add_argument("k1", type=float, nargs="?", default=CONST.BM25_K1, help="Tunable BM25 K1 parameter")
    bm25_tf_parser.add_argument("b", type=float, nargs="?", default=CONST.BM25_B, help="Tunable BM25 B parameter")
    bm25_search_parser = subparsers.add_parser("bm25search", help="Search movies using BM25 ranking")
    bm25_search_parser.add_argument("query", type=str, help="Search query")
    bm25_search_parser.add_argument("limit", type=int,nargs="?", default=5, help="Limit the number of search results")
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
        case "tf":
            try:
                index.load()
            except FileNotFoundError:
                print("Index not found. Please run 'build' command first.")
                return
            try:
                term = single_token(args.term)
            except Exception as e:
                print(f"Error: {e}")
                return
            tf = index.get_tf(args.doc_id, term)
            print(tf)
            pass
        case "idf":
            try:
                index.load()
            except FileNotFoundError:
                print("Index not found. Please run 'build' command first.")
                return
            try:
                term = single_token(args.term)
            except Exception as e:
                print(f"Error: {e}")
                return
            idf = index.get_idf(term)
            print(f"Inverse document frequency of '{args.term}': {idf:.2f}")
            pass
        case "tfidf":
            try:
                index.load()
            except FileNotFoundError:
                print("Index not found. Please run 'build' command first.")
                return
            try:
                term = single_token(args.term)
            except Exception as e:
                print(f"Error: {e}")
                return
            tf = index.get_tf(args.doc_id, term)
            idf = index.get_idf(term)
            tf_idf = tf * idf
            print(f"TF-IDF score of '{args.term}' in document '{args.doc_id}': {tf_idf:.2f}")
            pass
        case "bm25idf":
            try:
                bm25_idf = bm25_idf_command(args.term)
                print(f"BM25 IDF score of '{args.term}': {bm25_idf:.2f}")
            except FileNotFoundError:
                print("Index not found. Please run 'build' command first.")
                return
            except Exception as e:
                print(f"Error: {e}")
                return
            pass
        case "bm25tf":
            try:
                bm25_tf = bm25_tf_command(args.doc_id, args.term, args.k1)
                print(f"BM25 TF score of '{args.term}' in document '{args.doc_id}': {bm25_tf:.2f}")
            except FileNotFoundError:
                print("Index not found. Please run 'build' command first.")
                return
            except Exception as e:
                print(f"Error: {e}")
                return
            pass
        case "bm25search":
            try:
                results = bm25_search_command(args.query, args.limit)
                for i, (movie, score) in enumerate(results, start=1):
                    print(f"{i}. ({movie['id']}) {movie['title']} - Score: {score:.2f}")
            except FileNotFoundError:
                print("Index not found. Please run 'build' command first.")
                return
            except Exception as e:
                print(f"Error: {e}")
                return
            pass
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
