import string
from lib.search_utils import load_movies,load_stopwords
from nltk.stem import PorterStemmer
import pickle
        
stemmer = PorterStemmer()


def preprocess(text:str) -> str:
    translator = str.maketrans("","",string.punctuation)
    clean = text.translate(translator).lower()
    return clean


def tokenize(text: str) -> list[str]:
    clean = preprocess(text)
    return clean.split()


def filterstops(l_tokens : list[str], s_tokens: list[str]) -> list[str]:
    new_list = []
    for tok in l_tokens:
        if tok not in s_tokens:
            new_list.append(tok)
    return new_list


def match(query_tokens : list[str], tit_tokens: list[str]) -> bool:
    for q_tok in query_tokens:
        for t_tok in tit_tokens:
            if q_tok in t_tok:
                return True
    return False


def stem_tokens(tokens: list[str], stemmer: PorterStemmer):
    stemmed = []
    for tok in tokens:
        stemmed.append(stemmer.stem(tok))
    return stemmed

# finale tokenization function that combines preprocessing, tokenization, stopword filtering, and stemming
def tokenize_text(text: str) -> list[str]:
    clean = preprocess(text)
    tokens = tokenize(clean)
    stopwords = load_stopwords()
    stopwords = preprocess(stopwords).splitlines()
    filtered_tokens = filterstops(tokens, stopwords)
    stemmed_tokens = stem_tokens(filtered_tokens, stemmer)
    return stemmed_tokens

class InvertedIndex:
    
    def __init__(self):
        self.index = {}
        self.docmap = {}

    # use your existing tokenize_text helper on the input text,
    # then add each token and document ID to the index.
    def __add_document(self, doc_id, text):
        tokens = tokenize_text(text)
        for token in tokens:
            if token not in self.index:
                self.index[token] = set()
            self.index[token].add(doc_id)

    # It should get the document 
    # IDs for a single preprocessed token and return them as a sorted list in ascending order.
    def get_documents(self, term):
        return sorted(list(self.index.get(term, set())))
    #  It should call load_movies(), then add each movie to both the index and the docmap.
    # If you don't have that helper yet, extract your movie-loading code from keyword search into it, returning the movie list. Use each movie's existing id as its document ID.
    # When adding movie data to the index with __add_document(), concatenate the title and description:
    def build(self):
        data = load_movies()
        for movie in data.get("movies", []):
            doc_id = movie.get("id")
            text = f"{movie.get('title', '')} {movie.get('description', '')}"
            self.docmap[doc_id] = movie
            self.__add_document(doc_id, text)
            
    # A save method. It should save the index and docmap attributes to disk using the pickle module's dump function.
    # Use the file path/name cache/index.pkl for the index.
    # Use the file path/name cache/docmap.pkl for the docmap.
    # Create the cache directory if it doesn't exist before writing files into it!
    def save(self):
        with open("cache/index.pkl", "wb") as index_file:
            pickle.dump(self.index, index_file)

        with open("cache/docmap.pkl", "wb") as docmap_file:
            pickle.dump(self.docmap, docmap_file)
            
    def load(self):
        
        with open("cache/index.pkl", "rb") as index_file:
            self.index = pickle.load(index_file)

        with open("cache/docmap.pkl", "rb") as docmap_file:
            self.docmap = pickle.load(docmap_file)


def build_command():
    index = InvertedIndex()
    index.build()
    index.save()
    # docs = index.get_documents("merida")
    # if docs:
    #     print(f"First document for 'merida': {docs[0]}")