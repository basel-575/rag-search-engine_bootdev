import string
from typing import Counter
import lib.constants  as CONST
from lib.search_utils import load_movies,load_stopwords
from nltk.stem import PorterStemmer
import pickle
import math
import os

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


def single_token(text: str) -> str:
    tokens = tokenize_text(text)
    if tokens.__len__() > 1:
        raise Exception("More than one token found")
    return tokens[0] if tokens else ""

class InvertedIndex:
    
    def __init__(self):
        self.index = {}
        self.docmap = {}
        # it should be a dictionary mapping document IDs to Counter objects.
        self.term_frequencies = {} 
        self.doc_lengths = {}  # Dictionary to store document lengths
        self.doc_lengths_path = os.path.join(CONST.CACHE_DIR, "doc_lengths.pkl")
        self.docmap_path = os.path.join(CONST.CACHE_DIR, "docmap.pkl")
        self.index_path = os.path.join(CONST.CACHE_DIR, "index.pkl")
        self.tf_path = os.path.join(CONST.CACHE_DIR, "term_frequencies.pkl")
        
    # use your existing tokenize_text helper on the input text,
    # then add each token and document ID to the index.
    def __add_document(self, doc_id, text):
        tokens = tokenize_text(text)
        self.doc_lengths[doc_id] = len(tokens)
        for token in tokens:
            if token not in self.index:
                self.index[token] = set()
            self.index[token].add(doc_id)
            if doc_id not in self.term_frequencies:
                self.term_frequencies[doc_id] = Counter()
            self.term_frequencies[doc_id][token] += 1

    # It should get the document 
    # IDs for a single preprocessed token and return them as a sorted list in ascending order.
    def get_documents(self, term):
        return sorted(list(self.index.get(term, set())))
    
    
    
    def get_tf(self, doc_id, term):
        return self.term_frequencies.get(doc_id, Counter()).get(term, 0)
    
    def get_idf(self, term):
        N = len(self.docmap)
        df = len(self.index.get(term, set()))
        return math.log((N +1) / (df+1))
    
    def get_bm25_idf(self, term: str) -> float:
        N = len(self.docmap)
        df = len(self.index.get(term, set()))
        return math.log((N - df + 0.5) / (df + 0.5) + 1)
    
    def get_bm25_tf(self, doc_id, term, k1=CONST.BM25_K1 , b=CONST.BM25_B)-> float:
        tf = self.get_tf(doc_id, term)
        avg_doc_length = self.__get_avg_doc_length()
        length_norm = 1 - b + b * (self.doc_lengths.get(doc_id, 0) / avg_doc_length)
        return (tf * (k1 + 1)) / (tf + k1 * length_norm)
    
    def bm25(self, doc_id, term) -> float:
        idf = self.get_bm25_idf(term)
        tf = self.get_bm25_tf(doc_id, term)
        return idf * tf
    
    
    def bm25_search(self, query, limit) :
        query_tokens = tokenize_text(query)
        scores = {}
        for doc_id in self.docmap:
            score = 0
            for token in query_tokens:
                score += self.bm25(doc_id, token)
            if score > 0:
                scores[doc_id] = score
        sorted_docs = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [(self.docmap[doc_id], score) for doc_id, score in sorted_docs[:limit]]
    
    
    def __get_avg_doc_length(self) -> float:
        if not self.doc_lengths:
            return 0.0
        total_length = sum(self.doc_lengths.values())
        return total_length / len(self.doc_lengths)
    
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
        with open(self.index_path, "wb") as index_file:
            pickle.dump(self.index, index_file)

        with open(self.docmap_path, "wb") as docmap_file:
            pickle.dump(self.docmap, docmap_file)
        
        with open(self.tf_path, "wb") as tf_file:
            pickle.dump(self.term_frequencies, tf_file)
            
        with open(self.doc_lengths_path, "wb") as doc_lengths_file:
            pickle.dump(self.doc_lengths, doc_lengths_file)
            
    def load(self):
        
        with open(self.index_path, "rb") as index_file:
            self.index = pickle.load(index_file)

        with open(self.docmap_path, "rb") as docmap_file:
            self.docmap = pickle.load(docmap_file)

        with open(self.tf_path, "rb") as tf_file:
            self.term_frequencies = pickle.load(tf_file)
            
        with open(self.doc_lengths_path, "rb") as doc_lengths_file:
            self.doc_lengths = pickle.load(doc_lengths_file)

def build_command():
    index = InvertedIndex()
    index.build()
    index.save()
    # docs = index.get_documents("merida")
    # if docs:
    #     print(f"First document for 'merida': {docs[0]}")
    
def bm25_idf_command(term: str) -> float:
    index = InvertedIndex()
    index.load()
    term = single_token(term)
    return index.get_bm25_idf(term)

def bm25_tf_command(doc_id: int, term: str,k1: float= CONST.BM25_K1 , b: float= CONST.BM25_B) -> float:
    index = InvertedIndex()
    index.load()
    term = single_token(term)
    return index.get_bm25_tf(doc_id, term, k1, b)

def bm25_search_command(query: str, limit: int):
    index = InvertedIndex()
    index.load()
    return index.bm25_search(query, limit)