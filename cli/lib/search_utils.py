import json


def load_movies() -> dict:
    with open("data/movies.json","r",encoding="utf-8") as file:
        data = json.load(file)
    return data

def load_golden_dataset() -> dict:
    with open("data/golden_dataset.json","r",encoding="utf-8") as file:
        data = json.load(file)
    return data

def load_stopwords() -> str:
    with open("data/stopwords.txt","r",encoding="utf-8") as stopfile:
        stopwords = stopfile.read()
    return stopwords
