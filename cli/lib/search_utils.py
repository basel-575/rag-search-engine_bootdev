import json
import lib.constants as CONST

def load_movies() -> dict:
    with open(f"{CONST.DATA_DIR}/movies.json","r",encoding="utf-8") as file:
        data = json.load(file)
    return data

def load_golden_dataset() -> dict:
    with open(f"{CONST.DATA_DIR}/golden_dataset.json","r",encoding="utf-8") as file:
        data = json.load(file)
    return data

def load_stopwords() -> str:
    with open(f"{CONST.DATA_DIR}/stopwords.txt","r",encoding="utf-8") as stopfile:
        stopwords = stopfile.read()
    return stopwords
