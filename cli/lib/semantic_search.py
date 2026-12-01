class SemanticSearch:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        
        
def verify_model (model_name:str = "all-MiniLM-L6-v2") -> bool:
    ss = SemanticSearch(model_name)
    print(f'Model loaded: {ss.model} \n Max sequence length: {ss.model.max_seq_length}')
    return True