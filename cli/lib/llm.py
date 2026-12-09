import os , json
from textwrap import dedent
import time
import lib.constants as CONST
from unittest import case
from openai import OpenAI
from dotenv import load_dotenv
from sentence_transformers import CrossEncoder


load_dotenv()
api_key = os.getenv("OPENROUTER_API_KEY")

client = OpenAI(
  base_url="https://openrouter.ai/api/v1",
  api_key=api_key,
)

class _cross_encoder_rerank_model:
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance.model = CrossEncoder(
                CONST.CEM_NAME,
                device="cuda" if os.environ.get("USE_CUDA", "0") == "1" else "cpu",
                local_files_only=True,
            )
        return cls._instance

def rag_answer(query: str, documents: list[dict], method: str) -> str:
    # doc_str = "\n".join([f"{doc.get('title', '')} - {doc.get('document', '')}" for doc in documents])
    prompt = get_prompt_docs(query, method, documents)
    answer = model_query(prompt)
    return answer

def enhance_query(query: str, method: str) -> str:
    if method is None:
        return query

    prompt = get_prompt(query, method)
    enhanced_query = model_query(prompt)
 
    print(f"Enhanced query ({method}): '{query}' -> '{enhanced_query}'\n")
    return enhanced_query
    
def _individual_rerank(query: str, documents: list[dict] , method: str = "individual") -> list[dict]:
    for doc in documents:
        
        prompt = get_prompt_docs(query, method, doc)
        score = model_query(prompt)
        try:
            doc['llm_score'] = float(score)
        except ValueError:
            print(f"Warning: Could not convert LLM score '{score}' to float for document '{doc.get('title', '')}'. Setting score to 0.")
            doc['llm_score'] = 0.0
        time.sleep(3)  
    sorted_documents = sorted(documents, key=lambda x: x['llm_score'], reverse=True)
    return sorted_documents

def _batch_rerank(query: str, documents: list[dict], method: str = "batch") -> list[dict]:
    movies = []
    mapping = {}
    for doc in documents:
        movie_str = f"{doc['id']}: {doc.get('title', '')} - {doc.get('document', '')}"
        movies.append(movie_str)
        mapping[doc['id']] = doc
        
    doc_str = "\n".join(movies)
    prompt = get_prompt_docs(query, method, doc_str)
    ranking_response = model_query(prompt)
    try:
        ranked_indices = json.loads(ranking_response)
    except (json.JSONDecodeError, ValueError) as e:
        print(f"Warning: Could not parse ranking response '{ranking_response}'. Error: {e}. Returning original document order.")
        return documents
    # the llm will return a list of document ids in order of relevance, so we need to map them back to the original documents
    sorted_documents = []
    for doc_id in ranked_indices:
        if doc_id in mapping:
            result = mapping[doc_id]
            result['new_rank'] = len(sorted_documents) + 1
            sorted_documents.append(result)
        else:
            print(f"Warning: Document ID '{doc_id}' from LLM ranking not found in original documents. Skipping.")
    return sorted_documents

def _cross_encoder_rerank(query: str, documents: list[dict], method: str = "cross_encoder") -> list[dict]:
    rerank = _cross_encoder_rerank_model()
    pairs = [(query, f"{doc.get('title', '')} - {doc.get('document', '')}") for doc in documents]
    scores = rerank.model.predict(pairs)
    results_with_scores = []
    for doc, score in zip(documents, scores):
        doc['CE_score'] = float(score)
        results_with_scores.append(doc)
    sorted_documents = sorted(results_with_scores, key=lambda x: x['CE_score'], reverse=True)
    return sorted_documents

def rerank_documents(query: str, documents: list[dict], method: str) -> list[dict]:
    if method is None:
        return documents

    match method:
        case "individual":
            return _individual_rerank(query, documents)
        case "batch":
            return _batch_rerank(query, documents)
        case "cross_encoder":
            return _cross_encoder_rerank(query, documents)
    return documents
 
def model_query(prompt: str) -> str:
    response = client.chat.completions.create(
        model="nvidia/nemotron-3-ultra-550b-a55b:free",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
    )
    return response.choices[0].message.content
    
def evaluate_search(query: str, results:list[dict]) -> list[dict]:   
    prompt = get_prompt_evaluation(query, results)
    result = model_query(prompt)
    scores = []
    try:
        scores = json.loads(result)
        # assign movie titles to scores for better clarity
        if len(scores) != len(results):
            print(f"Warning: Number of scores ({len(scores)}) does not match number of results ({len(results)}). Returning empty scores.")
            print(f"Scores: {scores}")
            return []
        for i, score in enumerate(scores):
            if not isinstance(score, int) or score < 0 or score > 3:
                print(f"Warning: Invalid score '{score}' for result '{results[i].get('title', '')}'. Scores must be integers between 0 and 3. Returning empty scores.")
                return []
            scores[i] = {"title": results[i].get("title", ""), "score": score}
    except (json.JSONDecodeError, ValueError) as e:
        print(f"Warning: Could not parse evaluation response '{result}'. Error: {e}. Returning empty scores.")
        return []
    
    return sorted(scores, key=lambda x: x['score'], reverse=True)

def get_prompt(query: str, method: str) -> str:
    match method:
        case "spell":
            return dedent(f"""\
                Fix any spelling errors in the user-provided movie search query below.
                Correct only clear, high-confidence typos. Do not rewrite, add, remove, or reorder words.
                Preserve punctuation and capitalization unless a change is required for a typo fix.
                If there are no spelling errors, or if you're unsure, output the original query unchanged.
                Output only the final query text, nothing else.
                User query: "{query}"
            """).strip()
        case "rewrite":
            return dedent(f"""\
                Rewrite the user-provided movie search query below to be more specific and searchable.

                Consider:
                - Common movie knowledge (famous actors, popular films)
                - Genre conventions (horror = scary, animation = cartoon)
                - Keep the rewritten query concise (under 10 words)
                - It should be a Google-style search query, specific enough to yield relevant results
                - Don't use boolean logic

                Examples:
                - "that bear movie where leo gets attacked" -> "The Revenant Leonardo DiCaprio bear attack"
                - "movie about bear in london with marmalade" -> "Paddington London marmalade"
                - "scary movie with bear from few years ago" -> "bear horror movie 2015-2020"

                If you cannot improve the query, output the original unchanged.
                Output only the rewritten query text, nothing else.

                User query: "{query}"
            """).strip()

        case "expand":
            return dedent(f"""\
                Expand the user-provided movie search query below with related terms.

                Add synonyms and related concepts that might appear in movie descriptions.
                Keep expansions relevant and focused.
                Output only the additional terms; they will be appended to the original query.

                Examples:
                - "scary bear movie" -> "scary horror grizzly bear movie terrifying film"
                - "action movie with bear" -> "action thriller bear chase fight adventure"
                - "comedy with bear" -> "comedy funny bear humor lighthearted"

                User query: "{query}"
            """).strip()
        case _:
            return query  
        
        
def get_prompt_docs(query: str, method: str , doc) -> str:
    match method:
        case "individual":
            return dedent(f"""\
                Rate how well this movie matches the search query.

                Query: "{query}"
                Movie: {doc.get("title", "")} - {doc.get("document", "")}

                Consider:
                - Direct relevance to query
                - User intent (what they're looking for)
                - Content appropriateness

                Rate 0-10 (10 = perfect match).
                Output ONLY the number in your response, no other text or explanation.

                Score:
            """).strip()
        case "batch":
            return dedent(f"""\
                Rank the movies listed below by relevance to the following search query.

                Query: "{query}"

                Movies:
                {doc}

                Return the movie IDs in order of relevance, best match first.

                Your response must be a raw JSON array of integers.
                Do not wrap the JSON in Markdown. Do not use a ```json code block.
                Do not include any explanatory text.

                For example:
                [75, 12, 34, 2, 1]

                Ranking:
            """).strip()
        case "answer":
            return dedent(f"""\
                You are a RAG agent for Webflyx, a movie streaming service.
                Your task is to provide a natural-language answer to the user's query based on documents retrieved during search.
                Provide a comprehensive answer that addresses the user's query.

                Query: {query}

                Documents:
                {doc}

                Answer:
            """).strip()
        case "summarize":
            return dedent(f"""\
                Provide information useful to the query below by synthesizing data from multiple search results in detail.

                The goal is to provide comprehensive information so that users know what their options are.
                Your response should be information-dense and concise, with several key pieces of information about the genre, plot, etc. of each movie.

                This should be tailored to Webflyx users. Webflyx is a movie streaming service.

                Query: {query}

                Search results:
                {doc}

                Provide a comprehensive 3–4 sentence answer that combines information from multiple sources:
            """).strip()
        case "citation":
            return dedent(f"""\
                Answer the query below and give information based on the provided documents.

                The answer should be tailored to users of Webflyx, a movie streaming service.
                If not enough information is available to provide a good answer, say so, but give the best answer possible while citing the sources available.

                Query: {query}

                Documents:
                {doc}

                Instructions:
                - Provide a comprehensive answer that addresses the query
                - Cite sources in the format [1], [2], etc. when referencing information
                - If sources disagree, mention the different viewpoints
                - If the answer isn't in the provided documents, say "I don't have enough information"
                - Be direct and informative

                Answer:
            """).strip()
        case "question":
            return dedent(f"""\
                Answer the user's question based on the provided movies that are available on Webflyx, a streaming service.

                Question: {query}

                Documents:
                {doc}

                Instructions:
                - Answer questions directly and concisely
                - Be casual and conversational
                - Don't be cringe or hype-y
                - Talk like a normal person would in a chat conversation

                Answer:
            """).strip()
        case _:
            return ""
        
def get_prompt_evaluation(query: str, results:list[dict]) -> str:
    results_str = "\n".join([f"{i+1}. {result.get('title', '')} - {result.get('description', '')[:100]}\
        | Scores: [BM25 Rank: {result.get('bm25_rank', 'N/A')}, RRF Score: {result.get('rrf_score', 'N/A')}, \
        LLM Score: {result.get('llm_score', 'N/A')}, New Rank: {result.get('new_rank', 'N/A')}, \
        Cross-Encoder Score: {result.get('CE_score', 'N/A')}]" for i, result in enumerate(results)])
    
    
    return dedent(f"""\
        Rate how relevant each result is to this query on a 0-3 scale:

        Query: "{query}"

        Results:
        {results_str}

        Scale:
        - 3: Highly relevant
        - 2: Relevant
        - 1: Marginally relevant
        - 0: Not relevant

        Do NOT give any numbers other than 0, 1, 2, or 3.

        Return ONLY the scores in the same order you were given the documents. Return a valid JSON list, nothing else. For example:

        [2, 0, 3, 2, 0, 1]
    """).strip()
