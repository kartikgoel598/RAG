import time
import logfire 
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from app.config import settings 
import random 

BATCH_SIZE = 50 
_GEMINI_DIM = 3072
_FALLBACK_DIM = 768 

_active_model = None 
_model_type : str | None = None 

def probe_gemini():
    try:
        model = GoogleGenerativeAIEmbeddings(
            model = 'models/gemini-embedding-2-preview',
            google_api_key = settings.gemini_api_key 
        )
        model.embed_query("test")
        logfire.info('gemini embeddings successfull')
        return model
    except Exception as e:
        logfire.warning(f"Gemini embedding probe failed: {e}")
        return None 

def _load_fallback():
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer('all-MiniLM-L6-v2')
    logfire.info('fallback embeddings loaded')
    return model

def _init():
    global _active_model , _model_type 
    if _active_model is not None :
        return 
    gemini = probe_gemini()    
    if gemini:
        _active_model = gemini
        _model_type = 'gemini'
    else:
        _active_model = _load_fallback()
        _model_type = 'fallback'

def get_embeddings_dim() -> int :
    _init()
    return _GEMINI_DIM if _model_type == 'gemini' else _FALLBACK_DIM

def embeed_batch(batch : list[str]) -> list[list[float]]:
    _init()
    if _model_type == 'gemini':
        for attempt in range(4):
            try:
                return _active_model.embed_documents(batch)
            except Exception as e:
                err = str(e).lower()
                is_rate_limit = any(x in err for x in ['rate','limit','429','quota','resource_exhausted'])
                if is_rate_limit and attempt < 3:
                    wait = random.uniform(0, 2**attempt)
                    logfire.warning(f"Gemini rate limit hit — retrying in {wait}s "
                        f"(attempt {attempt + 1}/4).")
                    time.sleep(wait)
                else:
                    logfire.error(f"gemini embedding failed in {wait}s")
                    raise 
        raise RuntimeError("Gemini embedding failed after all the 4 attempts")
    else:
        return _active_model.encode(batch, show_progress_bar=False).tolist()

def embed_query(query:str) -> list[float]:
    _init()
    if _model_type == 'gemini':
        return _active_model.embed_query(query)
    else:
        return _active_model.encode([query], show_progress_bar=False)[0].tolist()

def embed_texts(texts:list[str]) -> list[list[float]]:
    _init()
    all_embeddings : list[list[float]] = []
    for i in range(0,len(texts),BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        with logfire.span("Embed batch", model=_model_type, start=i, size=len(batch)):
            all_embeddings.extend(embeed_batch(batch))
    return all_embeddings
