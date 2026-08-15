import time
import logfire 
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from app.config import settings 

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
    