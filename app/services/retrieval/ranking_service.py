import time 
import logfire 
from flashrank import Ranker , RerankRequest

_ranker = None 

def get_ranker() -> Ranker:
    global _ranker
    if _ranker is None:
        logfire.info("initializing flashrank model locally")
        try:
            _ranker = Ranker(cache_dir="/tmp/flashrank")
        except Exception:
            _ranker = Ranker()
    return _ranker

def rerank_documents(query:str, documents:list[str], top_n:int = 5) -> list[str]:
    if not documents:
        return []
    start_time = time.time()
    logfire.info(f"ReRanker sending {len(documents)} to flashrank re ranker")
    try:
        ranker = get_ranker()
        passages = [{'id': i , "text":doc} for i,doc in enumerate(documents)]
        request = RerankRequest(query = query,passages = passages)
        results = ranker.rerank(request)
        reranked_doc = []
        for res in results[:top_n]:
            reranked_doc.append(res['text'])
        duration = time.time() - start_time
        top_score = results[0]['score'] if results else 'N/A'
        logfire.info(f"ReRanker completed in {duration:.2f}s with top score {top_score}")
        return reranked_doc
    except Exception as e:
        logfire.error(f"re ranking has failed : {e}")
        return documents[:top_n]

        