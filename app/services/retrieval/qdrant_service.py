import logfire
from qdrant_client import QdrantClient
from qdrant_client.http import models 
from app.config import Settings
from app.services.retrieval.embeddings import embed_query 

client = QdrantClient(
    url = Settings.QDRANT_URL,
    api_key = Settings.QDRANT_API_KEY
)

def search_enterprise_knowledge(query:str, limit: int = 10):
    try:
        query_vector = embed_query(query)
        response = client.query_points(
            collection_name = Settings.QDRANT_COLLECTION,
            query = query_vector,
            limit = limit,
            with_payload =  True 
        )
        result = []
        for res in response.points:
            result.append({
                "content": res.payload.get("text", ""),
                "source": res.payload.get("source", "Unknown"),
                "score": res.score
            })
        return result
    except Exception as e:
        logfire.error(f"Error searching enterprise knowledge: {e}")
        return []

