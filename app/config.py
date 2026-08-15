import os 
from dotenv import load_dotenv 
load_dotenv()
class Settings:
    groq_api_key: str = os.getenv("GROQ_API_KEY")
    gemini_api_key: str = os.getenv("GEMINI_API_KEY")
    qdrant_api_key: str = os.getenv("QDARNT_API_KEY")
    qdrant_url: str = os.getenv("QDRANT_CLUSTER_ENDPOINT")
    qdrant_collection_name: str = "rag_documents"
    groq_model: str = "llama3-70b-8192"

settings = Settings()

    
