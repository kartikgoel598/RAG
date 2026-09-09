import os 
import sys 
import uuid 
import json 
import logfire 

from qdrant_client import QdrantClient
from qdrant_client.http import models 

from app.config import settings
from app.services.retrieval.embeddings import embed_texts, get_embeddings_dim
from app.ingestion.loaders.pdf import parse_pdf
from app.ingestion.loaders.html import parse_html
from app.ingestion.loaders.txt import parse_txt
from app.ingestion.loaders.office import parse_office
from app.ingestion.chunking.splitter import split_text

logfire.configure(service_name = "enterprise-system-RAG")

PROCESSED_DATA_DIR = 'processed_data'
ID_NAMESPACE = uuid.NAMESPACE_DNS 

qdrant_client = QdrantClient(
    url = settings.qdrant_url,
    api_key = settings.qdrant_api_key
)

def save_processed_locally(data:dict,source_type:str,filename:str) -> str:
    folder = os.path.join(PROCESSED_DATA_DIR , source_type)
    os.makedirs(folder , exist_ok = True)
    dest = os.path.join(folder, f"{filename}.json")
    with open(dest, 'w',encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return dest

def make_point_id(filename:str , source_type:str, chunk_index:int) -> str:
    name = f"{source_type}_{filename}_{chunk_index}"
    return str(uuid.uuid5(ID_NAMESPACE,name))

def process_file(file_path:str , filename:str , source_type:str):
    with logfire.span('processign file', file = filename, source = source_type):
        try:
            ext = filename.lower().rsplit(".",1)[-1]
            if ext =='pdf':
                full_text = parse_pdf(file_path)
            elif ext in ('html','htm'):
                full_text = parse_html(file_path)
            elif ext in ('pptx','docx'):
                full_text = parse_office(file_path)
            elif ext == 'txt':
                full_text = parse_txt(file_path)
            else:
                logfire.warning(f"unsupported file type: {filename}")
                return
            if not full_text or not full_text.strip():
                logfire.warning(f"no text extracted from {filename}")
                return
            
            chunks = split_text(full_text)
            if not chunks:
                logfire.warning(f"no chunks generated from {filename}")
                return
            processed_data = {
                'filename': filename,
                'source_type': source_type,
                'chunks': chunks
            }
            local_path = save_processed_locally(processed_data, source_type, filename)
            logfire.info(f"saved processed data locally: {local_path}")

            with logfire.span("vectorizing and indexing"):
                embeddings = embed_texts(chunks)
                points = [
                    models.PointStruct(
                        id = make_point_id(source_type,filename,i),
                        vector = vector,
                        payload = {
                            "text": chunk,
                            "source":filename,
                            "source_type": source_type,
                        }
                    )
                    for i,(chunk,vector) in enumerate(zip(chunks,embeddings))
                ]
                qdrant_client.upsert(
                    collection_name = settings.QDRANT_COLLECTION,
                    points = points
                )
                logfire.info(f"indexed {len(points)} vectors in Qdrant from {filename}")
        except Exception as e:
            logfire.error(f"failed to process {filename}: {e}")
            raise


def process_directory(dir_path:str , source_type:str):
    with logfire.span("scanning directory",path = dir_path , source = source_type):
        files = [f for f in os.listdir(dir_path) if os.path.isfile(os.path.join(dir_path, f))]
        logfire.info(f"Found {len(files)} files in {dir_path}.")
        for filename in files:
            process_file(os.path.join(dir_path, filename), filename, source_type)  
def run_universal_ingestion(base_dir:str , explicit_source_type:str = None , wipe: bool = False):
    with logfire.span("universal ingestion started", base_directory = base_dir):
        if wipe:
            with logfire.span("wiping the old collection from qdrant"):
                if qdrant_client.collection_exists(settings.QDRANT_COLLECTION):
                    qdrant_client.delete_collection(settings.QDRANT_COLLECTION)
                    logfire.info(f"Collection '{settings.QDRANT_COLLECTION}' deleted.")
        if not qdrant_client.collection_exists(settings.QDRANT_COLLECTION):
            dim = get_embeddings_dim()
            qdrant_client.create_collection(
                collection_name = settings.QDRANT_COLLECTION,
                vectors_config = models.VectorParams(
                    size=dim,
                    distance = models.Distance.COSINE,
                ),
            )
            logfire.info(f'created collection {settings.QDRANT_COLLECTION}')
            
            subdirs = [
                d for d in os.listdir(base_dir)
                if os.path.isdir(os.path.join(base_dir,d))
            ]
            if not subdirs:
                if explicit_source_type:
                    source_type = explicit_source_type
                else:
                    base_name = os.path.basename(os.path.normapth(base_dir)).lower()
                    source_type = (
                        "true" if "true" in base_name
                        else "noisy" if "noisy" in base_name
                        else "general"
                    )
                logfire.info(f"no sub folders found processing {base_dir} as {source_type}")
                process_directory(base_dir,source_type)
            else:
                for subdir in subdirs:
                    source_type =(
                        "true" if "true" in subdir.lower()
                        else "noisy" if "noisy" in subdir.lower()
                        else subdir
                    )
                    process_directory(os.path.join(base_dir,subdir),source_type)

if __name__ == "__main__":
    wipe_requested = "--wipe" in sys.argv
    clean_args = [a for a in sys.argv if a != "--wipe"]
 
    target_dir = clean_args[1] if len(clean_args) > 1 else "DATA"
    explicit_type = clean_args[2] if len(clean_args) > 2 else None
 
    if not os.path.exists(target_dir):
        print(f"Error: path '{target_dir}' does not exist.")
        sys.exit(1)
 
    run_universal_ingestion(target_dir, explicit_source_type=explicit_type, wipe=wipe_requested)
    logfire.info("Ingestion job completed.")

