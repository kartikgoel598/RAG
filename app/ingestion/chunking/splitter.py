import logfire 
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHUNK_SIZE = 1500
OVERLAP_SIZE = 200

_splitter : RecursiveCharacterTextSplitter | None = None 

def init():
    global _splitter 
    if _splitter is not None:
        return
    _splitter = RecursiveCharacterTextSplitter(
        chunk_size = CHUNK_SIZE,
        chunk_overlap = OVERLAP_SIZE,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )
    logfire.info(
        "text splitter initialised",
        chunk_size=CHUNK_SIZE,
        chunk_overlap=OVERLAP_SIZE,
    )

def split_text(text:str) -> list[str]:
    init()
    with logfire.span("Text chunking", text_length=len(text)):
        if not text.strip():
            logfire.warning("Empty text provided for chunking")
            return []
        chunks = _splitter.split_text(text)
        logfire.info(f"generated {len(chunks)} chunks")
        return chunks
