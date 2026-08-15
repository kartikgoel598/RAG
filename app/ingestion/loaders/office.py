import logfire 
from unstructured.partition.auto import partition

def parse_office(file_path:str):
    with logfire.span('office document parsing',filename = file_path):
        try:
            elements = partition(filename = file_path)
            text = "\n\n".join([str(el) for el in elements])
            return text
        except Exception as e:
            logfire.error(f"Error parsing office document: {e}")
            raise e