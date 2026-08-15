import logfire

def parse_txt(file_path:str):
    with logfire.span('TXT_PARSING',filename=file_path):
        try:
            with open(file_path,'r',encoding='utf-8',errors='ignore') as f:
                content = f.read()
                return content
        except Exception as e:
            logfire.error(f"Error parsing TXT file: {e}")
            raise e