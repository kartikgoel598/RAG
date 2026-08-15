import pdfplumber
from pypdf import PdfReader
import logfire
import pytesseract
from pdf2image import convert_from_path


def parse_pdf(file_path: str):
    with logfire.span("parsing the pdf file", filename=file_path):
        try:
            reader = PdfReader(file_path)
            total_pages = len(reader.pages)
            logfire.info(f"PDF has {total_pages} pages")

            text_parts: list[tuple[int, str]] = []
            blank_pages: list[int] = []

            for i, page in enumerate(reader.pages):
                text = page.extract_text() or ''
                if text.strip():
                    text_parts.append((i + 1, text))
                else:
                    blank_pages.append(i + 1)

            still_blank_pages: list[int] = []

            if blank_pages:
                logfire.info(f"pypdf returned blank pages {blank_pages}")
                try:
                    with pdfplumber.open(file_path) as pdf:
                        for page_num in blank_pages:
                            page = pdf.pages[page_num - 1]
                            fallback_text = page.extract_text() or ""
                            if fallback_text.strip():
                                text_parts.append((page_num, fallback_text))
                            else:
                                still_blank_pages.append(page_num)
                except Exception as e:
                    logfire.warning(f"pdfplumber has failed to extract text from the blank pages: {e}")
                    still_blank_pages = blank_pages

            if still_blank_pages:
                logfire.info('trying ocr method for the scanned images')
                for page_num in still_blank_pages:
                    try:
                        images = convert_from_path(
                            file_path, first_page=page_num, last_page=page_num
                        )
                        ocr_text = pytesseract.image_to_string(images[0])
                        if ocr_text.strip():
                            text_parts.append((page_num, ocr_text))
                    except Exception as e:
                        logfire.warning(f"OCR failed for page {page_num}: {e}")

            text_parts.sort(key=lambda x: x[0])
            full_text = '\n'.join(t for _, t in text_parts)

            if full_text.strip():
                logfire.info("text successfully extracted from pdf")
            else:
                logfire.info("no text could be extracted")

            return full_text
        except Exception as e:
            logfire.error(f"Failed to parse PDF: {e}")
            raise