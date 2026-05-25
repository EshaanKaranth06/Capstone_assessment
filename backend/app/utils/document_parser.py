import logging
import pdfplumber
from pathlib import Path

class DocumentParser:
    """
    Handles parsing of resume documents (PDF, TXT, etc.).
    Extracts raw text for downstream NER and condensing.
    """
    
    @staticmethod
    def parse_pdf(file_path: str) -> str:
        """
        Extract text from a PDF file.
        Handles multi-page PDFs and logs errors gracefully.
        """
        try:
            full_text = []
            with pdfplumber.open(file_path) as pdf:
                for page_num, page in enumerate(pdf.pages, 1):
                    text = page.extract_text()
                    if text:
                        full_text.append(text)
                    else:
                        logging.warning(f"Page {page_num} in {file_path} returned empty text")
            
            result = "\n".join(full_text)
            if not result.strip():
                logging.error(f"PDF {file_path} extracted no text")
                return ""
            return result
        except Exception as e:
            logging.error(f"Failed to parse PDF {file_path}: {e}")
            return ""
    
    @staticmethod
    def parse_text(file_path: str) -> str:
        """
        Extract text from a plain text file.
        """
        try:
            with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
                return f.read()
        except Exception as e:
            logging.error(f"Failed to parse text file {file_path}: {e}")
            return ""
    
    @staticmethod
    def parse_document(file_path: str) -> str:
        """
        Universal document parser.
        Detects file type and routes to appropriate parser.
        Returns extracted text or empty string on failure.
        """
        if not file_path:
            logging.error("File path is empty")
            return ""
        
        path = Path(file_path)
        
        if not path.exists():
            logging.error(f"File does not exist: {file_path}")
            return ""
        
        suffix = path.suffix.lower()
        
        if suffix == ".pdf":
            return DocumentParser.parse_pdf(file_path)
        elif suffix in [".txt", ".text"]:
            return DocumentParser.parse_text(file_path)
        else:
            logging.warning(f"Unsupported file type: {suffix}. Attempting text parse.")
            return DocumentParser.parse_text(file_path)

