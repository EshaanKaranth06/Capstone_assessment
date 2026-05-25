import textwrap
import re
import logging
from gliner import GLiNER

class DynamicResumeExtractor:
    def __init__(self):
        logging.info("Loading GLiNER model...")
        self.ner_model = GLiNER.from_pretrained("urchade/gliner_small-v2.1")

    def extract_entities(self, raw_text: str, dynamic_labels: list[str]) -> dict:
        extracted_data = {label: set() for label in dynamic_labels}
        seen_lower = {label: set() for label in dynamic_labels}
        
        # Fast Deterministic Regex
        extracted_data["Emails"] = set(re.findall(r'[\w\.-]+@[\w\.-]+', raw_text))
        extracted_data["Phones"] = set(re.findall(r'\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}', raw_text))
        extracted_data["Links"] = set(re.findall(r'(?:https?://)?(?:www\.)?(?:linkedin\.com|github\.com)/[\w/-]+', raw_text))

        try:
            # THE FIX: Break text into safe chunks of 3000 characters without breaking words
            chunks = textwrap.wrap(raw_text, width=3000, break_long_words=False, replace_whitespace=False)
            
            # Loop through each chunk and run GLiNER
            for chunk in chunks:
                entities = self.ner_model.predict_entities(chunk, dynamic_labels, threshold=0.45)
                
                for entity in entities:
                    label = entity["label"]
                    text = entity["text"].strip().strip('.,;-/')
                    text_lower = text.lower()
                    
                    if len(text) > 1 and text_lower not in seen_lower[label]: 
                        extracted_data[label].add(text)
                        seen_lower[label].add(text_lower)

        except Exception as e:
            logging.error(f"GLiNER Extraction failed: {e}")
            
        return {k: list(v) for k, v in extracted_data.items() if v}