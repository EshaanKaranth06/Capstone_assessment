import os
import json
import re
from huggingface_hub import InferenceClient

class DynamicLabelGenerator:
    def __init__(self):
        # Use standard HuggingFace Inference API
        self.client = InferenceClient(
            provider="featherless-ai",
            api_key=os.getenv("HF_TOKEN")
        )
        # Use the model shown in the example snippet.
        self.model = "Qwen/Qwen2.5-3B-Instruct"

    def generate_labels_for_job(self, job_description: str) -> list[str]:
        prompt = f"""
        You are an expert technical recruiter setting up an ATS extraction pipeline.
        Read the following Job Description and identify 5-8 core categories of technical entities 
        we must extract from candidate resumes to evaluate their fit.
        
        Keep labels broad and formatted in Title Case (e.g., "Programming Language", "Cloud Platform", "CI/CD Tool", "Job Title").
        Always include "Job Title" and "Degree".
        
        Job Description:
        {job_description}
        
        Return ONLY a JSON list of strings. Do not include any other text, markdown blocks, or explanations.
        Example: ["Job Title", "Degree", "Frontend Framework", "Database", "Version Control"]
        """
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1
            )
            
            content = response.choices[0].message.content

            if content is None:
                raise ValueError("Model returned empty content")

            raw_output = content.strip()
                        
            # Robust parsing: extract the first JSON array found
            match = re.search(r'\[.*\]', raw_output, re.DOTALL)
            if match:
                raw_output = match.group(0)
                
            labels = json.loads(raw_output)
            
            # Ensure essential labels are always present
            essential_labels = ["Job Title", "Degree"]
            for el in essential_labels:
                if el not in labels:
                    labels.append(el)
                    
            return labels
            
        except Exception as e:
            print(f"Error generating dynamic labels: {e}")
            # Safe fallback if LLM output fails to parse
            return [
                "Job Title", 
                "Degree", 
                "Programming Language", 
                "Framework", 
                "Database", 
                "Cloud Platform"
            ]