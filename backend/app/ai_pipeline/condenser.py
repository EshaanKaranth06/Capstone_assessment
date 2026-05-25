import os
import json
import re

from huggingface_hub import InferenceClient


class ProfileCondenser:
    def __init__(self):
        self.client = InferenceClient(
        provider="featherless-ai",
        api_key=os.getenv("HF_TOKEN")
)
        self.model = "Qwen/Qwen2.5-7B-Instruct"

    def normalize_and_summarize(self, raw_text: str, gliner_data: dict) -> dict:
        prompt = f"""
You are a technical recruiting assistant.
Your task is to structure and synthesize candidate information.

1. Normalize the extracted skills (e.g., "JS" -> "JavaScript").
2. Calculate the total years of work experience.
3. Identify the Primary Job Category (e.g., "Data Science", "Backend Developer", "HR").
4. Identify the Highest Education Level (e.g., "Bachelors", "Masters", "High School").
5. Write a dense, 2-sentence technical summary of core competencies.

Extracted Entities: {gliner_data}
Raw Text Extract: {raw_text[:1500]}

Return ONLY valid JSON in this exact structure, with no extra text:
{{
    "normalized_skills": ["skill1", "skill2"],
    "total_years_experience": 0,
    "primary_category": "<string>",
    "highest_education": "<string>",
    "dense_summary": "<summary string>"
}}
"""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                # NOTE: do NOT pass response_format — huggingface_hub InferenceClient
                # does not accept a plain dict there; parse JSON from text instead.
                max_tokens=512,
                temperature=0.1,
            )

            content = response.choices[0].message.content or ""
            llm_output = self._extract_json(content)
            return {**gliner_data, **llm_output}

        except Exception as e:
            print(f"Condensation failed: {e}")
            return {
                **gliner_data,
                "normalized_skills": gliner_data.get("Programming Language", []),
                "total_years_experience": 0,
                "primary_category": "Unknown",
                "highest_education": "Unknown",
                "dense_summary": "Summary generation failed.",
            }

    @staticmethod
    def _extract_json(text: str) -> dict:
        """Strip markdown fences then parse the first JSON object found."""
        # Remove ```json ... ``` or ``` ... ``` fences
        text = re.sub(r"```(?:json)?", "", text).strip("`").strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", text, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group())
                except json.JSONDecodeError:
                    pass
        return {}