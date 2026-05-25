import os
import sys                         
from pathlib import Path           
import pytest
from deepeval import assert_test
from deepeval.test_case import LLMTestCase
from deepeval.metrics import ContextualRelevancyMetric
from deepeval.models.base_model import DeepEvalBaseLLM
from huggingface_hub import InferenceClient

from app.ai_pipeline.embeddings import EmbeddingEngine
from app.database.qdrant_client import ResumeDatabase
from app.ai_pipeline.agents import HiringIntelligenceJudge

# --- THE PATH FIX ---
SCRIPT_DIR = Path(__file__).resolve().parent  # backend/app/tests
APP_DIR = SCRIPT_DIR.parent                   # backend/app
BACKEND_DIR = APP_DIR.parent                  # backend
sys.path.insert(0, str(BACKEND_DIR))
# 1. Correct way to use a custom model with DeepEval —
#    subclass DeepEvalBaseLLM and wire in your HF client
class QwenDeepEvalModel(DeepEvalBaseLLM):
    def __init__(self):
        self.client = InferenceClient(
            provider="featherless-ai",
            api_key=os.getenv("HF_TOKEN"),
        )
        self.model_name = "Qwen/Qwen2.5-7B-Instruct"

    def load_model(self):
        return self.client

    def generate(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=512,
            temperature=0.1,
        )
        return response.choices[0].message.content or ""

    async def a_generate(self, prompt: str) -> str:
        # DeepEval calls this for async flows — delegate to sync for simplicity
        return self.generate(prompt)

    def get_model_name(self) -> str:
        return self.model_name


custom_deepeval_model = QwenDeepEvalModel()


def test_retrieval_relevancy():
    """
    Tests if the RAG pipeline retrieves resumes that match the Job Description.
    """
    job_description = (
        "Looking for a Senior Python Developer with AWS and FastAPI experience. "
        "Minimum 3 years experience."
    )

    embedder = EmbeddingEngine()
    db = ResumeDatabase()
    judge = HiringIntelligenceJudge()

    query_vector = embedder.generate_vector(job_description)

    # FIX: client.search() removed in qdrant-client ≥1.7 — use query_points()
    search_response = db.client.query_points(
        collection_name=db.collection_name,
        query=query_vector,
        limit=5,
        with_payload=True,
    )
    raw_points = search_response.points  # list[ScoredPoint]

    if not raw_points:
        pytest.skip("No candidates in database — run ingestion first.")

    # FIX: .payload is typed as Payload | None — guard before use
    top_point = raw_points[0]
    if top_point.payload is None:
        pytest.skip("Top candidate has no payload.")

    retrieved_contexts = [
        point.payload.get("dense_summary", "") if point.payload else ""
        for point in raw_points
    ]

    top_candidate_payload = dict(top_point.payload)  # cast Payload → dict for judge
    evaluation = judge.judge_candidate(job_description, top_candidate_payload)
    actual_explanation = evaluation["explanation"]

    relevancy_metric = ContextualRelevancyMetric(
        threshold=0.7,
        model=custom_deepeval_model,
        include_reason=True,
    )

    test_case = LLMTestCase(
        input=job_description,
        actual_output=actual_explanation,
        retrieval_context=retrieved_contexts,
    )

    assert_test(test_case, [relevancy_metric])