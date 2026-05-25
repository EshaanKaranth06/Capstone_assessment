import logging
from sentence_transformers import SentenceTransformer, CrossEncoder

class EmbeddingEngine:
    def __init__(self):
        logging.info("Loading local retrieval models...")
        # Dense vector model (1024 dims)
        self.embedder = SentenceTransformer("BAAI/bge-small-en-v1.5")
        # Local Cross-Encoder for high-precision reranking
        self.reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")

    def generate_vector(self, text: str) -> list[float]:
        """Converts text into a dense vector."""
        return self.embedder.encode(text, normalize_embeddings=True).tolist()

    def rerank_candidates(self, query: str, candidates: list[dict]) -> list[dict]:
        """
        Takes the raw job description and a list of candidate dictionaries from Qdrant.
        Returns the candidates sorted by their mathematical cross-encoder score.
        """
        if not candidates:
            return []

        # Create pairs: [ [JD, Resume_Summary_1], [JD, Resume_Summary_2], ... ]
        pairs = [[query, c["payload"].get("dense_summary", "")] for c in candidates]
        
        # Calculate raw similarity scores
        scores = self.reranker.predict(pairs).tolist()

        # Inject the cross-encoder score into each candidate object
        for idx, score in enumerate(scores):
            candidates[idx]["rerank_score"] = score

        # Sort candidates descending based on the new score
        ranked_candidates = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)
        return ranked_candidates