import os
import uuid
import logging
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams, PointStruct
from dotenv import load_dotenv

load_dotenv()

class ResumeDatabase:
    def __init__(self):
        # 1. Connect to Hosted Qdrant Cloud via Environment Variables
        qdrant_url = os.getenv("QDRANT_URL")
        qdrant_api_key = os.getenv("QDRANT_API_KEY")
        
        if not qdrant_url or not qdrant_api_key:
            raise ValueError("QDRANT_URL and QDRANT_API_KEY must be set in your .env file")

        logging.info("Connecting to Qdrant Cloud...")
        self.client = QdrantClient(
            url=qdrant_url,
            api_key=qdrant_api_key
        )
        self.collection_name = "candidates"
        self._ensure_collection_exists()

    def _ensure_collection_exists(self):
        """Creates the collection if it doesn't exist, mapped to BGE-small dimensions."""
        if not self.client.collection_exists(self.collection_name):
            logging.info(f"Creating Qdrant Cloud collection: {self.collection_name}")
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=384, # bge-small dimension
                    distance=Distance.COSINE
                )
            )

    def _generate_deterministic_id(self, resume_text: str) -> str:
        """
        Creates a mathematically locked UUID based on the text of the resume.
        If the exact same resume text is processed twice, this will output 
        the exact same UUID, allowing us to catch duplicates.
        """
        # uuid5 requires a namespace and a string. We use the resume text.
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, resume_text))

    def candidate_exists(self, candidate_uuid: str) -> bool:
        """O(1) lookup to see if the candidate is already in the database."""
        try:
            results = self.client.retrieve(
                collection_name=self.collection_name,
                ids=[candidate_uuid]
            )
            # If results is not empty, the candidate exists
            return len(results) > 0
        except Exception as e:
            logging.warning(f"Error checking existence for {candidate_uuid}: {e}")
            return False

    def upsert_candidate(self, vector: list[float], payload: dict, resume_text: str) -> bool:
        """
        Checks for duplicates using deterministic hashing, then inserts the candidate into Qdrant.
        Returns True if inserted, False if skipped due to duplicate.
        """
        # 1. Generate deterministic UUID from the raw resume text
        candidate_uuid = self._generate_deterministic_id(resume_text)
        
        # 2. THE GUARD: Check for duplicates
        if self.candidate_exists(candidate_uuid):
            logging.info(f"Duplicate Caught! Candidate UUID {candidate_uuid} already exists. Skipping.")
            return False
            
        # 3. Add the UUID back to the payload for frontend referencing
        payload["candidate_id"] = candidate_uuid

        try:
            # 4. Upsert to Qdrant Cloud
            self.client.upsert(
                collection_name=self.collection_name,
                points=[
                    PointStruct(
                        id=candidate_uuid,
                        vector=vector,
                        payload=payload
                    )
                ]
            )
            logging.info(f"Successfully upserted candidate {candidate_uuid}")
            return True
            
        except Exception as e:
            logging.error(f"Qdrant Upsert failed for {candidate_uuid}: {e}")
            raise e