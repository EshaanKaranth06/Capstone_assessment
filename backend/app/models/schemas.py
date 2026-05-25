import logging
from typing import Tuple, List, Dict, Any
from pydantic import BaseModel, Field, field_validator

class InputGuardrails:
    """
    Validates and sanitizes inputs to prevent misuse and ensure quality.
    Implements soft guardrails (warnings) and hard guardrails (rejections).
    """
    
    # Configuration
    MIN_JD_LENGTH = 20  # words
    MAX_JD_LENGTH = 5000  # words
    MIN_JD_SENTENCES = 1
    MAX_TOP_K = 100
    MIN_TOP_K = 1
    
    @staticmethod
    def validate_job_description(job_description: str) -> Tuple[bool, str]:
        """
        Validates a job description for minimum quality.
        Returns (is_valid, error_message)
        """
        if not job_description or not isinstance(job_description, str):
            return False, "Job description must be a non-empty string"
        
        job_description = job_description.strip()
        
        # Length check
        word_count = len(job_description.split())
        if word_count < InputGuardrails.MIN_JD_LENGTH:
            return False, f"Job description too short. Minimum {InputGuardrails.MIN_JD_LENGTH} words required, got {word_count}."
        
        if word_count > InputGuardrails.MAX_JD_LENGTH:
            return False, f"Job description too long. Maximum {InputGuardrails.MAX_JD_LENGTH} words allowed, got {word_count}."
        
        # Sentence count check (at least 1 sentence for meaningful context)
        sentence_count = len([s for s in job_description.split('.') if s.strip()])
        if sentence_count < InputGuardrails.MIN_JD_SENTENCES:
            return False, f"Job description must contain at least {InputGuardrails.MIN_JD_SENTENCES} sentences for adequate technical context."
        
        logging.info(f"✓ JD validated: {word_count} words, {sentence_count} sentences")
        return True, ""
    
    @staticmethod
    def validate_top_k(top_k: int) -> Tuple[bool, str]:
        """
        Validates the top_k parameter for candidate retrieval.
        Returns (is_valid, error_message)
        """
        if not isinstance(top_k, int):
            return False, "top_k must be an integer"
        
        if top_k < InputGuardrails.MIN_TOP_K:
            return False, f"top_k must be at least {InputGuardrails.MIN_TOP_K}"
        
        if top_k > InputGuardrails.MAX_TOP_K:
            return False, f"top_k cannot exceed {InputGuardrails.MAX_TOP_K}"
        
        return True, ""
    
    @staticmethod
    def sanitize_job_description(job_description: str) -> str:
        """
        Cleans up job description text (removes extra whitespace, etc).
        """
        if not job_description:
            return ""
        
        # Remove extra whitespace and normalize
        text = " ".join(job_description.split())
        return text.strip()
    
    @staticmethod
    def detect_bias_keywords(job_description: str) -> list[str]:
        """
        Soft guardrail: Detects potentially biased language in JD.
        Returns list of flagged keywords (warning only, does not reject).
        """
        bias_keywords = [
            "young", "energetic", "digital native", "native speaker",
            "recent graduate", "startup mentality", "coding rockstar",
            "ninja", "guru", "guy", "girl"
        ]
        
        jd_lower = job_description.lower()
        flagged = [keyword for keyword in bias_keywords if keyword in jd_lower]
        
        if flagged:
            logging.warning(f"⚠️ Potentially biased language detected: {flagged}")
        
        return flagged
    
    @staticmethod
    def detect_discriminatory_language(job_description: str) -> list[str]:
        """
        Hard guardrail: Detects clearly discriminatory language (should reject).
        Returns list of detected terms.
        """
        discriminatory_terms = [
            "must be", "must have", "no", "only", "excluding", "except"
        ]
        
        jd_lower = job_description.lower()
        flagged = []
        for term in discriminatory_terms:
            if term in jd_lower:
                flagged.append(term)
        
        return flagged

# --- Pydantic Data Models ---

class JobSearchRequest(BaseModel):
    job_description: str = Field(
        ..., 
        description="The natural language job description entered by the recruiter."
    )
    top_k: int = Field(5, description="Number of top candidates to evaluate.")

    @field_validator('job_description')
    @classmethod
    def validate_jd(cls, v: str) -> str:
        # 1. Sanitize the string first
        clean_v = InputGuardrails.sanitize_job_description(v)
        
        # 2. Run the strict guardrail checks
        is_valid, error_msg = InputGuardrails.validate_job_description(clean_v)
        if not is_valid:
            # Pydantic catches ValueError and returns a 400 Bad Request to the client
            raise ValueError(error_msg)
            
        return clean_v

    @field_validator('top_k')
    @classmethod
    def validate_k(cls, v: int) -> int:
        is_valid, error_msg = InputGuardrails.validate_top_k(v)
        if not is_valid:
            raise ValueError(error_msg)
        return v

class RankedCandidate(BaseModel):
    candidate_id: str
    candidate_name: str
    technical_score: int
    experience_score: int
    explanation: str
    metadata: Dict[str, Any]

class JobSearchResponse(BaseModel):
    status: str
    performance_metrics: Dict[str, Any]
    ranked_candidates: List[RankedCandidate]
