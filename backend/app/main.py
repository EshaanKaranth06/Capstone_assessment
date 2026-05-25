import time
import logging
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from app.models.schemas import JobSearchRequest, JobSearchResponse, RankedCandidate, InputGuardrails
from app.ai_pipeline.embeddings import EmbeddingEngine
from app.ai_pipeline.agents import HiringIntelligenceJudge
from app.database.qdrant_client import ResumeDatabase
from app.utils.candidate_name import UNKNOWN_CANDIDATE_NAME, extract_candidate_name

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = FastAPI(title="AI Resume Intelligence API")

# Setup CORS so your separate frontend can talk to this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize engines at startup
@app.on_event("startup")
async def startup_event():
    """Initialize AI models and database connections on server startup."""
    try:
        logger.info("🚀 Initializing AI models and Database connection...")
        global embedder, db, judge
        
        embedder = EmbeddingEngine()
        logger.info("✓ EmbeddingEngine initialized")
        
        db = ResumeDatabase()
        logger.info("✓ ResumeDatabase connected to Qdrant")
        
        judge = HiringIntelligenceJudge()
        logger.info("✓ HiringIntelligenceJudge initialized")
        
        logger.info("✅ All components initialized successfully")
    except Exception as e:
        logger.error(f"❌ Startup failed: {e}")
        raise e

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "version": "1.0.0"}

@app.post("/search", response_model=JobSearchResponse)
async def search_candidates(request: JobSearchRequest):
    """
    Main endpoint: Search and rank candidates based on job description.
    """
    start_time = time.time()
    
    # By the time this line runs, Pydantic has ALREADY validated the length, 
    # sanitized the string, and ensured top_k is within limits!
    jd_text = request.job_description
    
    try:
        logger.info("📋 Input validation passed (handled automatically by Pydantic).")
        
        # 1. BIAS DETECTION (Soft Guardrails - logging only)
        InputGuardrails.detect_bias_keywords(jd_text)
        
        # 2. VECTORIZE THE JOB DESCRIPTION
        logger.info(f"🔍 Generating query vector from JD ({len(jd_text.split())} words)...")
        query_vector = embedder.generate_vector(jd_text)
        logger.info(f"✓ Query vector generated (dims: {len(query_vector)})")
        
        # 3. SEMANTIC RETRIEVAL (Qdrant)
        logger.info("📚 Retrieving top 20 candidates from Qdrant...")
        search_response = db.client.query_points(
            collection_name=db.collection_name,
            query=query_vector,
            limit=20,
            with_payload=True,
        )
        raw_points = search_response.points  # list[ScoredPoint]

        if not raw_points:
            logger.warning("No candidates found in database")
            raise HTTPException(status_code=404, detail="No candidates found in database.")

        logger.info(f"✓ Retrieved {len(raw_points)} candidates")

        # Convert Qdrant ScoredPoint objects into standard dictionaries
        search_results = [
            {"id": p.id, "payload": p.payload, "qdrant_score": p.score}
            for p in raw_points
        ]
                
        # 4. CROSS-ENCODER RERANKING
        logger.info("🔄 Reranking using cross-encoder...")
        reranked = embedder.rerank_candidates(jd_text, search_results)
        logger.info("✓ Reranking complete")
        
        # 5. TAKE TOP-K CANDIDATES
        top_candidates = reranked[:request.top_k]
        logger.info(f"📊 Selected top {len(top_candidates)} candidates for evaluation")
        
        # 6. MULTI-AGENT EVALUATION PIPELINE
        logger.info("🤖 Running multi-agent evaluation pipeline...")
        final_results = []
        
        for idx, candidate_dict in enumerate(top_candidates, 1):
            try:
                profile = candidate_dict.get("payload", {})
                
                # Use HiringIntelligenceJudge for scoring and explanation
                evaluation = judge.judge_candidate(jd_text, profile)
                
                scores = evaluation.get("scores", {})
                explanation = evaluation.get("explanation", "")
                
                # Safely extract numeric scores
                technical_score = int(scores.get("technical_score", 0)) if isinstance(scores.get("technical_score"), (int, float)) else 0
                experience_score = int(scores.get("experience_score", 0)) if isinstance(scores.get("experience_score"), (int, float)) else 0
                
                # Clamp scores to 0-100
                technical_score = max(0, min(100, technical_score))
                experience_score = max(0, min(100, experience_score))
                candidate_name = profile.get("candidate_name", UNKNOWN_CANDIDATE_NAME)
                
                ranked_candidate = RankedCandidate(
                    candidate_id=profile.get("original_id", profile.get("candidate_id", f"unknown_{idx}")),
                    candidate_name=candidate_name,
                    technical_score=technical_score,
                    experience_score=experience_score,
                    explanation=explanation,
                    metadata={
                        "skills": profile.get("normalized_skills", []),
                        "experience_years": profile.get("total_years_experience", 0),
                        "category": profile.get("primary_category", "Unknown"),
                        "education": profile.get("highest_education", "Unknown"),
                        "rerank_score": candidate_dict.get("rerank_score", 0),
                        "qdrant_id": profile.get("candidate_id"),  # Store UUID for reference
                        "candidate_name": candidate_name
                    }
                )
                
                final_results.append(ranked_candidate)
                logger.info(f"  ✓ Evaluated candidate {idx}/{len(top_candidates)}")
                
            except Exception as e:
                logger.error(f"  ❌ Failed to evaluate candidate: {e}")
                continue
        
        # 7. CALCULATE PERFORMANCE METRICS
        process_time_ms = round((time.time() - start_time) * 1000)
        candidates_per_sec = round(len(search_results) / (process_time_ms / 1000), 2) if process_time_ms > 0 else 0
        
        logger.info(f"✅ Search complete in {process_time_ms}ms")
        logger.info(f"📈 Performance: {candidates_per_sec} candidates/sec")
        
        return JobSearchResponse(
            status="success",
            performance_metrics={
                "processing_time_ms": process_time_ms,
                "candidates_processed_per_sec": candidates_per_sec,
                "total_retrieved": len(search_results),
                "agents_evaluated": len(final_results)
            },
            ranked_candidates=final_results
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Unexpected error in search_candidates: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@app.post("/ingest")
async def ingest_resume(resume_text: str):
    """
    Ingestion endpoint: Process a single resume and add to database.
    """
    try:
        logger.info("📥 Ingesting resume...")
        
        from app.ai_pipeline.extractor import DynamicResumeExtractor
        from app.ai_pipeline.condenser import ProfileCondenser
        
        labels = ["Job Title", "Degree", "Programming Language", "Framework", "Database", "Cloud Platform"]
        
        extractor = DynamicResumeExtractor()
        condenser = ProfileCondenser()
        
        gliner_data = extractor.extract_entities(resume_text, labels)
        profile_payload = condenser.normalize_and_summarize(resume_text, gliner_data)
        profile_payload["candidate_name"] = extract_candidate_name(resume_text)
        
        vector = embedder.generate_vector(profile_payload["dense_summary"])
        
        # --- THE FIX IS HERE ---
        # Passing the raw resume_text so Qdrant can mathematically hash it!
        was_inserted = db.upsert_candidate(
            vector=vector, 
            payload=profile_payload,
            resume_text=resume_text
        )
        
        logger.info("✅ Resume ingested successfully" if was_inserted else "⏭️ Resume already exists")
        
        return {
            "status": "success" if was_inserted else "duplicate",
            "csv_id": profile_payload.get("original_id"),
            "qdrant_id": profile_payload.get("candidate_id"),
            "candidate_name": profile_payload.get("candidate_name"),
            "message": "Resume processed and added to database" if was_inserted else "Resume already in database"
        }
        
    except Exception as e:
        logger.error(f"❌ Ingestion failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)