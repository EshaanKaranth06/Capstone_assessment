# AI Resume Intelligence - Quick Start (5 minutes)

## Prerequisites Checklist
- [ ] Python 3.9+ installed (`python --version`)
- [ ] HuggingFace account with API token
- [ ] Qdrant Cloud account (or local instance)
- [ ] Resume CSV file (or single resume text)

## Quick Setup

```bash
# 1. Navigate to backend
cd backend

# 2. Create and activate virtual environment
python -m venv ggenv
source ggenv/bin/activate  # or: ggenv\Scripts\activate on Windows

# 3. Install dependencies (takes ~2-3 minutes)
pip install -r requirements.txt

# 4. Create .env file
cp .env.example .env
# Edit .env and add your tokens:
#   HF_TOKEN=your_token
#   QDRANT_URL=your_url
#   QDRANT_API_KEY=your_key

# 5. Ingest resumes (takes 30-60 minutes for 1000+ resumes)
python app/scripts/ingest_kaggle.py

# 6. Start API server
uvicorn app.main:app --reload

# 7. Test the API
curl http://localhost:8000/health

# 8. Try a search (in new terminal)
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{
    "job_description": "Senior Python Developer with 5+ years AWS and FastAPI experience",
    "top_k": 5
  }'
```

## API URLs

- **Swagger UI**: http://localhost:8000/docs
- **Health Check**: http://localhost:8000/health
- **Search Endpoint**: POST http://localhost:8000/search

## Example Requests

### Request 1: Backend Developer
```json
{
  "job_description": "We are looking for a Senior Backend Developer with expertise in Python, PostgreSQL, and AWS. Minimum 5 years experience. Must have experience with FastAPI or Django.",
  "top_k": 5
}
```

### Request 2: Data Scientist
```json
{
  "job_description": "Data Scientist role focusing on machine learning model development. Required: Python, scikit-learn, TensorFlow. Experience with NLP preferred. 3+ years in production ML systems.",
  "top_k": 3
}
```

### Request 3: Full Stack Developer
```json
{
  "job_description": "Full Stack Developer needed. Frontend: React, TypeScript. Backend: Node.js or Python. Database: PostgreSQL or MongoDB. Must have Docker and CI/CD experience.",
  "top_k": 10
}
```

## Response Format

All responses follow this structure:

```json
{
  "status": "success",
  "performance_metrics": {
    "processing_time_ms": 2341,
    "candidates_processed_per_sec": 8.54,
    "total_retrieved": 20,
    "agents_evaluated": 5
  },
  "ranked_candidates": [
    {
      "candidate_id": "uuid-string",
      "technical_score": 87,
      "experience_score": 92,
      "explanation": "Bullet point explanation",
      "metadata": {
        "skills": ["Python", "AWS"],
        "experience_years": 5,
        "category": "Backend Developer",
        "education": "Bachelors",
        "rerank_score": 0.876
      }
    }
  ]
}
```

## Troubleshooting

| Issue | Solution |
|-------|----------|
| ImportError: No module named 'app' | Make sure virtual env is activated and you're in `/backend` directory |
| "No candidates found in database" | Run `python app/scripts/ingest_kaggle.py` first |
| Connection refused to Qdrant | Check QDRANT_URL and QDRANT_API_KEY in .env |
| Slow first request (~10s) | Models are loading. Subsequent requests will be ~2-5s |
| Out of memory errors | Your system needs more RAM or close other applications |

## Next Steps

1. **Integrate Frontend**: Connect your React/Vue app to the API
2. **Deploy**: Use Docker/Kubernetes for production
3. **Monitor**: Set up logging and performance tracking
4. **Optimize**: Implement caching and batch processing

For detailed setup instructions, see [SETUP.md](SETUP.md)
