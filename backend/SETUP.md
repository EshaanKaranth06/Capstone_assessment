# AI Resume Intelligence - Complete Setup Guide

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                    AI Resume Pipeline                            │
├─────────────────────────────────────────────────────────────────┤
│                                                                   │
│  Job Description → Validation/Guardrails                         │
│        ↓                                                          │
│  DynamicLabelGenerator (extracts entity types from JD)           │
│        ↓                                                          │
│  [Ingest Resume Flow] ──────────────────────────────────────     │
│        ↓                                                       │   │
│  ResumeExtractor (GLiNER NER)  ←──────────────────────────────   │
│        ↓                                                          │
│  ProfileCondenser (LLM normalization + summarization)            │
│        ↓                                                          │
│  EmbeddingEngine (BGE embeddings + Cross-Encoder reranking)      │
│        ↓                                                          │
│  ResumeDatabase / Qdrant (Vector storage)                        │
│        ↓                                                          │
│  [Search Flow]                                                    │
│        ↓                                                          │
│  HiringIntelligenceJudge (Multi-agent scoring)                   │
│        ↓                                                          │
│  API Response (Ranked Candidates + Explanations)                 │
│                                                                   │
└─────────────────────────────────────────────────────────────────┘
```

## Prerequisites

### System Requirements
- Python 3.9+
- 16GB+ RAM (for embedding models)
- 10GB+ disk space (for model downloads)
- Internet connection (for HuggingFace API calls and model downloads)

### Required Accounts
1. **HuggingFace** (free)
   - Sign up: https://huggingface.co/
   - Get API token: https://huggingface.co/settings/tokens
   - Accept model licenses:
     - Qwen/Qwen2.5-7B-Instruct
     - BAAI/bge-large-en-v1.5
     - BAAI/bge-reranker-large
     - urchade/gliner_medium-v2.1

2. **Qdrant Vector Database**
   - Option A: Cloud (recommended for MVP)
     - Sign up: https://cloud.qdrant.io/
     - Create cluster and get API key
   - Option B: Local (for development)
     - Docker: `docker run -p 6333:6333 qdrant/qdrant`

### Data
- Resume CSV file: Place at `backend/app/data/Resume.csv`
- Expected columns: `ID`, `Resume_str`, `Category` (optional)

## Installation Steps

### 1. Clone and Setup Workspace
```bash
cd /path/to/Capstone_project/AI_Resume_Matcher_Project/backend

# Create Python virtual environment
python -m venv ggenv

# Activate virtual environment
# On Windows:
ggenv\Scripts\activate
# On macOS/Linux:
source ggenv/bin/activate
```

### 2. Install Dependencies
```bash
pip install --upgrade pip setuptools wheel

# Install project dependencies
pip install -r requirements.txt

# Verify installations
pip list | grep -E "fastapi|sentence-transformers|gliner|qdrant|smolagents"
```

### 3. Configure Environment Variables
```bash
# Copy the example file
cp .env.example .env

# Edit .env with your actual values
# Windows: notepad .env
# macOS/Linux: nano .env
```

**Required Variables:**
```
HF_TOKEN=your_huggingface_api_token
QDRANT_URL=your_qdrant_cloud_url
QDRANT_API_KEY=your_qdrant_api_key
```

### 4. Prepare Data
- Obtain your Resume CSV file (Kaggle dataset or custom)
- Place at: `app/data/Resume.csv`
- Ensure columns: `ID`, `Resume_str`, `Category`

### 5. Verify Setup
```bash
# Test imports
python -c "from app.ai_pipeline.embeddings import EmbeddingEngine; print('✓ Imports OK')"

# Check Qdrant connection
python -c "from app.database.qdrant_client import ResumeDatabase; db = ResumeDatabase(); print('✓ Qdrant OK')"

# Test HF models
python -c "from app.ai_pipeline.extractor import DynamicResumeExtractor; print('✓ GLiNER OK')"
```

## Data Ingestion

### Option 1: Ingest Resume CSV (Recommended for MVP)

```bash
# From backend directory
python app/scripts/ingest_kaggle.py
```

**What happens:**
1. Loads Resume CSV
2. Extracts entities using GLiNER
3. Normalizes and summarizes using LLM
4. Generates embeddings using BGE-large
5. Stores in Qdrant Cloud with metadata
6. Shows progress bar and metrics

**Output:**
- ✅ Inserted: N (new resumes added)
- ⏭️ Skipped: M (duplicates)
- ❌ Failed: K (errors - see ingestion_errors.log)

### Option 2: Ingest Single Resume (API)

```bash
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"resume_text": "John Doe, Senior Python Developer..."}'
```

### Troubleshooting Ingestion

**Issue: "QDRANT_URL or QDRANT_API_KEY not set"**
- Check .env file exists and has correct values
- Reload terminal after updating .env

**Issue: "GLiNER model not found"**
- First run downloads ~2GB of models
- Ensure stable internet connection
- Check disk space: `df -h`

**Issue: Slow ingestion**
- Normal for first run (model loading)
- Each resume: ~5-10 seconds
- 1000 resumes = 1-2 hours

**Issue: OOM (Out of Memory) errors**
- Reduce batch processing
- Run ingest script during low system load
- Check available RAM: `free -h` (Linux) or Task Manager (Windows)

## Running the API Server

### Start Development Server

```bash
# From backend directory
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

**Output:**
```
INFO:     Uvicorn running on http://0.0.0.0:8000
INFO:     Application startup complete
```

### Verify Server is Running

```bash
# Health check
curl http://localhost:8000/health

# Expected response:
# {"status":"healthy","version":"1.0.0"}
```

### API Endpoints

#### 1. Health Check
```
GET /health
Response: {"status": "healthy", "version": "1.0.0"}
```

#### 2. Search Candidates
```
POST /search
Content-Type: application/json

{
  "job_description": "Looking for a Senior Python Developer with 5+ years experience in FastAPI and AWS...",
  "top_k": 5
}
```

**Response:**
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
      "candidate_id": "uuid-123",
      "technical_score": 87,
      "experience_score": 92,
      "explanation": "• Strong Python and FastAPI experience\n• 6 years of AWS/Cloud work\n• Missing: Kubernetes experience",
      "metadata": {
        "skills": ["Python", "FastAPI", "AWS", "PostgreSQL"],
        "experience_years": 6,
        "category": "Backend Developer",
        "education": "Bachelors",
        "rerank_score": 0.876
      }
    }
  ]
}
```

#### 3. Ingest Resume (Single)
```
POST /ingest
Content-Type: application/json

{
  "resume_text": "Raw resume text here..."
}
```

## Testing

### Run Unit Tests
```bash
# Run DeepEval tests
pytest app/tests/test_rag.py -v

# Run with coverage
pytest app/tests/test_rag.py --cov=app --cov-report=html
```

### Manual Testing with curl

```bash
# Test 1: Basic search
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{
    "job_description": "Python developer with 3 years FastAPI experience",
    "top_k": 3
  }'

# Test 2: Edge cases
# Too short JD (should fail)
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{
    "job_description": "Python dev",
    "top_k": 5
  }'

# Invalid top_k (should fail)
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{
    "job_description": "Senior Python Developer with AWS experience",
    "top_k": 1000
  }'
```

### Performance Benchmarking

```bash
# Time a search query
time curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{
    "job_description": "Senior Backend Engineer with Python, AWS, Docker, Kubernetes",
    "top_k": 5
  }'

# Expected: 1-5 seconds for end-to-end
```

## Production Deployment

### Environment Setup

```bash
# Set production environment
export ENVIRONMENT=production

# Use production-grade ASGI server
pip install gunicorn

# Run with gunicorn
gunicorn -w 4 -b 0.0.0.0:8000 app.main:app
```

### Docker Deployment

```dockerfile
FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc python3-dev

# Copy code
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app/ ./app/
COPY .env .

# Run server
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

```bash
# Build and run
docker build -t resume-api .
docker run -p 8000:8000 --env-file .env resume-api
```

### Monitoring

```bash
# Check API logs
tail -f logs/api.log

# Monitor performance
curl http://localhost:8000/metrics

# Database stats
# In Qdrant cloud dashboard: https://cloud.qdrant.io/
```

## Troubleshooting

### Common Issues

**1. "ModuleNotFoundError: No module named 'app'"**
- Ensure you're running from backend directory
- Check PYTHONPATH: `export PYTHONPATH=/path/to/backend:$PYTHONPATH`

**2. "Connection refused" to Qdrant**
- Verify QDRANT_URL and QDRANT_API_KEY in .env
- Test connection: `curl $QDRANT_URL/health`
- Check Qdrant cloud dashboard status

**3. "No candidates found" on /search**
- Run ingestion: `python app/scripts/ingest_kaggle.py`
- Check Qdrant has data: Access cloud dashboard

**4. Slow response times**
- First run: Models loading (normal, ~10s)
- Subsequent runs: Should be <5s
- Check Qdrant latency in cloud dashboard
- Ensure minimum 16GB RAM available

**5. Out of memory errors**
- Reduce concurrent requests
- Restart server: `pkill -f uvicorn`
- Check system resources: `top` or Task Manager

## Next Steps

1. **Frontend Integration**
   - Connect to React/Vue frontend on localhost:3000
   - Update CORS origins as needed

2. **Advanced Features**
   - Implement token optimization for large batches
   - Add cross-encoder ensemble reranking
   - Deploy DeepEval evaluation hooks

3. **Scaling**
   - Multi-worker deployment with load balancing
   - Cache frequently searched JDs
   - Batch processing for large candidate pools

4. **Monitoring**
   - Add Prometheus/Grafana metrics
   - Set up alerts for API latency
   - Track model performance over time

## Support & Documentation

- **API Docs**: http://localhost:8000/docs (Swagger UI)
- **Alternative Docs**: http://localhost:8000/redoc
- **HuggingFace Models**: https://huggingface.co/BAAI, https://huggingface.co/Qwen
- **Qdrant Docs**: https://qdrant.tech/documentation/
- **GLiNER Docs**: https://github.com/urchade/GLiNER
