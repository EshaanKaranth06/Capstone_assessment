🧠 AI Resume Intelligence Pipeline

An Advanced RAG (Retrieval-Augmented Generation) and Multi-Agent system that automates the technical evaluation of resumes against natural language job descriptions.

This system moves beyond basic keyword matching by utilizing a 3-stage funnel: dense vector semantic search, deep cross-encoder reranking, and a stateful LangGraph multi-agent evaluation pipeline.

🏗️ Architecture & Multi-Stage Agent Pipeline

This project implements a complete, modular pipeline to fulfill the multi-stage hiring agent requirement:

Resume Parsing & Skill Agent (Ingestion Phase): Utilizes GLiNER (a zero-shot local NER model) to dynamically extract entities (Skills, Frameworks, Cloud Platforms) and a local LLM to condense raw resumes into normalized JSON profiles.

Semantic Retrieval (Qdrant): Converts the Job Description into a 1024-dimensional vector using BAAI/bge-large-en-v1.5 and performs a fast, broad-net retrieval of the top 20 candidates.

Skill Matching Agent (Cross-Encoder): Uses BAAI/bge-reranker-large to mathematically analyze cross-attention between the Job Description and the retrieved resumes, reranking them with extreme precision to find the Top 5.

Experience & Technical Evaluation Agents (LangGraph): A stateful Directed Acyclic Graph (DAG) built with LangChain/LangGraph.

Node 1 (Scorer): Acts as a strict technical evaluator, assigning quantitative 0-100 scores for Technical Match and Experience.

Node 2 (Culture/Summary): Acts as a senior recruiter, synthesizing the scores and profile data to generate a human-readable, 3-bullet-point justification of the candidate's fit.

⚙️ Project Setup & Installation

Prerequisites

Python 3.9+

Qdrant Cloud Account (Free Tier)

Hugging Face API Token (Free Tier)

1. Environment Configuration

Create a .env file in the backend/ directory:

HF_TOKEN="your_huggingface_api_key_here"
QDRANT_URL="your_qdrant_cluster_url_here"
QDRANT_API_KEY="your_qdrant_api_key_here"


2. Backend Setup

Navigate to the backend directory and install the required machine learning and API libraries:

cd backend
pip install -r requirements.txt


3. Frontend Setup

Navigate to the frontend directory and install the UI dependencies:

cd frontend
pip install streamlit requests


📥 Resume Ingestion and Indexing Process

Before searching, the system must ingest the raw Kaggle CSV dataset into the Qdrant Vector Database.

To run the ingestion script:

cd backend
python scripts/ingest_kaggle.py


How it works:

Duplicate Guard: Checks Qdrant to ensure the candidate UUID hasn't already been processed.

Extraction: Passes the raw resume string through DynamicResumeExtractor (GLiNER) to pull out specific technical entities.

Condensation: Passes the entities and raw text to ProfileCondenser (Qwen 2.5 7B) to create a clean, dense paragraph summary and normalize the skills list.

Vectorization: Embeds the dense summary using the local BGE embedding model.

Upsertion: Uploads the vector and the structured payload metadata to Qdrant Cloud.

🚀 Running the Application

You must run the backend API and the frontend UI simultaneously in two separate terminal windows.

Terminal 1: Start the FastAPI Backend

cd backend
python app/main.py
# Server runs on http://localhost:8000


Terminal 2: Start the Streamlit Frontend

cd frontend
streamlit run app.py
# UI opens at http://localhost:8501


🔍 Example Query & Output

Example Job Description Query

Enter the following into the Bauhaus Streamlit UI (or via curl to the /search endpoint):

"We are looking for someone who mainly works on the backend of web applications and has experience building services that connect multiple systems. Familiarity with modern deployment environments like Docker and Kubernetes would be highly helpful. Minimum 3 years experience."

Example Ranked Candidate Output (JSON Payload)

The API returns a strictly typed JSON response containing performance metrics and ranked candidate explanations.

{
  "status": "success",
  "performance_metrics": {
    "processing_time_ms": 11692,
    "candidates_processed_per_sec": 1.71,
    "total_retrieved": 20,
    "agents_evaluated": 5
  },
  "ranked_candidates": [
    {
      "candidate_id": "47f6eeb3-fa02-41b9-a0b8-c01c35ff4bab",
      "candidate_name": "Allison Thompson",
      "technical_score": 80,
      "experience_score": 95,
      "explanation": "- **Technical Skills Match:** Allison has strong technical skills in JavaScript, React, Express, and Node.js, which align perfectly with the backend service requirements.\n- **DevOps Experience:** Her proficiency in Docker and Kubernetes indicates she can handle the modern deployment environments explicitly requested in the JD.\n- **Extensive Experience:** With over 5 years of experience in full-stack development, Allison exceeds the minimum 3-year requirement.",
      "metadata": {
        "skills": ["JavaScript", "Express", "Node.js", "Docker", "Kubernetes"],
        "experience_years": 5,
        "category": "Full Stack Developer",
        "rerank_score": -2.8898
      }
    }
  ]
}


Designed with a constructivist Bauhaus UI to ensure performance metrics and candidate evaluations are delivered with maximum visual clarity.