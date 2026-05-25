import sys
import uuid
import logging
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from app.ai_pipeline.extractor import DynamicResumeExtractor
from app.ai_pipeline.condenser import ProfileCondenser
from app.ai_pipeline.embeddings import EmbeddingEngine
from app.database.qdrant_client import ResumeDatabase
from app.utils.candidate_name import UNKNOWN_CANDIDATE_NAME, extract_candidate_name

# ---------------------------
# Project root setup
# ---------------------------

SCRIPT_DIR = Path(__file__).resolve().parent  # backend/app/scripts
APP_DIR = SCRIPT_DIR.parent  # backend/app
BACKEND_DIR = APP_DIR.parent  # backend

# Add backend directory to path so we can import app modules
sys.path.insert(0, str(BACKEND_DIR))

DATA_PATH = APP_DIR / "data" / "Resume.csv"
ERROR_LOG = APP_DIR / "ingestion_errors.log"

logging.basicConfig(level=logging.INFO)

# ---------------------------
# Main ingestion
# ---------------------------

def run_local_ingestion():

    if not DATA_PATH.exists():
        print("❌ Resume CSV not found")
        print(f"Expected: {DATA_PATH}")
        return

    print(f"✓ Loading: {DATA_PATH}")

    try:
        df = pd.read_csv(DATA_PATH)
    except Exception as e:
        print(f"❌ CSV load failed: {e}")
        return

    print(f"✓ Loaded {len(df)} resumes")
    print("\nInitializing pipeline...")

    extractor = DynamicResumeExtractor()
    condenser = ProfileCondenser()
    embedder = EmbeddingEngine()
    db = ResumeDatabase()

    target_labels = [
        "Job Title",
        "Degree",
        "Programming Language",
        "Framework",
        "Database",
        "Cloud Platform"
    ]

    metrics = {
        "inserted": 0,
        "skipped": 0,
        "failed": 0
    }

    required_cols = ["Resume"]
    missing = [c for c in required_cols if c not in df.columns]

    if missing:
        raise ValueError(f"Missing CSV columns: {missing}")
    
    has_role = "Role" in df.columns
    if not has_role:
        print("⚠️  Warning: 'Role' column not found. Will not include role/category in payload.")

    print("\nStarting ingestion...\n")

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Processing"):

        raw_text = str(row["Resume"]).strip()

        if not raw_text:
            metrics["failed"] += 1
            continue

        # --- COMPUTE GUARD: THE PRE-CHECK ---
        # Generate the deterministic hash immediately to see if we already processed this exact text
        candidate_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, raw_text))
        
        if db.candidate_exists(candidate_id):
            metrics["skipped"] += 1
            continue  # Instantly skips to the next row without running AI models!
        # ------------------------------------

        candidate_name = UNKNOWN_CANDIDATE_NAME
        qdrant_id = "not_created"

        try:
            candidate_name = extract_candidate_name(raw_text)

            gliner_data = extractor.extract_entities(
                raw_text,
                target_labels
            )

            profile_payload = condenser.normalize_and_summarize(
                raw_text,
                gliner_data
            )

            profile_payload["candidate_name"] = candidate_name
            
            # Add Role to payload if available
            if has_role and pd.notna(row.get("Role")):
                profile_payload["primary_category"] = str(row["Role"]).strip()
            
            # Store optional metadata columns if they exist
            if "Decision" in df.columns and pd.notna(row.get("Decision")):
                profile_payload["decision"] = str(row["Decision"]).strip()
            
            if "Reason_for_decision" in df.columns and pd.notna(row.get("Reason_for_decision")):
                profile_payload["reason_for_decision"] = str(row["Reason_for_decision"]).strip()
            
            if "Job_Description" in df.columns and pd.notna(row.get("Job_Description")):
                profile_payload["job_description"] = str(row["Job_Description"]).strip()

            summary = profile_payload.get("dense_summary")

            if not summary:
                raise ValueError("dense_summary missing")

            vector = embedder.generate_vector(summary)

            # --- UPDATED UPSERT CALL ---
            # Now passing the raw_text so the database class can enforce the UUID
            inserted = db.upsert_candidate(
                vector=vector,
                payload=profile_payload,
                resume_text=raw_text
            )
            qdrant_id = profile_payload.get("candidate_id", qdrant_id)

            if inserted:
                metrics["inserted"] += 1
            else:
                metrics["skipped"] += 1

        except Exception as e:
            metrics["failed"] += 1

            with open(ERROR_LOG, "a", encoding="utf-8") as f:
                f.write(
                    f"Candidate={candidate_name}\n"
                    f"QdrantID={qdrant_id}\n"
                    f"ERROR={e}\n\n"
                )

    print("\n========== DONE ==========")
    print(f"✅ Inserted : {metrics['inserted']}")
    print(f"⏭️ Skipped : {metrics['skipped']}")
    print(f"❌ Failed   : {metrics['failed']}")

if __name__ == "__main__":
    run_local_ingestion()
