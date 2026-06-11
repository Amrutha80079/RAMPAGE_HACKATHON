import os
import time
import json
import hashlib
from pathlib import Path

import numpy as np
import joblib
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

# Get the project root directory (parent of app/)
BASE_DIR = Path(__file__).resolve().parent.parent
PUBLIC_DIR = BASE_DIR / "public"

TEAM_MODEL_PATH = os.getenv("TEAM_MODEL", "artifacts/team_logreg_noleak.joblib")
PRIORITY_MODEL_PATH = os.getenv("PRIORITY_MODEL", "artifacts/priority_logreg_noleak.joblib")
TEAM_THRESHOLD = float(os.getenv("TEAM_THRESHOLD", "0.28"))
LOG_PATH = os.getenv("PRED_LOG_PATH", "logs/predictions.jsonl")

team_model = joblib.load(TEAM_MODEL_PATH)
priority_model = joblib.load(PRIORITY_MODEL_PATH)

app = FastAPI(title="Support-Triage-AI", version="1.0")

# CORS: allow Vercel (set VERCEL_ORIGIN later) or allow all for demo
vercel_origin = os.getenv("VERCEL_ORIGIN")  # example: https://support-triage-ai.vercel.app
allow_origins = [vercel_origin] if vercel_origin else ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class TicketIn(BaseModel):
    text: str = Field(..., min_length=1)


class TicketOut(BaseModel):
    team: str
    priority: str
    team_confidence: float
    priority_confidence: float
    confidence_used: float
    threshold_used: float
    decision: str
    latency_ms: float


def short_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


# Serve static files (CSS, JS) from public/static
app.mount("/static", StaticFiles(directory=PUBLIC_DIR / "static"), name="static")


@app.get("/")
def read_root():
    """Serve the landing page."""
    return FileResponse(PUBLIC_DIR / "index.html")


@app.get("/home")
def read_home():
    """Serve the main dashboard page."""
    return FileResponse(PUBLIC_DIR / "home.html")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "team_model": TEAM_MODEL_PATH,
        "priority_model": PRIORITY_MODEL_PATH,
        "team_threshold": TEAM_THRESHOLD,
    }


@app.post("/predict", response_model=TicketOut)
def predict(ticket: TicketIn):
    t0 = time.perf_counter()
    text = ticket.text.strip()
    X = [text]

    team_proba = team_model.predict_proba(X)[0]
    team_idx = int(np.argmax(team_proba))
    team_label = str(team_model.classes_[team_idx])
    team_conf = float(team_proba[team_idx])

    pri_proba = priority_model.predict_proba(X)[0]
    pri_idx = int(np.argmax(pri_proba))
    pri_label = str(priority_model.classes_[pri_idx])
    pri_conf = float(pri_proba[pri_idx])

    decision = "AUTO_ROUTE" if team_conf >= TEAM_THRESHOLD else "MANUAL_TRIAGE"
    latency_ms = float((time.perf_counter() - t0) * 1000.0)

    # Optional logging (safe: creates logs/ folder)
    log_dir = os.path.dirname(LOG_PATH)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps({
            "ticket_hash": short_hash(text),
            "team": team_label,
            "priority": pri_label,
            "team_confidence": team_conf,
            "priority_confidence": pri_conf,
            "confidence_used": team_conf,
            "threshold_used": TEAM_THRESHOLD,
            "decision": decision,
            "latency_ms": latency_ms,
        }) + "\n")

    return TicketOut(
        team=team_label,
        priority=pri_label,
        team_confidence=team_conf,
        priority_confidence=pri_conf,
        confidence_used=team_conf,
        threshold_used=TEAM_THRESHOLD,
        decision=decision,
        latency_ms=latency_ms,
    )
