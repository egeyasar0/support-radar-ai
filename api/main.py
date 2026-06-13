import os
import sys
from contextlib import asynccontextmanager
from typing import List, Dict, Any
from fastapi import FastAPI, HTTPException, status
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

# Ensure project root is in path for imports
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.analyzer import analyze_single_comment, load_model

# Global state to hold the loaded model and vectorizer
state: Dict[str, Any] = {
    "classifier": None,
    "model_loaded": False
}

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup logic: Load model once
    try:
        classifier = load_model()
        state["classifier"] = classifier
        state["model_loaded"] = True
        print("Model and vectorizer loaded successfully on startup.")
    except FileNotFoundError as e:
        raise RuntimeError(str(e))
        
    yield
    
    # Shutdown logic
    state["classifier"] = None
    state["model_loaded"] = False
    state.clear()


app = FastAPI(
    title="Support Radar AI API",
    description="E-ticaret satıcılarının müşteri yorumlarını analiz edip önceliklendiren entegre edilebilir API backend.",
    version="1.0.0",
    lifespan=lifespan
)

# Mount static files folder
static_dir = os.path.join(project_root, "api", "static")
if not os.path.exists(static_dir):
    os.makedirs(static_dir, exist_ok=True)

app.mount("/static", StaticFiles(directory=static_dir), name="static")

@app.get("/", response_class=HTMLResponse)
async def get_dashboard():
    dashboard_file = os.path.join(static_dir, "index.html")
    if not os.path.exists(dashboard_file):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Dashboard UI file (index.html) not found."
        )
    with open(dashboard_file, "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())


# --- Request Pydantic Schemas with Validators ---

class AnalyzeRequest(BaseModel):
    text: str = Field(..., description="Analiz edilecek müşteri yorumu metni")
    
    @field_validator("text")
    @classmethod
    def validate_text(cls, v: str) -> str:
        stripped = v.strip() if v else ""
        if not stripped:
            raise ValueError("Yorum metni boş olamaz.")
        if len(v) > 5000:
            raise ValueError("Yorum metni en fazla 5000 karakter olmalıdır.")
        return v

class BatchAnalyzeRequest(BaseModel):
    reviews: List[str] = Field(..., description="Toplu analiz edilecek müşteri yorumları listesi")
    
    @field_validator("reviews")
    @classmethod
    def validate_reviews(cls, v: List[str]) -> List[str]:
        if not v:
            raise ValueError("Yorum listesi boş olamaz.")
        if len(v) > 100:
            raise ValueError("Tek seferde en fazla 100 yorum analiz edilebilir.")
        for idx, rev in enumerate(v):
            stripped = rev.strip() if rev else ""
            if not stripped:
                raise ValueError(f"Yorum listesinin {idx}. elemanı boş veya geçersiz olamaz.")
        return v

# --- API Endpoints ---

@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "service_name": "Support Radar AI",
        "model_loaded": state["model_loaded"]
    }

@app.get("/model-info")
async def model_info():
    if not state["model_loaded"]:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded."
        )
    return {
        "model_type": "Logistic Regression",
        "vectorizer_type": "TF-IDF (unigram/bigram)",
        "classes": ["negative", "neutral", "positive"],
        "dataset_info": "9000 balanced samples (TRSAv1)",
        "metrics": {
            "accuracy": 0.7472,
            "macro_f1": 0.7470
        },
        "version": "1.0.0"
    }

@app.post("/analyze")
async def analyze_review(request: AnalyzeRequest):
    classifier = state.get("classifier")
    if not classifier:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded. Please train the model first."
        )
    try:
        result = analyze_single_comment(request.text, classifier)
        return result
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Analysis failed: {str(e)}"
        )

@app.post("/batch-analyze")
async def batch_analyze_reviews(request: BatchAnalyzeRequest):
    classifier = state.get("classifier")
    if not classifier:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded. Please train the model first."
        )
        
    results = []
    sentiment_counts = {"positive": 0, "neutral": 0, "negative": 0}
    priority_counts = {"düşük öncelik": 0, "orta öncelik": 0, "yüksek öncelik": 0, "kritik öncelik": 0}
    topic_counts: Dict[str, int] = {}
    
    try:
        for text in request.reviews:
            res = analyze_single_comment(text, classifier)
            results.append(res)
            
            # Count sentiment
            sent = res["sentiment"]
            sentiment_counts[sent] = sentiment_counts.get(sent, 0) + 1
            
            # Count priorities
            level = res["priority_level"]
            priority_counts[level] = priority_counts.get(level, 0) + 1
            
            # Count topics
            topic = res["primary_topic"]
            topic_counts[topic] = topic_counts.get(topic, 0) + 1
            
        total = len(request.reviews)
        
        # Calculate distribution percentages
        sentiment_dist = {
            k: {"count": v, "percentage": round((v / total) * 100, 2)}
            for k, v in sentiment_counts.items()
        }
        priority_dist = {
            k: {"count": v, "percentage": round((v / total) * 100, 2)}
            for k, v in priority_counts.items()
        }
        topic_dist = {
            k: {"count": v, "percentage": round((v / total) * 100, 2)}
            for k, v in topic_counts.items()
        }
        
        # Filter and sort top urgent reviews (urgency_score >= 60)
        urgent_reviews = [r for r in results if r["urgency_score"] >= 60]
        urgent_reviews_sorted = sorted(
            urgent_reviews,
            key=lambda x: x["urgency_score"],
            reverse=True
        )
        
        return {
            "total_count": total,
            "results": results,
            "sentiment_distribution": sentiment_dist,
            "priority_distribution": priority_dist,
            "topic_distribution": topic_dist,
            "top_urgent_reviews": urgent_reviews_sorted[:5]
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch analysis failed: {str(e)}"
        )
