import os
from typing import Dict, Any
from src.sentiment_model import SentimentClassifier
from src.topic_classifier import classify_topics
from src.urgency_scorer import calculate_urgency
from src.response_generator import generate_draft_response

def load_model(model_dir: str = "models") -> SentimentClassifier:
    """
    Loads the sentiment classifier from the specified directory.
    Raises FileNotFoundError with a clear message if model files do not exist.
    """
    model_path = os.path.join(model_dir, "sentiment_model.pkl")
    vectorizer_path = os.path.join(model_dir, "vectorizer.pkl")
    
    if not os.path.exists(model_path) or not os.path.exists(vectorizer_path):
        raise FileNotFoundError("Önce python run_local_csv_demo.py çalıştırarak modeli eğitin.")
        
    classifier = SentimentClassifier()
    classifier.load(model_dir)
    return classifier

def analyze_single_comment(text: str, classifier: SentimentClassifier) -> Dict[str, Any]:
    """
    Consolidates preprocessing, sentiment analysis, topic classification, 
    urgency scoring, and draft response generation into a unified workflow.
    
    Args:
        text (str): Input customer review.
        classifier (SentimentClassifier): Loaded sentiment classifier.
        
    Returns:
        Dict[str, Any]: Formatted analysis result dictionary matching the JSON specs.
    """
    # 1. Predict Sentiment & Confidence
    pred_res = classifier.predict_with_confidence([text])[0]
    sentiment, confidence = pred_res[0], pred_res[1]
    
    # 2. Topic Classification
    topic_res = classify_topics(text)
    
    # 3. Urgency Scoring
    score, level, _ = calculate_urgency(text, sentiment, topic_res["matched_topics"])
    
    # 4. Draft Response
    draft = generate_draft_response(sentiment, topic_res["primary_topic"])
    
    return {
        "input_text": text,
        "sentiment": sentiment,
        "confidence": round(confidence, 4),
        "primary_topic": topic_res["primary_topic"],
        "matched_topics": topic_res["matched_topics"],
        "urgency_score": score,
        "priority_level": level,
        "draft_response": draft
    }

