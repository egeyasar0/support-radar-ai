import os
import pickle
import pandas as pd
from typing import List, Tuple, Dict, Any, Union
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

from src.text_preprocessing import preprocess_turkish_text

LABEL_MAP: Dict[Union[int, str], str] = {
    0: "negative",
    1: "neutral",
    2: "positive",
    "0": "negative",
    "1": "neutral",
    "2": "positive",
    "negative": "negative",
    "neutral": "neutral",
    "positive": "positive",
    "olumsuz": "negative",
    "notr": "neutral",
    "nötr": "neutral",
    "olumlu": "positive"
}

def standardize_label(val: Any) -> str:
    """
    Standardizes label values to one of 'negative', 'neutral', or 'positive'.
    """
    if isinstance(val, str):
        val = val.lower().strip()
    return LABEL_MAP.get(val, "neutral")

class SentimentClassifier:
    def __init__(self, max_features: int = 15000):
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=max_features,
            sublinear_tf=True
        )
        self.model = LogisticRegression(
            C=1.0,
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        )
        self.classes_ = ["negative", "neutral", "positive"]

    def fit(self, texts: List[str], labels: List[Any]) -> 'SentimentClassifier':
        """
        Preprocesses text and fits the TF-IDF Vectorizer and Logistic Regression model.
        """
        # Preprocess text and standardize labels
        cleaned_texts = [preprocess_turkish_text(t) for t in texts]
        standard_labels = [standardize_label(l) for l in labels]
        
        # Fit vectorizer
        X = self.vectorizer.fit_transform(cleaned_texts)
        
        # Fit model
        self.model.fit(X, standard_labels)
        return self

    def predict(self, texts: List[str]) -> List[str]:
        """
        Predicts sentiment labels ('negative', 'neutral', 'positive') for a list of texts.
        """
        cleaned_texts = [preprocess_turkish_text(t) for t in texts]
        X = self.vectorizer.transform(cleaned_texts)
        return list(self.model.predict(X))

    def predict_with_confidence(self, texts: List[str]) -> List[Tuple[str, float]]:
        """
        Predicts sentiment labels and returns them along with their confidence/probability.
        """
        cleaned_texts = [preprocess_turkish_text(t) for t in texts]
        X = self.vectorizer.transform(cleaned_texts)
        
        preds = self.model.predict(X)
        probs = self.model.predict_proba(X)
        
        results = []
        for i, pred in enumerate(preds):
            # Find index of predicted class
            pred_idx = list(self.model.classes_).index(pred)
            confidence = float(probs[i][pred_idx])
            results.append((pred, confidence))
            
        return results

    def evaluate(self, texts: List[str], labels: List[Any]) -> Dict[str, Any]:
        """
        Evaluates the model on test data and returns metrics.
        """
        cleaned_texts = [preprocess_turkish_text(t) for t in texts]
        standard_labels = [standardize_label(l) for l in labels]
        
        X = self.vectorizer.transform(cleaned_texts)
        preds = self.model.predict(X)
        
        report = classification_report(
            standard_labels, preds, output_dict=True, zero_division=0
        )
        acc = accuracy_score(standard_labels, preds)
        cm = confusion_matrix(standard_labels, preds, labels=self.classes_)
        
        return {
            "accuracy": acc,
            "classification_report": report,
            "confusion_matrix": cm.tolist()
        }

    def save(self, model_dir: str = "models") -> None:
        """
        Saves the vectorizer and model to a specified directory.
        """
        os.makedirs(model_dir, exist_ok=True)
        model_path = os.path.join(model_dir, "sentiment_model.pkl")
        vectorizer_path = os.path.join(model_dir, "vectorizer.pkl")
        
        with open(model_path, "wb") as f:
            pickle.dump(self.model, f)
            
        with open(vectorizer_path, "wb") as f:
            pickle.dump(self.vectorizer, f)
            
        print(f"Model and vectorizer saved to '{model_dir}' successfully.")

    def load(self, model_dir: str = "models") -> 'SentimentClassifier':
        """
        Loads the vectorizer and model from a specified directory.
        """
        model_path = os.path.join(model_dir, "sentiment_model.pkl")
        vectorizer_path = os.path.join(model_dir, "vectorizer.pkl")
        
        if not os.path.exists(model_path) or not os.path.exists(vectorizer_path):
            raise FileNotFoundError(f"Model or Vectorizer not found in {model_dir}")
            
        with open(model_path, "rb") as f:
            self.model = pickle.load(f)
            
        with open(vectorizer_path, "rb") as f:
            self.vectorizer = pickle.load(f)
            
        return self
