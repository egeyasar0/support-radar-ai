import os
import sys
import pandas as pd
from sklearn.model_selection import train_test_split

# Reconfigure stdout/stderr to replace unencodable characters in the console
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(errors="replace")

from src.data_loader import detect_columns, load_sample_reviews
from src.text_preprocessing import preprocess_turkish_text
from src.sentiment_model import SentimentClassifier, standardize_label
from src.topic_classifier import classify_topics
from src.urgency_scorer import calculate_urgency
from src.response_generator import generate_draft_response
from src.report_generator import generate_markdown_report

def detect_best_encoding(csv_path: str) -> str:
    """
    Scans the CSV with different encodings, counts mojibake characters,
    and returns the encoding that minimizes corruption while preserving Turkish characters.
    """
    encodings = ["utf-8", "utf-8-sig", "cp1254", "iso-8859-9", "latin1"]
    mojibake_chars = ["Ã", "Ä", "Å", ""]
    turkish_chars = ["ç", "ğ", "ı", "ö", "ş", "ü", "Ç", "Ğ", "İ", "Ö", "Ş", "Ü"]
    
    best_enc = "utf-8"
    min_mojibake = float("inf")
    max_turkish = -1
    
    print("Scanning CSV encodings for Mojibake...")
    for enc in encodings:
        try:
            df = pd.read_csv(csv_path, encoding=enc, nrows=1000)
            
            # Simple column detection for scanning
            text_candidates = ["review", "text", "comment", "yorum", "metin"]
            text_col = None
            for col in df.columns:
                if col.lower() in text_candidates:
                    text_col = col
                    break
            if not text_col:
                text_col = df.columns[0]
                
            texts = df[text_col].dropna().astype(str).tolist()
            
            mojibake_count = 0
            turkish_count = 0
            for text in texts:
                for char in mojibake_chars:
                    mojibake_count += text.count(char)
                for char in turkish_chars:
                    turkish_count += text.count(char)
                    
            print(f"-> Encoding '{enc}': mojibake_count={mojibake_count}, turkish_count={turkish_count}")
            
            if mojibake_count < min_mojibake:
                min_mojibake = mojibake_count
                max_turkish = turkish_count
                best_enc = enc
            elif mojibake_count == min_mojibake:
                if turkish_count > max_turkish:
                    max_turkish = turkish_count
                    best_enc = enc
        except Exception as e:
            print(f"-> Encoding '{enc}': Failed to read ({e})")
            
    print(f"Selected best encoding: {best_enc} with {min_mojibake} mojibake and {max_turkish} Turkish characters.")
    return best_enc

def run_local_csv_demo():
    print("=== STEP 1: LOADING LOCAL CSV DATASET ===")
    csv_path = "data/raw/TRSAv1.csv"
    
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Local CSV dataset not found at: {csv_path}")
        
    # Automatically detect the best encoding
    encoding = detect_best_encoding(csv_path)
    
    print(f"Reading dataset from: {csv_path} with encoding: {encoding}")
    df_raw = pd.read_csv(csv_path, encoding=encoding)
    
    # Report column names and first 5 rows
    column_names = df_raw.columns.tolist()
    print(f"Columns in CSV: {column_names}")
    print("\nFirst 5 rows of the raw dataset:")
    print(df_raw.head())
    
    # Robustly detect columns
    text_col, label_col = detect_columns(column_names)
    print(f"\nDetected Text Column: '{text_col}', Label Column: '{label_col}'")
    
    # Rename columns to standard 'text' and 'label'
    df = df_raw[[text_col, label_col]].rename(columns={text_col: "text", label_col: "label"})
    
    # Standardize labels (maps Positive/Negative/Neutral and equivalent Turkish/numeric labels)
    df["label"] = df["label"].apply(standardize_label)
    
    print("\nRaw class distribution in the dataset:")
    print(df["label"].value_counts())
    
    print("\n=== STEP 2: SAMPLING DATASET ===")
    # Sample up to 3000 of each class
    sampled_dfs = []
    for lbl in ["negative", "neutral", "positive"]:
        sub_df = df[df["label"] == lbl]
        sample_size = min(len(sub_df), 3000)
        if sample_size > 0:
            sampled_dfs.append(sub_df.sample(n=sample_size, random_state=42))
            print(f"Sampled {sample_size} records for class '{lbl}'")
        else:
            print(f"Warning: No records found for class '{lbl}'")
            
    df_sampled = pd.concat(sampled_dfs).sample(frac=1.0, random_state=42).reset_index(drop=True)
    print(f"Total sampled records for training: {len(df_sampled)}")
    print("Sampled class distribution:")
    print(df_sampled["label"].value_counts())
    
    print("\n=== STEP 3: TRAINING BASELINE MODEL ===")
    # Train-test split (80/20)
    train_df, test_df = train_test_split(
        df_sampled, test_size=0.2, random_state=42, stratify=df_sampled["label"]
    )
    print(f"Train size: {len(train_df)}, Test size: {len(test_df)}")
    
    classifier = SentimentClassifier()
    classifier.fit(train_df["text"].tolist(), train_df["label"].tolist())
    
    print("\n=== STEP 4: MODEL EVALUATION ===")
    eval_metrics = classifier.evaluate(test_df["text"].tolist(), test_df["label"].tolist())
    
    # Calculate macro F1 score manually from sklearn's report for printing
    macro_f1 = eval_metrics["classification_report"]["macro avg"]["f1-score"]
    
    print(f"Accuracy: {eval_metrics['accuracy']:.4f}")
    print(f"Macro F1 Score: {macro_f1:.4f}")
    print("\nClassification Report:")
    for key, val in eval_metrics["classification_report"].items():
        print(f"{key}: {val}")
        
    print("\nConfusion Matrix:")
    print(eval_metrics["confusion_matrix"])
    
    print("\n=== STEP 5: SAVING MODEL ===")
    classifier.save("models")
    
    print("\n=== STEP 6: RUNNING PIPELINE ON 3 TEST COMMENTS ===")
    test_comments = [
        "Ürün kırık geldi, kargo çok geç teslim etti. İade talebi oluşturdum ama kimse dönüş yapmıyor. Rezalet bir deneyim.",
        "Ürün güzel ama teslimat biraz geç oldu.",
        "Çok memnun kaldım, paketleme çok iyiydi."
    ]
    
    for idx, comment in enumerate(test_comments):
        # 1. Sentiment & Confidence
        pred_res = classifier.predict_with_confidence([comment])[0]
        sentiment, confidence = pred_res[0], pred_res[1]
        
        # 2. Topic
        topic_res = classify_topics(comment)
        
        # 3. Urgency
        score, level, contrib = calculate_urgency(comment, sentiment, topic_res["matched_topics"])
        
        # 4. Draft Reply
        draft = generate_draft_response(sentiment, topic_res["primary_topic"])
        
        print(f"\nTEST YORUM #{idx+1}: '{comment}'")
        print(f"  sentiment     : {sentiment}")
        print(f"  confidence    : {confidence:.4f}")
        print(f"  primary_topic : {topic_res['primary_topic']}")
        print(f"  matched_topics: {topic_res['matched_topics']}")
        print(f"  urgency_score : {score}")
        print(f"  priority_level: {level}")
        print(f"  draft_response: {draft}")
        
    print("\n=== STEP 7: GENERATING BATCH REPORT ===")
    # Load sample reviews from json
    sample_reviews = load_sample_reviews("data/sample_reviews.json")
    batch_results = []
    for item in sample_reviews:
        text = item["text"]
        pred_res = classifier.predict_with_confidence([text])[0]
        sentiment, confidence = pred_res[0], pred_res[1]
        topic_res = classify_topics(text)
        score, level, _ = calculate_urgency(text, sentiment, topic_res["matched_topics"])
        draft = generate_draft_response(sentiment, topic_res["primary_topic"])
        
        batch_results.append({
            "text": text,
            "sentiment": sentiment,
            "confidence": confidence,
            "primary_topic": topic_res["primary_topic"],
            "matched_topics": topic_res["matched_topics"],
            "urgency_score": score,
            "priority_level": level,
            "draft_response": draft
        })
        
    report_path = generate_markdown_report(batch_results, "reports/support_radar_report.md")
    print(f"Report generated successfully at: {report_path}")
    print("\nLocal CSV Demo finished successfully!")

if __name__ == "__main__":
    run_local_csv_demo()
