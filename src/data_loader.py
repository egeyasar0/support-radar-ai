import os
import json
import pandas as pd
from typing import Tuple, List, Dict, Any


def detect_columns(column_names: List[str]) -> Tuple[str, str]:
    """
    Robustly detects the text and label column names from a list of dataset columns.
    
    Args:
        column_names (List[str]): List of column names in the dataset.
        
    Returns:
        Tuple[str, str]: The detected (text_column, label_column).
        
    Raises:
        ValueError: If text or label columns cannot be robustly identified.
    """
    text_candidates = ["text", "comment", "review", "sentence", "yorum", "cumle", "review_text", "metin"]
    label_candidates = ["label", "sentiment", "target", "score", "sinif", "duygu", "class"]
    
    text_col = None
    label_col = None
    
    # 1. Exact match (case-insensitive)
    for col in column_names:
        col_lower = col.lower()
        if col_lower in text_candidates:
            text_col = col
            break
            
    for col in column_names:
        col_lower = col.lower()
        if col_lower in label_candidates:
            label_col = col
            break
            
    # 2. Substring match if not found
    if not text_col:
        for col in column_names:
            col_lower = col.lower()
            if any(cand in col_lower for cand in text_candidates):
                text_col = col
                break
                
    if not label_col:
        for col in column_names:
            col_lower = col.lower()
            if any(cand in col_lower for cand in label_candidates):
                label_col = col
                break
                
    if not text_col or not label_col:
        raise ValueError(
            f"Could not robustly detect text or label columns. "
            f"Available columns: {column_names}. "
            f"Expected text candidates: {text_candidates}, label candidates: {label_candidates}."
        )
        
    return text_col, label_col

def load_huggingface_dataset(dataset_name: str = "maydogan/Turkish_SentimentAnalysis_TRSAv1") -> pd.DataFrame:
    """
    Loads a dataset from Hugging Face and returns it as a pandas DataFrame after robustly
    renaming the text and label columns to 'text' and 'label'.
    
    Args:
        dataset_name (str): Name of the Hugging Face dataset.
        
    Returns:
        pd.DataFrame: DataFrame containing 'text' and 'label' columns.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError("Hugging Face datasets library is not installed. Please install it using 'pip install datasets'.")
        
    print(f"Loading dataset from Hugging Face: {dataset_name}...")
    # Load default split (often 'train' if splits exist)
    dataset = load_dataset(dataset_name)

    
    # Use 'train' split if multiple splits are available
    if isinstance(dataset, dict) or hasattr(dataset, "keys"):
        split_name = "train" if "train" in dataset else list(dataset.keys())[0]
        dataset_split = dataset[split_name]
    else:
        dataset_split = dataset
        
    column_names = dataset_split.column_names
    text_col, label_col = detect_columns(column_names)
    
    print(f"Detected columns - Text: '{text_col}', Label: '{label_col}'")
    
    df = pd.DataFrame(dataset_split)
    
    # Select and rename columns
    df = df[[text_col, label_col]].rename(columns={text_col: "text", label_col: "label"})
    return df

def load_sample_reviews(file_path: str = "data/sample_reviews.json") -> List[Dict[str, Any]]:
    """
    Loads sample reviews from a local JSON file.
    
    Args:
        file_path (str): Path to the sample reviews JSON file.
        
    Returns:
        List[Dict[str, Any]]: List of review dictionaries.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Sample reviews file not found at: {file_path}")
        
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)
