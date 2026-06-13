import re
import string

def preprocess_turkish_text(text: str) -> str:
    """
    Normalizes Turkish text:
    - Converts to lowercase using Turkish rules (I -> ı, İ -> i).
    - Removes URLs and HTML tags.
    - Removes standard punctuation EXCEPT for exclamation marks (!) and emojis.
    - Normalizes extra whitespaces.
    
    Args:
        text (str): Input text.
        
    Returns:
        str: Preprocessed text.
    """
    if not isinstance(text, str):
        return ""
    
    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    
    # Remove HTML tags
    text = re.sub(r"<.*?>", "", text)
    
    # Turkish lowercase conversion
    text = text.replace("I", "ı").replace("İ", "i").lower()
    
    # Remove standard punctuation except '!' (which indicates urgency/sentiment)
    # Emojis are unicode characters and will not be in string.punctuation.
    punctuation_to_remove = string.punctuation.replace("!", "")
    translator = str.maketrans("", "", punctuation_to_remove)
    text = text.translate(translator)
    
    # Normalize extra whitespaces
    text = re.sub(r"\s+", " ", text).strip()
    
    return text

def is_valid_review(text: str, min_length: int = 3) -> bool:
    """
    Checks if a review is valid (not empty and meets minimum length criteria).
    
    Args:
        text (str): The review text.
        min_length (int): Minimum length of the review text.
        
    Returns:
        bool: True if review is valid, False otherwise.
    """
    if not text:
        return False
    cleaned = text.strip()
    return len(cleaned) >= min_length
