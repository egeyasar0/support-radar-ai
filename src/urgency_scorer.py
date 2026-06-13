from typing import List, Tuple, Dict
from src.text_preprocessing import preprocess_turkish_text

def calculate_urgency(
    text: str, 
    sentiment: str, 
    matched_topics: List[str]
) -> Tuple[int, str, Dict[str, int]]:
    """
    Calculates an urgency score (0-100) based on sentiment, severity triggers, problem triggers,
    and critical topics with capped category contributions.
    
    Args:
        text (str): Customer review text.
        sentiment (str): Sentiment value ('negative', 'neutral', 'positive').
        matched_topics (List[str]): List of identified topics.
        
    Returns:
        Tuple[int, str, Dict[str, int]]: 
            - total_score (int)
            - priority_level (str)
            - contributions (Dict[str, int])
    """
    cleaned_text = preprocess_turkish_text(text)
    
    # 1. Sentiment base contribution
    sentiment_base = 0
    if sentiment == "negative":
        sentiment_base = 50
    elif sentiment == "neutral":
        sentiment_base = 10
    elif sentiment == "positive":
        sentiment_base = 0
        
    # 2. Severity keyword contribution (Max +25)
    severity_keywords = [
        "acil", "hemen", "rezalet", "dolandırıldım", "dava", 
        "mahkeme", "tüketici hakem", "asla", "berbat", "şifre",
        # Yeni eklenen sert ve yasal işlem ifadeleri
        "şikayet", "şikayet edeceğim", "şikayetçiyim", "hakem heyeti", 
        "avukat", "yasal işlem", "savcılık"
    ]
    severity_score = 0
    for kw in severity_keywords:
        if kw in cleaned_text:
            severity_score += 10
            
    # Include exclamation mark if present in raw or cleaned text
    if "!" in text:
        severity_score += 10
        
    severity_contrib = min(25, severity_score)
    
    # 3. Problem keyword contribution (Max +15)
    problem_keywords = [
        "kırık", "bozuk", "çalışmıyor", "eksik", "iade edilmedi", 
        "kayıp", "hasarlı", "yırtık", "arızalı",
        # Yeni eklenen problem ve mağduriyet ifadeleri
        "paramparça", "defalarca", "kimseye bağlanamadım", "ulaşamıyorum", 
        "derhal", "para iadesi", "iadem yapılmadı", "iade istiyorum", "mağdur oldum",
        # Gıda ve güvenlik riskleri
        "taş çıktı", "zehirlendim", "mide bulandı"
    ]
    problem_score = 0
    
    # Check if this review contains the positive/humorous idiom "kuş sütü eksik"
    is_idiom = "kuş sütü eksik" in cleaned_text or "bir tek kuş sütü eksik" in cleaned_text
    
    for kw in problem_keywords:
        # Bypass 'eksik' trigger if the positive idiom is matched
        if is_idiom and kw == "eksik":
            continue
        if kw in cleaned_text:
            problem_score += 8
            
    problem_contrib = min(15, problem_score)
    
    # 4. Topic contribution (Max +10)
    # Give priority boost if review is negative and belongs to critical categories
    critical_topics = ["iade / değişim", "kargo / teslimat", "uygulama / teknik sorun"]
    topic_contrib = 0
    if sentiment == "negative" and any(t in matched_topics for t in critical_topics):
        topic_contrib = 10
        
    # Total score calculation capped at 100
    total_score = min(100, sentiment_base + severity_contrib + problem_contrib + topic_contrib)
    
    # Force low priority override for the "kuş sütü eksik" idiom
    if is_idiom:
        total_score = min(30, total_score)
    
    # Map to priority levels
    if total_score <= 30:
        level = "düşük öncelik"
    elif total_score <= 60:
        level = "orta öncelik"
    elif total_score <= 80:
        level = "yüksek öncelik"
    else:
        level = "kritik öncelik"
        
    contributions = {
        "sentiment_base": sentiment_base,
        "severity_contribution": severity_contrib,
        "problem_contribution": problem_contrib,
        "topic_contribution": topic_contrib
    }
    
    return total_score, level, contributions
