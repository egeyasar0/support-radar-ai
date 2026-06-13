from typing import Dict, List, Any
from src.text_preprocessing import preprocess_turkish_text

KEYWORDS: Dict[str, List[str]] = {
    "kargo / teslimat": [
        "kargo", "teslim", "teslimat", "kurye", "ulaşmadı", "geç geldi", 
        "gelmedi", "dağıtım", "şube", "nakliye", "kargocu", "kargom"
    ],
    "iade / değişim": [
        "iade", "değişim", "geri gönder", "iptal", "iadesi", "para iade", 
        "değiştirmek", "iade talebi", "geri aldım"
    ],
    "ürün kalitesi": [
        "bozuk", "kırık", "kalitesiz", "yırtık", "çalışmıyor", "hatalı", 
        "hasarlı", "kusurlu", "arızalı", "çakma", "sahte", "orijinal değil",
        "yıpranmış", "soyulmuş", "beğenmedim",
        # Eksik / Yanlış ürün keywordleri
        "eksik geldi", "eksik ürün", "ürün eksik", "parça eksik", "siparişim eksik", 
        "yanlış ürün", "yanlış geldi",
        # Gıda kalitesi ve güvenlik keywordleri
        "taş çıktı", "içinden çıktı", "içinden taş çıktı", "bozuk çıktı", 
        "küflü", "bayat", "kokmuş", "mide bulandı", "zehirlendim", "sağlıksız", 
        "yenmeyecek durumda",
        # Yeni kumaş/malzeme kalitesi keywordleri
        "kumaş", "kumaşı", "naylon", "kokuyor", "kötü kokuyor", "kalitesiz kumaş", 
        "dikiş", "sökük"
    ],
    "fiyat / ödeme": [
        "fiyat", "ödeme", "para", "ücret", "kart", "taksit", "fatura", 
        "pahalı", "çekim", "çekildi", "hesap", "pos", "havale", "eft", "fiyatı"
    ],
    "müşteri hizmetleri": [
        "müşteri hizmetleri", "destek", "temsilci", "muhatap", "cevap vermiyor", 
        "telefon", "mail", "ulaşamadım", "şikayet", "ilgisiz", "yetkili", "dönüş"
    ],
    "paketleme": [
        "paket", "paketleme", "kutu", "ambalaj", "koruma", "sarılmış", 
        "ezik", "korunaklı", "poşet"
    ],
    "garanti / servis": [
        "garanti", "servis", "tamir", "bakım", "yetkili servis", "onarım", "parça"
    ],
    "stok / tedarik": [
        "stok", "tedarik", "temin", "tükendi", "stokta yok", "kalmamış", "stokta"
    ],
    "uygulama / teknik sorun": [
        "uygulama", "web sitesi", "aplikasyon", "sistem", "dondu", "hata veriyor", 
        "hata", "giriş yapamıyorum", "sepet", "teknik sorun", "site"
    ]
}

# High priority keyword weights to bias classification towards safety, quality, and fulfillment issues
KEYWORD_WEIGHTS: Dict[str, int] = {
    "taş çıktı": 10,
    "içinden çıktı": 10,
    "içinden taş çıktı": 10,
    "zehirlendim": 10,
    "mide bulandı": 10,
    "paramparça": 5,
    "eksik ürün": 5,
    "ürün eksik": 5,
    "eksik geldi": 5,
    "siparişim eksik": 5,
    "yanlış ürün": 5,
    "yanlış geldi": 5
}

def classify_topics(text: str) -> Dict[str, Any]:
    """
    Classifies a customer review into one or more of the 10 support topics based on weighted keyword matching.
    
    Args:
        text (str): Customer review text.
        
    Returns:
        Dict[str, Any]: Contains 'primary_topic' (str) and 'matched_topics' (List[str]).
    """
    cleaned_text = preprocess_turkish_text(text)
    
    matches: Dict[str, int] = {}
    for topic, keywords in KEYWORDS.items():
        score = 0
        for kw in keywords:
            if kw in cleaned_text:
                weight = KEYWORD_WEIGHTS.get(kw, 1)
                score += weight
        if score > 0:
            matches[topic] = score
            
    # Sort matched topics by weighted score in descending order
    matched_topics = sorted(matches.keys(), key=lambda k: matches[k], reverse=True)
    
    if not matched_topics:
        primary_topic = "diğer"
        matched_topics = ["diğer"]
    else:
        primary_topic = matched_topics[0]
        
    return {
        "primary_topic": primary_topic,
        "matched_topics": matched_topics
    }
