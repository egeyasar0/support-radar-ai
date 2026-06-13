import os
from datetime import datetime
from typing import List, Dict, Any

def generate_markdown_report(
    analysis_results: List[Dict[str, Any]], 
    output_path: str = "reports/support_radar_report.md"
) -> str:
    """
    Generates a Markdown report summarizing a batch analysis of customer reviews.
    
    Args:
        analysis_results (List[Dict[str, Any]]): List of analysis dictionaries, each containing
            text, sentiment, confidence, primary_topic, matched_topics, urgency_score,
            priority_level, and draft_response.
        output_path (str): File path where the markdown report will be saved.
        
    Returns:
        str: Absolute path to the generated report file.
    """
    total_reviews = len(analysis_results)
    if total_reviews == 0:
        return "No reviews to analyze."
        
    # 1. Calculate Sentiment Distribution
    sentiment_counts = {"positive": 0, "neutral": 0, "negative": 0}
    for res in analysis_results:
        sent = res.get("sentiment", "neutral")
        sentiment_counts[sent] = sentiment_counts.get(sent, 0) + 1
        
    # 2. Calculate Topic Distribution
    topic_counts: Dict[str, int] = {}
    for res in analysis_results:
        topic = res.get("primary_topic", "diğer")
        topic_counts[topic] = topic_counts.get(topic, 0) + 1
        
    # 3. Find Critical Comments (urgency score >= 60)
    critical_comments = [
        res for res in analysis_results 
        if res.get("urgency_score", 0) >= 60
    ]
    # Sort by urgency score descending
    critical_comments = sorted(
        critical_comments, 
        key=lambda x: x.get("urgency_score", 0), 
        reverse=True
    )
    
    # 4. Formulate Action Items
    actions = []
    neg_ratio = (sentiment_counts["negative"] / total_reviews) * 100
    if neg_ratio > 40:
        actions.append("- **[ACİL] Genel Müşteri Memnuniyeti Düşük**: Negatif yorum oranı %40'ın üzerinde. Müşteri deneyim süreçleri acilen gözden geçirilmeli.")
        
    # Topic specific suggestions
    kargo_count = topic_counts.get("kargo / teslimat", 0)
    iade_count = topic_counts.get("iade / değişim", 0)
    kalite_count = topic_counts.get("ürün kalitesi", 0)
    
    if kargo_count > 0 and (kargo_count / total_reviews) > 0.25:
        actions.append("- **Teslimat Sorunları**: Kargo/teslimat şikayetleri yoğunlukta. Kargo firması ile performans toplantısı yapılmalı.")
    if iade_count > 0 and (iade_count / total_reviews) > 0.25:
        actions.append("- **İade Süreçleri**: İade ve değişim süreçlerinde aksama veya gecikme var. İade onay ekibinin kapasitesi incelenmeli.")
    if kalite_count > 0 and (kalite_count / total_reviews) > 0.25:
        actions.append("- **Ürün Kalite Kontrolü**: Ürünlerin hasarlı veya kırık ulaştığına dair bildirimler yüksek. Paketleme kalitesi veya tedarikçi kontrol edilmeli.")
        
    if not actions:
        actions.append("- Genel durum stabil. Mevcut operasyonel süreçler devam ettirilebilir.")
        
    # Create Report Directory if not exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Generate Markdown String
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    md = []
    md.append(f"# Support Radar AI - Müşteri Memnuniyeti Raporu")
    md.append(f"*Oluşturulma Tarihi: {now_str}*\n")
    
    md.append("## 1. Özet İstatistikler")
    md.append(f"- **Toplam Analiz Edilen Yorum Sayısı:** {total_reviews}")
    md.append(f"- **Kritik Durumdaki (Acil) Yorum Sayısı:** {len(critical_comments)}")
    md.append("")
    
    md.append("### Duygu Durum (Sentiment) Dağılımı")
    md.append("| Duygu Durumu | Adet | Oran |")
    md.append("| --- | --- | --- |")
    for sent, count in sentiment_counts.items():
        ratio = (count / total_reviews) * 100
        md.append(f"| {sent.capitalize()} | {count} | %{ratio:.1f} |")
    md.append("")
    
    md.append("### Şikayet Konuları Dağılımı")
    md.append("| Şikayet Konusu | Adet | Oran |")
    md.append("| --- | --- | --- |")
    # Sort topics by count descending
    sorted_topics = sorted(topic_counts.items(), key=lambda x: x[1], reverse=True)
    for topic, count in sorted_topics:
        ratio = (count / total_reviews) * 100
        md.append(f"| {topic.capitalize()} | {count} | %{ratio:.1f} |")
    md.append("")
    
    md.append("## 2. Aksiyon Önerileri")
    for action in actions:
        md.append(action)
    md.append("")
    
    md.append("## 3. Müdahale Edilmesi Gereken Kritik Yorumlar (En Acil 5)")
    if not critical_comments:
        md.append("*Kritik seviyede yorum bulunmamaktadır.*")
    else:
        for idx, res in enumerate(critical_comments[:5]):
            md.append(f"### Yorum #{idx+1} (Skor: {res['urgency_score']} - {res['priority_level'].upper()})")
            md.append(f"- **Yorum:** *\"{res['text']}\"*")
            md.append(f"- **Duygu / Güven:** {res['sentiment']} (Conf: {res['confidence']:.2f})")
            md.append(f"- **Konu:** {res['primary_topic']} (Eşleşenler: {', '.join(res['matched_topics'])})")
            md.append(f"- **Önerilen Müşteri Temsilcisi Yanıt Taslağı:**")
            md.append(f"  > {res['draft_response']}")
            md.append("")
            
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
        
    return os.path.abspath(output_path)
