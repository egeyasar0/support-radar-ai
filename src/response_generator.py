from typing import List

def generate_draft_response(
    sentiment: str, 
    primary_topic: str
) -> str:
    """
    Generates a template-based customer support response draft.
    Does not make binding promises like 'immediate refund guaranteed'.
    
    Args:
        sentiment (str): Sentiment classification ('negative', 'neutral', 'positive').
        primary_topic (str): Primary identified topic category.
        
    Returns:
        str: Draft response text.
    """
    # 1. Positive response template
    if sentiment == "positive":
        return (
            "Merhaba, değerli geri bildiriminiz için teşekkür ederiz. "
            "Memnuniyetiniz bizim için çok değerli. İyi günler dileriz!"
        )
        
    # 2. Neutral response template
    if sentiment == "neutral":
        return (
            "Merhaba, paylaşımınız için teşekkür ederiz. Geri bildiriminizi "
            "ilgili ekiplerimize ilettik. Yardımcı olabileceğimiz başka bir "
            "konu olursa bizimle her zaman iletişime geçebilirsiniz."
        )
        
    # 3. Negative response templates based on primary topic
    if sentiment == "negative":
        if primary_topic == "kargo / teslimat":
            return (
                "Merhaba, yaşadığınız teslimat aksaklığı için çok üzgünüz. "
                "Konunun detaylarını inceleyebilmemiz ve kargo firmasıyla görüşebilmemiz "
                "adına sipariş numaranızı bizimle paylaşmanızı rica ederiz."
            )
            
        elif primary_topic == "iade / değişim":
            return (
                "Merhaba, iade / değişim sürecinde yaşadığınız aksaklık için üzgünüz. "
                "Talebinizi detaylıca inceleyebilmemiz adına sipariş numaranızı "
                "paylaşmanızı rica ederiz. İlgili birimlerimiz konuyu en kısa sürede "
                "takip etmek üzere bilgilendirilecektir."
            )
            
        elif primary_topic == "ürün kalitesi":
            return (
                "Merhaba, teslim aldığınız ürünle ilgili yaşadığınız bu olumsuz deneyimden "
                "dolayı üzgünüz. Konuyu inceleyebilmemiz ve size destek olabilmemiz adına "
                "sipariş numaranızı ve varsa ilgili görselleri iletmenizi rica ederiz."
            )
            
        elif primary_topic == "fiyat / ödeme":
            return (
                "Merhaba, ödeme veya ücretlendirme konusunda yaşadığınız sorun için üzgünüz. "
                "İşleminizi detaylıca kontrol edebilmemiz adına sipariş numaranızı "
                "veya işlem bilgilerinizi bizimle paylaşmanızı rica ederiz."
            )
            
        elif primary_topic == "müşteri hizmetleri":
            return (
                "Merhaba, destek sürecinde yaşadığınız olumsuzluk için üzgünüz. "
                "Hizmet kalitemizi artırmak adına geri bildiriminiz incelenmekte olup, "
                "durumu kontrol edebilmemiz için sipariş numaranızı paylaşmanızı rica ederiz."
            )
            
        elif primary_topic == "paketleme":
            return (
                "Merhaba, paketleme ile ilgili yaşadığınız olumsuz deneyim için üzgünüz. "
                "Gelecekteki siparişlerinizde daha dikkatli olabilmemiz adına konuyu "
                "paketleme birimimize aktarıyoruz. Destek için sipariş numaranızı bizimle paylaşabilirsiniz."
            )
            
        elif primary_topic == "uygulama / teknik sorun":
            return (
                "Merhaba, sistemlerimizde veya uygulamamızda yaşadığınız teknik sorun için üzgünüz. "
                "Teknik ekibimizin inceleme başlatabilmesi için karşılaştığınız hata detayını "
                "sipariş numaranızla birlikte paylaşmanızı rica ederiz."
            )
            
        # Default negative template
        return (
            "Merhaba, yaşadığınız olumsuz deneyim için üzgünüz. Durumu hemen inceleyip "
            "size destek olmak isteriz. Kontrol edebilmemiz adına sipariş numaranızı "
            "bizimle paylaşmanızı rica ederiz."
        )
        
    # Fallback response
    return "Merhaba, destek ekibimiz en kısa sürede sizinle iletişime geçecektir."
