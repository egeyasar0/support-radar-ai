# Support Radar AI

Support Radar AI, e-ticaret satıcılarının müşteri yorumlarını analiz edip sentiment (duygu), konu, aciliyet skoru ve destek yanıt taslağı üreten entegre edilebilir bir AI destek sistemidir.

---

## Sistem Özellikleri

1. **Duygu Durum Analizi (Sentiment Analysis):** Makine öğrenmesi modeli kullanarak müşteri yorumlarını `negative`, `neutral` ve `positive` olarak sınıflandırır, tahmin güven skorlarını (confidence score) üretir.
2. **Kural Tabanlı Çoklu Konu Sınıflandırma (Topic Classification):** Belirlenen 9 ana kategoride eşleşen Türkçe anahtar kelimeleri tespit eder, en çok eşleşen konuyu birincil konu (`primary_topic`), diğer eşleşenleri ise liste halinde (`matched_topics`) döndürür.
3. **Limitli Aciliyet Skoru (Urgency Scoring):** Metindeki duygu tabanına (50/10/0), sert ifade katkılarına (max +25), problem kelimelerine (max +15) ve kritik konu eşleşmelerine (max +10) göre limitlendirilmiş aciliyet skoru (0-100) ve öncelik seviyesi hesaplar.
4. **Müşteri Temsilcisi Yanıt Taslakları (Response Drafts):** Tespit edilen duygu ve konu kombinasyonuna göre, hukuki taahhüt içermeyen şablon tabanlı yanıt taslakları hazırlar.
5. **Toplu Analiz ve Raporlama (Reporting):** Çoklu yorumları toplu analiz edip istatistikleri ve kritik şikayetleri içeren Markdown formatında yönetici raporları hazırlar.

---

## Model Yaklaşımı ve Başarı Metrikleri

Sistem, kelime ve ikili kelime (unigram/bigram) seviyesinde `TfidfVectorizer` ve dengeli sınıf ağırlıklarına sahip `LogisticRegression` modeli kullanır. Model, **9000 adet dengeli (sınıf başına 3000'er örnek)** müşteri yorumuyla eğitilmiştir.

**Eğitim/Test Paylaşımı:** 80/20 train/test split.

**Doğrulama Metrikleri:**
- **Accuracy:** %74.72
- **Macro F1 Score:** %74.70
- **Sınıf Bazlı F1-Skorları:**
  - `negative`: %77.52
  - `neutral`: %66.22
  - `positive`: %80.36

---

## Proje Klasör Yapısı

```text
support-radar-ai/
│
├── notebooks/
│   └── 01_support_radar_mvp.ipynb  # Uçtan uca Jupyter Notebook demosu
│
├── data/
│   ├── raw/                        # Yerel CSV veri kümesi
│   │   └── TRSAv1.csv              # Kullanıcı tarafından indirilen veri kümesi
│   │
│   ├── processed/                  # İşlenmiş veriler
│   └── sample_reviews.json         # Toplu analiz için mock test yorumları
│
├── models/                         # Eğitilmiş Logistic Regression model dosyaları
│   └── .gitkeep
│
├── reports/                        # Üretilen markdown rapor çıktıları
│   └── support_radar_report.md     # Gerçek demo çıktısıyla oluşan rapor
│
├── src/                            # Modüler Python kodları
│   ├── __init__.py
│   ├── data_loader.py              # CSV ve JSON veri yükleyiciler
│   ├── text_preprocessing.py       # Türkçe karakter korumalı metin temizleyici
│   ├── sentiment_model.py          # ML Logistic Regression model eğitim/tahmin
│   ├── topic_classifier.py         # Kural tabanlı konu bulucu
│   ├── urgency_scorer.py           # Kategori limitli aciliyet hesaplayıcı
│   ├── response_generator.py       # Yanıt taslağı üretici
│   └── report_generator.py         # Markdown raporlayıcı
│
├── .gitignore                      # Git takip dışı kuralları
├── requirements.txt                # Gerekli kütüphaneler
├── run_local_csv_demo.py           # Çevrimdışı CSV demo betiği
└── README.md                       # Kullanım kılavuzu
```

---

## Kurulum ve Çalıştırma

### 1. Veri Kümesi
Eğitim için kullanılan Türkçe Müşteri Yorumları Veri Kümesi (`TRSAv1.csv`), projenin içerisine dahil edilmiş olup doğrudan şu konumda yer almaktadır:
```text
data/raw/TRSAv1.csv
```
Bu sayede veri kümesini indirme veya Hugging Face bağlantısı kurma ihtiyacı olmadan demoyu doğrudan çalıştırabilirsiniz.

#### Dataset & Citation
Bu proje, sentiment model eğitimi için `maydogan/Turkish_SentimentAnalysis_TRSAv1` veri setini kullanır. Bu veri seti Hugging Face üzerinde yayınlanmıştır ve kolay kullanım için repository içerisinde `data/raw/TRSAv1.csv` olarak yer almaktadır. 

Veri seti 150.000 Türkçe e-ticaret yorumundan oluşmaktadır:
*   **50.000** Olumsuz (negative)
*   **50.000** Nötr (neutral)
*   **50.000** Olumlu (positive)

*Not: Veri kümesinin mülkiyeti ve orijinal yayını tamamen yazarlarına aittir. Bu repository, veri kümesini eğitim ve portfolyo amaçlı olarak atıfta bulunarak kullanmaktadır (Dataset ownership and original publication belong to the original authors. This repository uses the dataset for educational and portfolio purposes with attribution).*

Veri setinin orijinal çalışmasına atıf yapılmalıdır:

> Aydoğan M, Kocaman V. TRSAv1: A new benchmark dataset for classifying user reviews on Turkish e-commerce websites. Journal of Information Science. 2022. doi:10.1177/01655515221074328

```bibtex
@article{aydogan2022trsav1,
  title={TRSAv1: A new benchmark dataset for classifying user reviews on Turkish e-commerce websites},
  author={Aydoğan, M. and Kocaman, V.},
  journal={Journal of Information Science},
  year={2022},
  doi={10.1177/01655515221074328}
}
```


### 2. Model Dosyaları ve Eğitim
Eğitilmiş model dosyaları (`models/` altındaki `.pkl` dosyaları) repository boyutunu korumak amacıyla Git takibine dahil edilmemiştir. Model dosyaları, ilk çalıştırmada eğitim betiği çalıştırıldığında otomatik olarak üretilir.

### 3. Bağımlılıkların Kurulması
Terminalinizde proje klasörüne gidin ve sanal ortam aktifken bağımlılıkları kurun:
```bash
# Production bağımlılıkları (FastAPI, Uvicorn, Scikit-Learn, vb.)
pip install -r requirements.txt

# Geliştirme/Notebook bağımlılıkları (Opsiyonel - datasets, notebook)
pip install -r requirements-dev.txt
```

### 4. Çevrimdışı CSV Demo Çalıştırılması
Yerel CSV üzerinden model eğitimi, değerlendirmesi ve test analizini gerçekleştirip gerekli model dosyalarını (`models/` altında) üretmek için şu komutu çalıştırın:
```bash
python run_local_csv_demo.py
```


---

## Örnek Çıktı

`python run_local_csv_demo.py` komutu çalıştırıldığında örnek olarak şu analiz çıktısı üretilmektedir:

```text
TEST YORUM #1: 'Ürün kırık geldi, kargo çok geç teslim etti. İade talebi oluşturdum ama kimse dönüş yapmıyor. Rezalet bir deneyim.'
  sentiment     : negative
  confidence    : 0.7114
  primary_topic : kargo / teslimat
  matched_topics: ['kargo / teslimat', 'iade / değişim', 'ürün kalitesi', 'müşteri hizmetleri']
  urgency_score : 78
  priority_level: yüksek öncelik
  draft_response: Merhaba, yaşadığınız teslimat aksaklığı için çok üzgünüz. Konunun detaylarını inceleyebilmemiz ve kargo firmasıyla görüşebilmemiz adına sipariş numaranızı bizimle paylaşmanızı rica ederiz.
```

---

## Custom Review Test (CLI Modülü)

Kendi yorumlarınızı eğitilmiş model üzerinden test etmek için `analyze_review.py` CLI aracını kullanabilirsiniz.

### 1. Ön Hazırlık (Model Eğitimi)
Öncelikle projenin eğitilmiş model dosyalarını (`models/` altında) oluşturmak için eğitim betiğini çalıştırın:
```bash
python run_local_csv_demo.py
```

### 2. Argüman Moduyla Tekli Yorum Testi
Belirli bir metni doğrudan terminalden sorgulamak için `--text` parametresini kullanın:
```bash
python analyze_review.py --text "Ürün kırık geldi, kargo çok geç teslim etti. İade talebi oluşturdum."
```

### 3. JSON Çıktı Modu
Sonuçları entegrasyonlar için ham JSON formatında elde etmek isterseniz `--json` bayrağını ekleyin:
```bash
python analyze_review.py --text "Ürün kırık geldi." --json
```
*Çıktı:*
```json
{"input_text": "Ürün kırık geldi.", "sentiment": "negative", "confidence": 0.9234, "primary_topic": "ürün kalitesi", "matched_topics": ["ürün kalitesi"], "urgency_score": 75, "priority_level": "yüksek öncelik", "draft_response": "Merhaba, teslim aldığınız ürünle ilgili yaşadığınız bu olumsuz deneyimden dolayı üzgünüz. Konuyu inceleyebilmemiz ve size destek olabilmemiz adına sipariş numaranızı ve varsa ilgili görselleri iletmenizi rica ederiz."}
```

### 4. İnteraktif Kullanım Modu
CLI aracını interaktif olarak çalıştırıp arka arkaya birden fazla yorum girmek için argümansız çalıştırın:
```bash
python analyze_review.py
```
*Girdi İstemi:*
`Lütfen test etmek istediğiniz yorumu girin (çıkmak için 'q' yazın): `

---

## API Modülü Kullanımı (FastAPI)

Support Radar AI, e-ticaret satıcılarının kendi sistemlerine kolayca entegre edebilmeleri için modern ve hızlı bir REST API servisi sunar.

### 1. API Bağımlılıklarının Kurulması
API çalışması için `fastapi` ve `uvicorn` paketleri gereklidir (zaten `requirements.txt` dosyasında tanımlıdır):
```bash
pip install -r requirements.txt
```

### 2. API Sunucusunun Başlatılması
FastAPI uygulamasını localde başlatmak için şu komutu çalıştırın:
```bash
uvicorn api.main:app --reload
```
API varsayılan olarak `http://127.0.0.1:8000` adresinde çalışacaktır.

### 3. Etkileşimli Swagger Dokümantasyonu
API endpointlerini görsel olarak test etmek ve dokümantasyonu incelemek için tarayıcınızdan şu adrese gidin:
[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

### 4. API Endpointleri ve Örnek İstekler

#### A. GET /health
Servisin durumunu ve modelin başarıyla yüklenip yüklenmediğini kontrol eder.

*   **Örnek İstek (PowerShell):**
    ```powershell
    Invoke-RestMethod -Uri "http://127.0.0.1:8000/health" -Method Get
    ```
*   **Örnek İstek (curl):**
    ```bash
    curl -X GET http://127.0.0.1:8000/health
    ```
*   **Örnek Yanıt:**
    ```json
    {
      "status": "ok",
      "service_name": "Support Radar AI",
      "model_loaded": true
    }
    ```

#### B. GET /model-info
Yüklü olan makine öğrenmesi modelinin türünü, sınıflarını, veri kümesi bilgilerini ve doğrulama metriklerini döndürür.

*   **Örnek İstek (PowerShell):**
    ```powershell
    Invoke-RestMethod -Uri "http://127.0.0.1:8000/model-info" -Method Get
    ```
*   **Örnek İstek (curl):**
    ```bash
    curl -X GET http://127.0.0.1:8000/model-info
    ```

#### C. POST /analyze
Gönderilen tek bir müşteri yorumunu detaylı olarak analiz eder (duygu sınıfı, güven skoru, birincil/eşleşen konular, aciliyet skoru ve yanıt taslağı).

*   **Örnek İstek (PowerShell):**
    ```powershell
    $body = @{ text = "Kargo 10 gündür gelmedi, müşteri hizmetleri cevap vermiyor." } | ConvertTo-Json -Compress
    Invoke-RestMethod -Uri "http://127.0.0.1:8000/analyze" -Method Post -Body $body -ContentType "application/json; charset=utf-8"
    ```
*   **Örnek İstek (curl):**
    ```bash
    curl -X POST http://127.0.0.1:8000/analyze \
      -H "Content-Type: application/json; charset=utf-8" \
      -d '{"text": "Kargo 10 gündür gelmedi, müşteri hizmetleri cevap vermiyor."}'
    ```
*   **Örnek Yanıt:**
    ```json
    {
      "input_text": "Kargo 10 gündür gelmedi, müşteri hizmetleri cevap vermiyor.",
      "sentiment": "negative",
      "confidence": 0.5574,
      "primary_topic": "kargo / teslimat",
      "matched_topics": ["kargo / teslimat", "müşteri hizmetleri"],
      "urgency_score": 60,
      "priority_level": "orta öncelik",
      "draft_response": "Merhaba, yaşadığınız teslimat aksaklığı için çok üzgünüz. Konunun detaylarını inceleyebilmemiz ve kargo firmasıyla görüşebilmemiz adına sipariş numaranızı bizimle paylaşmanızı rica ederiz."
    }
    ```

#### D. POST /batch-analyze
Birden fazla müşteri yorumunu toplu olarak analiz eder, dağılım istatistiklerini hesaplar ve acil yorumları önceliklendirerek listeler.

*   **Örnek İstek (PowerShell):**
    ```powershell
    $body = @{ reviews = @("Ürün kırık geldi.", "Çok memnun kaldım.", "Kargom çok geç geldi.") } | ConvertTo-Json -Compress
    Invoke-RestMethod -Uri "http://127.0.0.1:8000/batch-analyze" -Method Post -Body $body -ContentType "application/json; charset=utf-8"
    ```
*   **Örnek İstek (curl):**
    ```bash
    curl -X POST http://127.0.0.1:8000/batch-analyze \
      -H "Content-Type: application/json; charset=utf-8" \
      -d '{"reviews": ["Ürün kırık geldi.", "Çok memnun kaldım.", "Kargom çok geç geldi."]}'
    ```

### 5. API Validasyon Kuralları
API, geçersiz veya çok büyük verilerin işlenmesini önlemek için şu kuralları uygular:
*   Boş veya sadece boşluklardan oluşan yorumlar kabul edilmez (HTTP 422 döner).
*   Tekil yorumlar en fazla **5000 karakter** olabilir.
*   Toplu analiz (`/batch-analyze`) isteklerinde en fazla **100 yorum** gönderilebilir.
*   Toplu analiz isteklerindeki yorum listesinde herhangi bir boş yorum bulunursa tüm istek reddedilir (HTTP 422 döner).

---

## Dashboard Preview

### Seller Dashboard

![Seller Dashboard](docs/images/dashboard-home.png)

### Single Review Analysis

![Single Review Analysis](docs/images/single-analysis.png)

### Batch Analysis

![Batch Analysis](docs/images/batch-analysis.png)

### API Documentation

![Swagger API](docs/images/swagger-api.png)



