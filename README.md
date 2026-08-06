>FinTak streamlit konuşlandırması -> https://fintak.streamlit.app

# ⚡ FinTak

FinTak, makine öğrenmesi algoritmaları ve üretken yapay zeka (LLM) teknolojilerini bir araya getirerek yatırımcılara ve kurumlara veri odaklı stratejik karar destek hizmeti sunan tam kapsamlı bir finansal analiz platformudur. 

Proje, canlı piyasa verilerini, doğal dil işleme (NLP) tabanlı duygu analizini ve risk değerlendirme modellerini tek bir pürüzsüz arayüzde birleştirir.

## 🚀 Proje Modülleri

### 1. 📈 Piyasa ve Haber Analizi Motoru
Borsa İstanbul (BIST) ve global hisse senetlerinin anlık piyasa verilerini ve teknik göstergelerini (RSI, Bollinger Bantları, Momentum) analiz eder.
* **Akıllı Haber Filtreleme:** İlgili varlığa ait haberleri RSS ve web scraping ile toplar, TF-IDF bazlı NLP algoritmasıyla alakasız içerikleri eler.
* **Duyarlılık (Sentiment) Analizi:** Özel eğitilmiş makine öğrenmesi modeli ile haberlerin piyasaya olumlu/olumsuz etkisini (0-1 arası güven skoru ile) belirler.
* **LLM Sentezi:** Elde edilen sayısal ve metinsel verileri Google Gemini AI'a besleyerek otonom yatırım stratejileri ve özet raporlar üretir.

### 2. 🏦 Kredi Risk ve Otonom Karar Motoru
Müşteri demografisi ve finansal geçmişini baz alarak, kredi başvurularının risk skorunu saniyeler içinde değerlendirir.
* **Makine Öğrenmesi Modeli:** `Scikit-Learn` Random Forest Classifier algoritması ile eğitilmiş tahmin modeli.
* **Otonom Aksiyon:** Başvuruyu reddetmek veya onaylamakla kalmaz, riski optimize edecek güvenli kredi limitleri önerir.
* **Dinamik Raporlama:** `ReportLab` kütüphanesi kullanılarak analiz sonuçlarını anında indirilebilir kurumsal PDF raporlarına dönüştürür.

### 3. 💱 Canlı Döviz, Emtia ve Makroekonomi Takibi
Döviz kurları (USD/TRY, EUR/TRY) ve emtia piyasalarını (Ons Altın) anlık olarak takip eder.
* **Görselleştirme:** Dinamik alan grafikleri (area charts) ile kur hareketlerini sergiler.
* **Makroekonomik Bağlam:** Merkez bankası kararları ve faiz/enflasyon haberlerini anlık çekerek, kur hareketlerinin arkasındaki temel nedenleri LLM aracılığıyla yorumlar.

## 🛠️ Kullanılan Teknolojiler

* **Veri Mühendisliği & Veri Çekimi:** `yfinance`, `BeautifulSoup4`, `feedparser`
* **Makine Öğrenmesi & Veri Bilimi:** `scikit-learn`, `pandas`, `numpy`
* **Yapay Zeka (LLM):** `google-generativeai` (Gemini API)
* **Arayüz ve Dağıtım:** `streamlit`, `python-dotenv`
* **Raporlama:** `reportlab`

## 💻 Kurulum ve Çalıştırma

Projeyi lokal ortamınızda (kendi bilgisayarınızda) çalıştırmak için aşağıdaki adımları izleyin:

**1. Depoyu Klonlayın:**

    git clone [https://github.com/KULLANICI_ADINIZ/fintak.git](https://github.com/KULLANICI_ADINIZ/fintak.git)
    cd fintak

**2. Kütüphaneyi Yükleyin**
    
    pip install -r requirements.txt

**3. API Anahtarınızı Ekleyin:**
Ana dizinde bir .env dosyası oluşturun ve Gemini API anahtarınızı ekleyin:

    GEMINI_API_KEY="sizin_api_anahtariniz_buraya"

**4. Yerel Modelleri Eğitin:**
Sistemin kullanacağı yapay zeka modellerini sıfırdan oluşturmak için eğitim boru hattını çalıştırın:

    python model_egitimi/model.py

**5. Uygulamayı Başlatın:**

    streamlit run app.py
