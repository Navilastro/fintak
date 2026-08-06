import streamlit as st
import os
from dotenv import load_dotenv

# Env vars yükleme
load_dotenv()

import modul_kredi
import modul_finans
import modul_kur_takibi

# Streamlit Sayfa Yapılandırması
st.set_page_config(
    page_title="FinTak - Finans Takip Platformu",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS Enjeksiyonu - High Contrast Glassmorphism & Header Fix
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Üst Beyaz Barı Gizle Ama Menü Butonunu Bırak */
    header[data-testid="stHeader"] {
        background-color: transparent !important;
    }
    
    /* Ana Arka Plan */
    .stApp {
        background: radial-gradient(circle at 10% 20%, rgba(15, 23, 42, 1) 0%, rgba(10, 15, 30, 1) 90%);
        color: #F8FAFC;
    }

    /* Özel Koyu Kart Tasarımı (Yüksek Kontrastlı Yazılar) */
    .custom-card {
        background: rgba(30, 41, 59, 0.85);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 24px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        color: #F8FAFC !important;
    }
    .custom-card h1, .custom-card h2, .custom-card h3 {
        color: #38BDF8 !important;
    }
    .custom-card p {
        color: #E2E8F0 !important;
    }

    /* Metrik Kartları (Açık ve Yüksek Okunabilirlikli Yazı) */
    div[data-testid="stMetric"] {
        background: rgba(30, 41, 59, 0.8) !important;
        border: 1px solid rgba(255, 255, 255, 0.12) !important;
        padding: 16px !important;
        border-radius: 12px !important;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.25) !important;
    }
    div[data-testid="stMetric"] label {
        color: #94A3B8 !important;
        font-weight: 600 !important;
    }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #F8FAFC !important;
        font-weight: 700 !important;
    }

    /* Sol Yan Menü Özelleştirme */
    section[data-testid="stSidebar"] {
        background: rgba(15, 23, 42, 0.98) !important;
        border-right: 1px solid rgba(255, 255, 255, 0.08) !important;
    }
    section[data-testid="stSidebar"] label {
        color: #F8FAFC !important;
    }
    
    /* Primary Butonlar */
    .stButton > button {
        background: linear-gradient(135deg, #0EA5E9 0%, #0284C7 100%) !important;
        color: #FFFFFF !important;
        font-weight: 700 !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 12px 24px !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 15px rgba(14, 165, 233, 0.3) !important;
    }
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(14, 165, 233, 0.5) !important;
    }

    /* Header Banner */
    .header-banner {
        background: linear-gradient(90deg, rgba(14, 165, 233, 0.18), rgba(236, 72, 153, 0.18));
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 16px;
        padding: 24px;
        margin-top: 10px;
        margin-bottom: 24px;
    }

    /* Widget Etiketleri (Input, Selectbox vb. üstündeki yazılar - Yüksek Kontrast) */
    label, div[data-testid="stWidgetLabel"] p, .stTextInput label, .stSelectbox label, .stNumberInput label, .stSlider label {
        color: #E2E8F0 !important;
        font-weight: 600 !important;
        font-size: 0.96rem !important;
        letter-spacing: 0.2px;
    }
</style>
""", unsafe_allow_html=True)

# Üst Başlık Banner (Sistem aktif yazısı silindi)
st.markdown("""
<div class="header-banner">
    <h1 style="margin:0; font-size: 2.3em; font-weight: 700; background: linear-gradient(90deg, #38BDF8, #818CF8, #F472B6); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">⚡ FinTak - Finans Takip</h1>
    <p style="margin:6px 0 0 0; color: #CBD5E1; font-size: 1.05em;">Otonom Risk Analizi, Yapay Zeka Destekli Piyasa Özeti & Akıllı Karar Motoru</p>
</div>
""", unsafe_allow_html=True)

# Sol Yan Menü Navigasyonu (Footer ekibi yazısı silindi)
st.sidebar.markdown("""
<div style="padding: 10px 0 15px 0;">
    <h2 style="color: #38BDF8; margin:0; font-size:1.6em;">🎛️ FinTak Panel</h2>
</div>
""", unsafe_allow_html=True)

secim = st.sidebar.radio(
    "Çalıştırılacak Modülü Seçin:",
    [
        "📈 1. Piyasa & LLM Haber Analizi",
        "🏦 2. Kredi Risk ve Otonom Aksiyon",
        "💱 3. Canlı Döviz ve Kur Analizi"
    ]
)

st.sidebar.markdown("---")
# Opsiyonel API Giriş Alanı
api_key_girdisi = st.sidebar.text_input(
    "🔑 Kendi Gemini API Anahtarınız (Opsiyonel):", 
    type="password", 
    help="Boş bırakılırsa sistemin gömülü API anahtarı kullanılır."
)

# Eğer kullanıcı arayüzden bir anahtar girdiyse, sistemin çevre değişkenini eziyoruz
if api_key_girdisi:
    os.environ["GEMINI_API_KEY"] = api_key_girdisi

# Modül Yönlendirmeleri
if secim == "📈 1. Piyasa & LLM Haber Analizi":
    modul_finans.calistir()
elif secim == "🏦 2. Kredi Risk ve Otonom Aksiyon":
    modul_kredi.calistir()
elif secim == "💱 3. Canlı Döviz ve Kur Analizi":
    modul_kur_takibi.calistir()