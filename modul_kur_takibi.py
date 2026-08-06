import streamlit as st
import pandas as pd
import yfinance as yf
import os
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

from finans_veri import grafik_ozeti_hazirla, varlik_profili_cek
from finans_haber import akilli_haber_cek
from finans_analiz import yerel_model_analiz, llm_ozeti_uret


BASE_MAP = {
    "Dolar (USD)": "USD", 
    "Euro (EUR)": "EUR", 
    "Sterlin (GBP)": "GBP", 
    "İsviçre Frangı (CHF)": "CHF", 
    "Japon Yeni (JPY)": "JPY", 
    "Ons Altın (XAU)": "XAU", 
    "Ons Gümüş (XAG)": "XAG", 
    "Brent Petrol": "BZ", 
    "Ham Petrol (WTI)": "CL", 
    "Bitcoin (BTC)": "BTC", 
    "Ethereum (ETH)": "ETH", 
    "BIST 100 Endeksi": "XU100.IS", 
    "S&P 500 Endeksi": "^GSPC",
    "NASDAQ Endeksi": "^IXIC",
    "✏️ Özel (Elle Gir)": "CUSTOM"
}

QUOTE_MAP = {
    "TL (TRY)": "TRY", 
    "Dolar (USD)": "USD", 
    "Euro (EUR)": "EUR", 
    "(Kıyaslama Yok - Sabit)": "",
    "✏️ Özel (Elle Gir)": "CUSTOM"
}

def sembol_olustur(b, q, custom_b, custom_q):
    b_val = custom_b if b == "CUSTOM" else b
    q_val = custom_q if q == "CUSTOM" else q
    
    b_val = b_val.upper().strip()
    q_val = q_val.upper().strip()
    
    if q_val == "": 
        if b_val == "XAU": return "GC=F"
        if b_val == "XAG": return "SI=F"
        if b_val == "BZ": return "BZ=F"
        if b_val == "CL": return "CL=F"
        if b_val in ["USD", "EUR", "GBP", "CHF", "JPY"]: return f"{b_val}USD=X"
        return b_val
        
    if b_val in ["BTC", "ETH"]: 
        return f"{b_val}-{q_val}"
        
    if b_val == "XAU" and q_val == "USD": return "GC=F"
    if b_val == "XAG" and q_val == "USD": return "SI=F"
    if b_val == "BZ" and q_val == "USD": return "BZ=F"
    if b_val == "CL" and q_val == "USD": return "CL=F"
    
    return f"{b_val}{q_val}=X"


def calistir():
    st.markdown("""
    <div style="background: rgba(30, 41, 59, 0.85); border: 1px solid rgba(255,255,255,0.12); border-radius: 14px; padding: 20px; margin-bottom: 20px;">
        <h2 style="margin-top:0; color:#38BDF8; font-size: 1.8em;">💱 Dinamik Kur Karşılaştırma</h2>
        <p style="color:#CBD5E1; margin-bottom:0; font-size:0.95em;">1. ve 2. değişkeni (örn: USD ve TRY) seçerek kendi paritelerinizi oluşturun. Sınırsız sayıda varlık ekleyip ortak grafikte kıyaslayabilirsiniz.</p>
    </div>
    """, unsafe_allow_html=True)

    if "kur_satirlari" not in st.session_state:
        st.session_state.kur_satirlari = [{"base": "Dolar (USD)", "quote": "TL (TRY)", "custom_base": "", "custom_quote": ""}]

    st.markdown("#### 📌 Karşılaştırmaları Oluşturun")
    
    silinecek_idx = None
    for idx, satir in enumerate(st.session_state.kur_satirlari):
        col_del, col_base, col_quote = st.columns([0.5, 3, 3])
        
        with col_del:
            st.markdown("<br>", unsafe_allow_html=True)
            if idx == 0:
                st.button("➖", key=f"del_{idx}", disabled=True)
            else:
                if st.button("➖", key=f"del_{idx}"):
                    silinecek_idx = idx
        
        with col_base:
            secilen_base_key = st.selectbox(
                f"{idx+1}. Varlık 1. Değer (Ana)", 
                list(BASE_MAP.keys()), 
                index=list(BASE_MAP.keys()).index(satir["base"]),
                key=f"base_sel_{idx}"
            )
            st.session_state.kur_satirlari[idx]["base"] = secilen_base_key
            
            if BASE_MAP[secilen_base_key] == "CUSTOM":
                custom_b = st.text_input("Sembol Girin (Örn: AAPL)", value=satir["custom_base"], key=f"cb_{idx}")
                st.session_state.kur_satirlari[idx]["custom_base"] = custom_b
            
        with col_quote:
            secilen_quote_key = st.selectbox(
                f"{idx+1}. Varlık 2. Değer (Kıyas)", 
                list(QUOTE_MAP.keys()), 
                index=list(QUOTE_MAP.keys()).index(satir["quote"]),
                key=f"quote_sel_{idx}"
            )
            st.session_state.kur_satirlari[idx]["quote"] = secilen_quote_key
            
            if QUOTE_MAP[secilen_quote_key] == "CUSTOM":
                custom_q = st.text_input("Kıyas Sembolü (Örn: TRY)", value=satir["custom_quote"], key=f"cq_{idx}")
                st.session_state.kur_satirlari[idx]["custom_quote"] = custom_q
            
    if silinecek_idx is not None:
        st.session_state.kur_satirlari.pop(silinecek_idx)
        st.rerun()

    if st.button("➕ Yeni Karşılaştırma Ekle", type="secondary"):
        st.session_state.kur_satirlari.append({"base": "Euro (EUR)", "quote": "TL (TRY)", "custom_base": "", "custom_quote": ""})
        st.rerun()
        
    st.markdown("---")
    
    col_periyot, col_model, _ = st.columns([1, 1.5, 1])
    with col_periyot:
        periyot = st.selectbox("📅 Grafik Periyodu:", ["1mo", "3mo", "6mo", "1y", "5y"], index=2)
    with col_model:
        model_secim = st.radio("🧠 Analiz Motoru:", ["🌐 Google AI (Gemini)", "⚙️ Yerel Model (ML)"], horizontal=True)

    if st.button("🚀 Çoklu Kıyaslama Analizini Başlat", type="primary", use_container_width=True):
        
        with st.spinner("Tüm varlıkların verileri çekiliyor..."):
            df_dict = {}
            for satir in st.session_state.kur_satirlari:
                b_key = satir["base"]
                q_key = satir["quote"]
                b_val = BASE_MAP[b_key]
                q_val = QUOTE_MAP[q_key]
                
                sembol = sembol_olustur(b_val, q_val, satir["custom_base"], satir["custom_quote"])
                if not sembol:
                    continue
                    
                if q_val == "":
                    etiket = b_key.split('(')[0].strip() if b_val != "CUSTOM" else satir["custom_base"]
                else:
                    lbl1 = b_key.split('(')[0].strip() if b_val != "CUSTOM" else satir["custom_base"]
                    lbl2 = q_key.split('(')[0].strip() if q_val != "CUSTOM" else satir["custom_quote"]
                    etiket = f"{lbl1}/{lbl2}"
                
                df = yf.Ticker(sembol).history(period=periyot)
                if not df.empty:
                    # Kripto 7/24, Hisse 5 gün olunca concat düzgün çalışsın diye zamanı sıfırlayıp tarihe indirgiyoruz
                    df.index = pd.to_datetime(df.index.tz_localize(None).date)
                    df_dict[etiket] = (df, sembol)
            
            if not df_dict:
                st.error("Oluşturulan varlıkların hiçbiri için veri çekilemedi. (Örn: Geçersiz bir çapraz kur seçmiş olabilirsiniz)")
                return
            
            st.markdown("---")
            st.markdown("### 📈 Ortak Kıyaslama Grafiği (Gerçek Fiyatlar)")
            st.markdown("<p style='color: #94A3B8; font-size: 0.9em; margin-top: -10px;'>Seçtiğiniz varlıkların periyot içerisindeki gerçek ham fiyat hareketleri.</p>", unsafe_allow_html=True)
            
            combined_df_list = []
            for etiket, (df, _) in df_dict.items():
                temp_df = df[['Close']].rename(columns={'Close': etiket})
                combined_df_list.append(temp_df)
                
            combined_data = pd.concat(combined_df_list, axis=1)
            # DataFrame'leri birleştir (ffill ile NaN'lari doldurarak grafikteki kaymalari onle)
            combined_data = combined_data.ffill().bfill() 
            
            st.line_chart(combined_data, height=450)
            
            st.markdown("---")
            st.markdown("### 🔍 Bireysel Varlık Detayları")
            
            cols = st.columns(2)
            
            for idx, etiket in enumerate(df_dict.keys()):
                df_varlik, sembol = df_dict[etiket]
                col = cols[idx % 2]
                
                with col:
                    with st.container(border=True):
                        st.markdown(f"#### 📊 {etiket}")
                        st.area_chart(df_varlik['Close'], height=220)
                        
                        grafik_ozeti = grafik_ozeti_hazirla(df_varlik, periyot)
                        profil = varlik_profili_cek(sembol)
                        haberler = akilli_haber_cek(sembol, profil, min_ilgililik=0.0)
                        
                        m1, m2, m3 = st.columns(3)
                        m1.metric("Anlık", f"{grafik_ozeti['son_fiyat']:,.2f}", f"{grafik_ozeti['degisim_pct']:+.2f}%")
                        m2.metric("Zirve", f"{grafik_ozeti['en_yuksek']:,.2f}")
                        m3.metric("RSI", f"{grafik_ozeti.get('rsi', 0):.1f}")
                        
                        if haberler:
                            st.markdown("**📰 Son Haberler:**")
                            for h in haberler[:2]:
                                st.markdown(f"<div style='font-size:0.85em; margin-bottom:5px;'>• <a href='{h['url']}' target='_blank' style='color: #60A5FA; text-decoration: none;'>{h['baslik']}</a></div>", unsafe_allow_html=True)
                        
                        st.markdown("<hr style='margin: 10px 0; opacity: 0.2;'>", unsafe_allow_html=True)
                        
                        if model_secim == "🌐 Google AI (Gemini)":
                            with st.expander("🤖 Gemini AI Makroekonomik Raporu", expanded=False):
                                api_key = os.getenv("GEMINI_API_KEY", "")
                                ozet, hata = llm_ozeti_uret(api_key, etiket, grafik_ozeti, haberler, profil)
                                if hata:
                                    st.warning(ozet)
                                else:
                                    st.markdown(f"<div style='font-size:0.9em;'>{ozet}</div>", unsafe_allow_html=True)
                        else:
                            with st.expander("⚙️ Yerel Model Raporu", expanded=False):
                                rapor, hata = yerel_model_analiz(haberler, grafik_ozeti, profil)
                                if hata:
                                    st.warning(hata)
                                else:
                                    st.markdown(f"<div style='font-size:0.9em;'>{rapor}</div>", unsafe_allow_html=True)
