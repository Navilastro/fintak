import streamlit as st
import pandas as pd
import pickle
import os
import unicodedata
from reportlab.pdfgen import canvas
from io import BytesIO

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def turkce_temizle(metin):
    """ReportLab PDF basımında karakter hatası yaşamamak için ASCII temizliği."""
    harf_harf = {
        'ç': 'c', 'Ç': 'C', 'ğ': 'g', 'Ğ': 'G', 'ı': 'i', 'İ': 'I',
        'ö': 'o', 'Ö': 'O', 'ş': 's', 'Ş': 'S', 'ü': 'u', 'Ü': 'U'
    }
    for k, v in harf_harf.items():
        metin = metin.replace(k, v)
    return unicodedata.normalize('NFKD', metin).encode('ASCII', 'ignore').decode('utf-8')


@st.cache_resource
def model_yukle():
    olasi_yollar = [
        os.path.join(BASE_DIR, "kredi_risk_modeli.pkl"),
        os.path.join(BASE_DIR, "model_egitimi", "kredi_risk_modeli.pkl"),
        "kredi_risk_modeli.pkl"
    ]
    for dosya_adi in olasi_yollar:
        if os.path.exists(dosya_adi):
            with open(dosya_adi, "rb") as f:
                veri = pickle.load(f)
            return veri['model'], veri['features']
    return None, None


def pdf_olustur(isim, yas, gelir, kredi, faiz, sonuc_metni):
    buffer = BytesIO()
    p = canvas.Canvas(buffer)
    
    # PDF içeriklerini ASCII güvenli yapıyoruz
    p.setFont("Helvetica-Bold", 14)
    p.drawString(100, 800, turkce_temizle("AkHeYo - Kurumsal Kredi Risk Analiz Raporu"))
    p.setFont("Helvetica", 10)
    p.drawString(100, 785, "=" * 65)
    
    p.drawString(100, 755, f"Musteri Ad Soyad: {turkce_temizle(isim)}")
    p.drawString(100, 735, f"Yas: {yas} | Yillik Gelir: {gelir:,.2f} TL")
    p.drawString(100, 715, f"Talep Edilen Kredi Tutari: {kredi:,.2f} TL")
    p.drawString(100, 695, f"Uygulanan Faiz Orani: %{faiz:.2f}")
    p.drawString(100, 675, f"Kredi / Gelir Orani: %{(kredi/gelir)*100:.1f}")
    
    p.drawString(100, 645, "-" * 65)
    p.setFont("Helvetica-Bold", 12)
    p.drawString(100, 625, "MODEL ANALIZ SONUCU:")
    p.setFont("Helvetica", 11)
    p.drawString(100, 605, turkce_temizle(sonuc_metni))
    
    p.showPage()
    p.save()
    buffer.seek(0)
    return buffer


def calistir():
    st.markdown("""
    <div class="custom-card">
        <h2 style="margin-top:0; color:#FF007F;">🏦 Kredi Risk ve Otonom Karar Motoru</h2>
        <p style="color:#A0AEC0;">Scikit-Learn Random Forest algoritması ile kredi başvurularının risk skorunu değerlendirin ve otonom finansal aksiyon planları alın.</p>
    </div>
    """, unsafe_allow_html=True)

    model, ozellikler = model_yukle()

    if model is None:
        st.error("⚠️ 'kredi_risk_modeli.pkl' dosyası bulunamadı! Lütfen önce `python model_egitimi/model.py` komutuyla modeli eğitin.")
        return

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("##### 👤 Başvuru Sahibi Bilgileri")
        isim = st.text_input("Müşteri Ad Soyad:", "Ahmet Yılmaz")
        yas = st.slider("Yaş", 18, 75, 32)
        gelir = st.number_input("Yıllık Gelir (TL)", 10000, 2000000, 120000, step=5000)
        calisma_suresi = st.slider("Çalışma Süresi (Yıl)", 0, 40, 6)

    with col2:
        st.markdown("##### 📋 Kredi Detayları")
        kredi_miktari = st.number_input("Talep Edilen Kredi (TL)", 5000, 1000000, 45000, step=5000)
        faiz = st.slider("Faiz Oranı (%)", 5.0, 35.0, 14.5, step=0.5)
        kredi_gecmisi = st.slider("Kredi Geçmişi Süresi (Yıl)", 1, 30, 5)

    oran = kredi_miktari / gelir if gelir > 0 else 0

    st.markdown("<br>", unsafe_allow_html=True)
    m1, m2 = st.columns(2)
    with m1:
        st.metric("Kredi / Gelir Oranı", f"%{oran*100:.1f}")
    with m2:
        st.metric("Tahmini Aylık Taksit (12 Ay)", f"{(kredi_miktari * (1 + faiz/100)) / 12:,.2f} TL")

    st.markdown("<br>", unsafe_allow_html=True)

    if st.button("🚀 Risk Analizini Gerçekleştir", type="primary", use_container_width=True):
        # Özellik hizalama
        girdi_dict = {
            'person_age': yas,
            'person_income': gelir,
            'person_emp_length': calisma_suresi,
            'loan_amnt': kredi_miktari,
            'loan_int_rate': faiz,
            'loan_percent_income': oran,
            'cb_person_cred_hist_length': kredi_gecmisi
        }
        
        # DataFrame sıralaması pkl ozellikler listesine birebir uyduruluyor
        girdi = pd.DataFrame([[girdi_dict.get(col, 0) for col in ozellikler]], columns=ozellikler)
        
        tahmin = model.predict(girdi)[0]
        olasilik = model.predict_proba(girdi)[0] if hasattr(model, 'predict_proba') else [0.5, 0.5]
        risk_skoru = olasilik[1] * 100

        st.markdown("<br>", unsafe_allow_html=True)

        if tahmin == 1:
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, rgba(255,0,127,0.15), rgba(255,75,75,0.05)); border: 1px solid #FF007F; border-radius: 12px; padding: 20px;">
                <h3 style="color:#FF007F; margin-top:0;">❌ KREDİ TAHsis REDDEDİLDİ (YÜKSEK RİSK)</h3>
                <p><strong>Basel III Kriterleri / PD (Temerrüt Olasılığı):</strong> %{risk_skoru:.1f}</p>
                <p>💡 <strong>Risk Yönetimi Aksiyon Planı:</strong> Talep edilen {kredi_miktari:,.2f} TL tutarı, mevcut LTV (Kredi/Değer) ve DTI (Borç/Gelir) rasyolarını bozmaktadır. Otonom güvenli tahsis limiti: <strong>{kredi_miktari * 0.65:,.2f} TL</strong> olarak revize edilmelidir.</p>
            </div>
            """, unsafe_allow_html=True)
            sonuc_metni = f"RED (Basel III Uyumsuz) - Temerrut Olasiligi (PD): %{risk_skoru:.1f}. Onerilen Guvenli Limit: {kredi_miktari * 0.65:,.2f} TL"
        else:
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, rgba(0,242,254,0.15), rgba(79,172,254,0.05)); border: 1px solid #00F2FE; border-radius: 12px; padding: 20px;">
                <h3 style="color:#00F2FE; margin-top:0;">✅ KREDİ TAHSİS ONAYLANDI (DÜŞÜK RİSK)</h3>
                <p><strong>Basel III Kriterleri / PD (Temerrüt Olasılığı):</strong> %{risk_skoru:.1f}</p>
                <p>🎉 Finansal rasyolar (DTI) kredi politikalarına ve risk tolerans limitlerine (Risk Appetite) uygundur.</p>
            </div>
            """, unsafe_allow_html=True)
            sonuc_metni = f"ONAYLANDI (Basel III Uyumlu) - Temerrut Olasiligi (PD): %{risk_skoru:.1f}. Finansal rasyolar guvenli."

        st.markdown("<br>", unsafe_allow_html=True)
        pdf_dosyasi = pdf_olustur(isim, yas, gelir, kredi_miktari, faiz, sonuc_metni)
        st.download_button(
            label="📄 Kurumsal Analiz Raporunu İndir (PDF)",
            data=pdf_dosyasi,
            file_name=f"AkHeYo_Rapor_{isim.replace(' ', '_')}.pdf",
            mime="application/pdf",
            use_container_width=True
        )