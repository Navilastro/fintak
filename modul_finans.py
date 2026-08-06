import os
import streamlit as st
import pandas as pd
import yfinance as yf
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

# Alt moduller
from finans_veri import (
    PERIYOT_MAP, POPULE_VARLIKLAR, BORSA_SUFFIXLERI,
    piyasa_verisi_cek, varlik_profili_cek, grafik_ozeti_hazirla
)
from finans_haber import (
    akilli_haber_cek, duyarlilik_analizi
)
from finans_analiz import (
    yerel_model_analiz, llm_ozeti_uret,
    haber_icerik_ozetle_gemini, haber_icerik_ozetle_yerel
)

def calistir():
    st.markdown("""
    <div style="background: rgba(30, 41, 59, 0.85); border: 1px solid rgba(255,255,255,0.12); border-radius: 14px; padding: 20px; margin-bottom: 20px;">
        <h2 style="margin-top:0; color:#38BDF8; font-size: 1.8em;">📊 Finansal Analiz & Portföy Yönetimi</h2>
        <p style="color:#CBD5E1; margin-bottom:0; font-size:0.95em;">Piyasaları yapay zeka ile analiz edin ve kişisel portföyünüzün kâr/zarar durumunu anlık olarak takip edip yorumlatın.</p>
    </div>
    """, unsafe_allow_html=True)

    # st.tabs ile sekmeleri olusturuyoruz
    tab1, tab2 = st.tabs(["📊 Piyasa ve Haber Analizi", "💼 Portföy Yönetimi"])

    with tab1:
        _tab_piyasa_analizi()

    with tab2:
        _tab_portfoy_yonetimi()


#  TAB 1: Piyasa ve Haber Analizi
def _tab_piyasa_analizi():
    c_kategori, c_secim, c_custom, col_periyot, col_model = st.columns([1.2, 1.4, 1.0, 1.0, 1.2])

    with c_kategori:
        kategori_label = st.selectbox(
            "📂 Kategori:",
            list(POPULE_VARLIKLAR.keys()),
            index=0
        )
    with c_secim:
        secilen_label = st.selectbox(
            "📋 Varlık:",
            list(POPULE_VARLIKLAR[kategori_label].keys()),
            index=0
        )
        secilen_kod = POPULE_VARLIKLAR[kategori_label][secilen_label]

    with c_custom:
        if secilen_kod == "CUSTOM":
            hisse_girdi = st.text_input("🔍 Sembol (Örn: GARAN):", "GARAN")
        else:
            hisse_girdi = st.text_input("🔍 Sembol:", secilen_kod)

    with col_periyot:
        periyot_label = st.selectbox(
            "📅 Zaman Aralığı:",
            list(PERIYOT_MAP.keys()),
            index=1
        )

    with col_model:
        model_secim = st.radio(
            "🧠 Analiz Motoru:",
            ["🌐 Google AI (Gemini)", "⚙️ Yerel Model (ML)"],
            index=0,
            help="Gemini: LLM tabanlı analiz. Yerel: ML model tabanlı analiz."
        )

    period_code = PERIYOT_MAP[periyot_label]

    st.markdown("""
    <div style="font-size:0.82em; color:#94A3B8; margin-top:-10px; margin-bottom:15px;">
        💡 <b>İpucu:</b> BIST → <code>.IS</code>, XETRA → <code>.DE</code>, Kripto → <code>-USD</code>, Döviz → <code>=X</code>
    </div>
    """, unsafe_allow_html=True)

    if st.button("🚀 Canlı Verilerle Analizi Başlat", type="primary", use_container_width=True):
        _analiz_baslat(hisse_girdi, period_code, periyot_label, model_secim)


#  TAB 2: Portföy Yönetimi
def _tab_portfoy_yonetimi():
    if "portfoy" not in st.session_state:
        st.session_state.portfoy = {
            "THYAO.IS": {"adet": 100, "maliyet": 250.0},
            "GLDTR.IS": {"adet": 500, "maliyet": 25.0}
        }
    
    # Canlı fiyatlari cek ve sakla
    if "canli_fiyatlar" not in st.session_state:
        st.session_state.canli_fiyatlar = {}

    col_btn, col_empty = st.columns([1, 4])
    with col_btn:
        if st.button("🔄 Canlı Verileri Yenile", use_container_width=True):
            # Portfoydeki her hisse icin fiyat guncelle
            with st.spinner("Anlık fiyatlar çekiliyor..."):
                for sembol in st.session_state.portfoy.keys():
                    try:
                        ticker = yf.Ticker(sembol)
                        fiyat = ticker.history(period="1d")['Close'].iloc[-1]
                        st.session_state.canli_fiyatlar[sembol] = float(fiyat)
                    except:
                        pass
                st.success("Veriler güncellendi!")

    st.markdown("---")
    
    col_form, col_metrics = st.columns([1, 2.5])
    
    with col_form:
        st.markdown("### ➕ Varlık Ekle")
        import datetime
        
        yeni_sembol = st.text_input("Sembol (Örn: AAPL, BTC-USD)", placeholder="THYAO.IS").upper().strip()
        yeni_adet = st.number_input("Adet", min_value=0.01, value=10.0)
        
        st.markdown("##### Maliyet Belirleme")
        maliyet_kaynagi = st.selectbox("Maliyeti nasıl girmek istersiniz?", ["Tarihe Göre Otomatik (Geçmiş Fiyatı Çek)", "Elle Gir"])
        
        if "Tarihe Göre" in maliyet_kaynagi:
            alim_tarihi = st.date_input("Alım Tarihi Seçin", value="today")
            yeni_maliyet_elle = 0.0
        else:
            yeni_maliyet_elle = st.number_input("Birim Maliyet", min_value=0.00, value=100.0)
            alim_tarihi = None
            
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("Varlığı Ekle", type="primary", use_container_width=True):
            if not yeni_sembol:
                st.error("Lütfen bir sembol girin.")
            else:
                with st.spinner("Sembol ve fiyat verisi doğrulanıyor..."):
                    try:
                        # 1. Anlik fiyati dogrula
                        df_anlik, gercek_sembol, hata = piyasa_verisi_cek(yeni_sembol, "1d")
                        if df_anlik is None or df_anlik.empty:
                            st.error(f"⚠️ '{yeni_sembol}' borsada bulunamadı. Lütfen geçerli bir Yahoo Finance sembolü girin (Örn: AAPL, THYAO).")
                        else:
                            yeni_sembol = gercek_sembol # eger GLDTR yazildiysa GLDTR.IS olarak duzeltir
                            anlik_fiyat = df_anlik['Close'].iloc[-1]
                            
                            # 2. Maliyeti belirle
                            hesaplanan_maliyet = yeni_maliyet_elle
                            if "Tarihe Göre" in maliyet_kaynagi:
                                start_date = alim_tarihi - datetime.timedelta(days=5)
                                end_date = alim_tarihi + datetime.timedelta(days=1)
                                df_gecmis = yf.Ticker(yeni_sembol).history(start=start_date, end=end_date)
                                
                                if not df_gecmis.empty:
                                    hesaplanan_maliyet = df_gecmis['Close'].iloc[-1]
                                else:
                                    st.warning(f"⚠️ {alim_tarihi} tarihi için geçmiş fiyat bulunamadı. O gün borsa kapalı veya verisi eksik olabilir.")
                            
                            st.session_state.portfoy[yeni_sembol] = {"adet": float(yeni_adet), "maliyet": float(hesaplanan_maliyet)}
                            st.session_state.canli_fiyatlar[yeni_sembol] = float(anlik_fiyat)
                            st.success(f"✅ {yeni_sembol} portföye eklendi. Maliyet: {hesaplanan_maliyet:,.2f}")
                            st.rerun() # Guncelleme bitince UI'yi tazelemek icin
                    except Exception as e:
                        st.error(f"⚠️ Sembol eklenirken hata oluştu: {e}")

    with col_metrics:
        st.markdown("### 📈 Portföy Durumu")
        if not st.session_state.portfoy:
            st.info("Portföyünüz şu an boş. Sol taraftan varlık ekleyebilirsiniz.")
        else:
            # Metrik Kartlari
            kcols = st.columns(3)
            idx = 0
            
            toplam_portfoy_maliyeti = 0.0
            toplam_portfoy_degeri = 0.0
            
            tablo_verisi = []
            
            for sembol, veri in st.session_state.portfoy.items():
                adet = veri["adet"]
                maliyet = veri["maliyet"]
                
                if sembol not in st.session_state.canli_fiyatlar:
                    try:
                        fiyat = yf.Ticker(sembol).history(period="1d")['Close'].iloc[-1]
                        st.session_state.canli_fiyatlar[sembol] = float(fiyat)
                    except:
                        st.session_state.canli_fiyatlar[sembol] = maliyet # Fallback
                
                anlik_fiyat = st.session_state.canli_fiyatlar[sembol]
                
                varlik_maliyeti = adet * maliyet
                varlik_degeri = adet * anlik_fiyat
                k_z_tl = varlik_degeri - varlik_maliyeti
                k_z_yuzde = (anlik_fiyat / maliyet - 1) * 100
                
                toplam_portfoy_maliyeti += varlik_maliyeti
                toplam_portfoy_degeri += varlik_degeri
                
                tablo_verisi.append({
                    "Sembol": sembol,
                    "Adet": f"{adet:,.2f}",
                    "Maliyet": f"{maliyet:,.2f}",
                    "Anlık Fiyat": f"{anlik_fiyat:,.2f}",
                    "Toplam Değer": f"{varlik_degeri:,.2f}",
                    "Kâr/Zarar (%)": f"{k_z_yuzde:+.2f}%",
                    "Net Kâr/Zarar": f"{k_z_tl:+,.2f}"
                })
                
                # Kart cizimi (her sirada 3 kart)
                with kcols[idx % 3]:
                    delta_renk = "normal" if k_z_yuzde >= 0 else "inverse"
                    st.metric(sembol, f"{anlik_fiyat:,.2f}", f"{k_z_yuzde:+.2f}% ({k_z_tl:+,.0f})", delta_color=delta_renk)
                idx += 1
            
            st.markdown("---")
            st.markdown("#### 📋 Özet Tablo")
            
            # Custom tablo headerlari
            h1, h2, h3, h4, h5, h6, h7 = st.columns([1.5, 1, 1, 1, 1.2, 1, 0.5])
            h1.markdown("**Sembol**")
            h2.markdown("**Adet**")
            h3.markdown("**Maliyet**")
            h4.markdown("**Anlık F.**")
            h5.markdown("**Değer**")
            h6.markdown("**K/Z (%)**")
            h7.markdown("**İşlem**")
            st.markdown("<hr style='margin-top:2px; margin-bottom:10px;'>", unsafe_allow_html=True)
            
            for v in tablo_verisi:
                c1, c2, c3, c4, c5, c6, c7 = st.columns([1.5, 1, 1, 1, 1.2, 1, 0.5])
                c1.write(f"**{v['Sembol']}**")
                c2.write(v['Adet'])
                c3.write(v['Maliyet'])
                c4.write(v['Anlık Fiyat'])
                c5.write(v['Toplam Değer'])
                
                renk = "#10B981" if "+" in v['Kâr/Zarar (%)'] else "#EF4444"
                c6.markdown(f"<span style='color:{renk}; font-weight:600;'>{v['Kâr/Zarar (%)']}</span>", unsafe_allow_html=True)
                
                if c7.button("❌", key=f"del_{v['Sembol']}", help=f"{v['Sembol']} sil"):
                    del st.session_state.portfoy[v['Sembol']]
                    st.rerun()
            
            # Portfoy Toplam Metrikleri
            genel_k_z_tl = toplam_portfoy_degeri - toplam_portfoy_maliyeti
            genel_k_z_yuzde = (toplam_portfoy_degeri / toplam_portfoy_maliyeti - 1) * 100 if toplam_portfoy_maliyeti > 0 else 0
            
            st.markdown(f"""
            <div style="background: rgba(15, 23, 42, 0.8); border: 1px solid #38BDF8; padding: 15px; border-radius: 8px; text-align: center; margin-top: 10px;">
                <h4 style="margin: 0; color: #E2E8F0;">Toplam Portföy Değeri: <span style="color:#38BDF8;">{toplam_portfoy_degeri:,.2f}</span></h4>
                <p style="margin: 5px 0 0 0; color: {'#10B981' if genel_k_z_tl >= 0 else '#EF4444'}; font-weight: 600;">
                    Net Kâr / Zarar: {genel_k_z_tl:+,.2f} ({genel_k_z_yuzde:+.2f}%)
                </p>
            </div>
            """, unsafe_allow_html=True)
            
            # AI Yorum Butonu
            st.markdown("<br>", unsafe_allow_html=True)
            
            model_secim_portfoy = st.radio("🤖 Danışman Motoru:", ["🌐 Google AI (Gemini)", "⚙️ Yerel Model (Özet)"], horizontal=True)
            
            if st.button("🤖 Portföyümü Yorumla", type="primary", use_container_width=True):
                portfoy_rapor_metni = f"Toplam Portföy Maliyeti: {toplam_portfoy_maliyeti:.2f}\nToplam Portföy Değeri: {toplam_portfoy_degeri:.2f}\nGenel Kâr/Zarar: %{genel_k_z_yuzde:.2f}\n\nVarlık Detayları:\n"
                for v in tablo_verisi:
                    portfoy_rapor_metni += f"- {v['Sembol']}: Maliyet {v['Maliyet']}, Anlık {v['Anlık Fiyat']}, Kâr/Zarar {v['Kâr/Zarar (%)']}\n"

                if model_secim_portfoy == "🌐 Google AI (Gemini)":
                    with st.spinner("Gemini Portföyünüzü Analiz Ediyor..."):
                        api_key = os.getenv("GEMINI_API_KEY", "")
                        if not api_key:
                            st.error("⚠️ Gemini API Anahtarı bulunamadı.")
                        else:
                            try:
                                genai.configure(api_key=api_key)
                                model = genai.GenerativeModel('gemini-1.5-flash')
                                prompt = f"""
                                {portfoy_rapor_metni}
                                
                                Güncel birkaç yıllık trend, günümüz dünyanın durumu, haberler ve olası gelişmeleri göz önünde bulundurarak: Portföy risk dağılımım nasıl? Kârda olan hisseler/varlıklar için realize (satış) tavsiyelerin neler, zararda olanlar için ne yapılmalı?
                                """
                                response = model.generate_content(prompt)
                                st.markdown(f"""
                                <div style="background: rgba(15, 23, 42, 0.95); border: 1px solid #38BDF8; border-radius: 12px; padding: 18px; color: #F8FAFC; box-shadow: 0 4px 15px rgba(56,189,248,0.1);">
                                    <h4 style="color:#38BDF8; margin-top:0;">🤖 Portföy Danışmanlık Raporu</h4>
                                    <div style="font-size:0.95em; line-height:1.6;">{response.text.replace(chr(10), '<br>')}</div>
                                </div>
                                """, unsafe_allow_html=True)
                            except Exception as e:
                                st.error(f"Gemini hatası: {e}")
                else:
                    with st.spinner("Yerel Uzman Sistem Portföyünüzü Analiz Ediyor..."):
                        # --- Yerel Kural Tabanlı Uzman Sistem (Expert System) ---
                        cesitlilik_uyarisi = ""
                        varlik_sayisi = len(tablo_verisi)
                        
                        if varlik_sayisi == 0:
                            cesitlilik_uyarisi = "Portföyünüz boş."
                        else:
                            if varlik_sayisi == 1:
                                cesitlilik_uyarisi = "⚠️ **Yüksek Konsantrasyon Riski:** Tüm sermayeniz tek bir varlığa yatırılmış. Çeşitlendirme yapmanız önerilir."
                            elif varlik_sayisi <= 3:
                                cesitlilik_uyarisi = "🟡 **Kısmi Çeşitlendirme:** Varlık sayısı az, sektörel çeşitlilik artırılabilir."
                            else:
                                cesitlilik_uyarisi = "✅ **İyi Çeşitlendirme:** Portföyünüzdeki varlık sayısı risk dağıtımı için yeterli seviyede."
                        
                        kar_uyarilari = []
                        zarar_uyarilari = []
                        
                        for v in tablo_verisi:
                            # Kâr/Zarar yüzdesini float'a cevir (Örn: "+12.50%" -> 12.50)
                            kz_str = v['Kâr/Zarar (%)'].replace('%', '')
                            try:
                                kz_oran = float(kz_str)
                            except:
                                kz_oran = 0.0
                                
                            agirlik = (float(v['Toplam Değer'].replace(',', '')) / toplam_portfoy_degeri) * 100 if toplam_portfoy_degeri > 0 else 0
                            
                            if agirlik > 50 and varlik_sayisi > 1:
                                cesitlilik_uyarisi += f"<br>⚠️ **Ağırlık Riski:** Sermayenizin büyük kısmı (%{agirlik:.1f}) {v['Sembol']} üzerinde yoğunlaşmış."
                                
                            if kz_oran >= 20.0:
                                kar_uyarilari.append(f"<li><b>{v['Sembol']}</b> (%{kz_oran:+.1f}): Kısmi kâr realizasyonu (satış) değerlendirilebilir.</li>")
                            elif kz_oran <= -15.0:
                                zarar_uyarilari.append(f"<li><b>{v['Sembol']}</b> (%{kz_oran:+.1f}): Stop-loss seviyeleri kontrol edilmeli veya trend analizi yapılmalı.</li>")

                        kar_html = f"<ul>{''.join(kar_uyarilari)}</ul>" if kar_uyarilari else "<p>Kritik seviyede kâr realizasyonu gerektiren varlık yok.</p>"
                        zarar_html = f"<ul>{''.join(zarar_uyarilari)}</ul>" if zarar_uyarilari else "<p>Kritik seviyede stop-loss gerektiren varlık yok.</p>"

                        st.markdown(f"""
                        <div style="background: rgba(15, 23, 42, 0.95); border: 1px solid #F472B6; border-radius: 12px; padding: 18px; color: #F8FAFC; box-shadow: 0 4px 15px rgba(244,114,182,0.1);">
                            <h4 style="color:#F472B6; margin-top:0;">⚙️ Yerel Model (Uzman Sistem) Risk Analizi</h4>
                            <p style="font-size: 1.05em; border-bottom: 1px solid #334155; padding-bottom: 10px;">
                                {cesitlilik_uyarisi}
                            </p>
                            <h5 style="color: #10B981; margin-bottom: 5px;">📈 Kâr Realizasyonu Önerileri (> %20 Kâr)</h5>
                            {kar_html}
                            <h5 style="color: #EF4444; margin-bottom: 5px;">📉 Risk Uyarıları (< -%15 Zarar)</h5>
                            {zarar_html}
                            <p style="font-size: 0.85em; color: #94A3B8; margin-top: 15px; border-top: 1px dashed #334155; padding-top: 10px;">
                                <i>Not: Makroekonomik bağlam içeren detaylı stratejik analiz için Gemini (Google AI) motorunu seçmeniz önerilir.</i>
                            </p>
                        </div>
                        """, unsafe_allow_html=True)


#  Mevcut Analiz Motoru (Tab 1) Metotları
def _analiz_baslat(hisse_girdi, period_code, periyot_label, model_secim):
    # 1. Piyasa Verisi
    with st.spinner(f"'{hisse_girdi}' için piyasa verileri çekiliyor..."):
        gecmis_veri, aktif_sembol, hata = piyasa_verisi_cek(hisse_girdi, period_code)
        if hata or gecmis_veri is None or gecmis_veri.empty:
            st.error(hata or f"❌ '{hisse_girdi}' için veri çekilemedi.")
            return

    grafik = grafik_ozeti_hazirla(gecmis_veri, periyot_label)
    if grafik is None:
        st.error(f"❌ '{aktif_sembol}' için yeterli fiyat verisi bulunamadı.")
        return

    # 2. Varlik Profili
    with st.spinner("Varlık profili çıkartılıyor..."):
        profil = varlik_profili_cek(aktif_sembol)

    st.caption(f"Aktif Sembol: **{aktif_sembol}**" +
               (f" | {profil['sektor']} / {profil['endustri']}" if profil.get('sektor') else ""))

    # 3. Metrik Kartlari
    _metrik_kartlari_goster(grafik, periyot_label)

    # 4. Teknik Gosterge Kartlari
    _teknik_kartlar_goster(grafik)

    st.markdown("<br>", unsafe_allow_html=True)

    # 5. Grafik & Haberler
    col_chart, col_news = st.columns([1.5, 1.1])

    with col_chart:
        st.markdown(f"### 📈 Fiyat Hareketi ({aktif_sembol} - {periyot_label})")
        df_plot = gecmis_veri.copy()
        df_plot.index = df_plot.index.tz_localize(None)
        st.line_chart(df_plot['Close'], height=320)

    # Haber cekme
    with col_news:
        st.markdown(f"### 📰 {aktif_sembol} - Akıllı Haber Analizi")
        with st.spinner("Haberler çekiliyor ve filtreleniyor..."):
            haberler = akilli_haber_cek(aktif_sembol, profil)

        if not haberler:
            st.warning(f"⚠️ '{aktif_sembol}' için ilgili haber bulunamadı.")
        else:
            gemini_modu = model_secim == "🌐 Google AI (Gemini)"
            if gemini_modu:
                with st.spinner("Gemini ile haber içerikleri özetleniyor..."):
                    api_key = os.getenv("GEMINI_API_KEY", "")
                    if api_key:
                        haberler = haber_icerik_ozetle_gemini(api_key, haberler, profil)
            else:
                with st.spinner("Yerel model ile haber içerikleri özetleniyor..."):
                    haberler = haber_icerik_ozetle_yerel(haberler)

            _haberleri_goster(haberler)

    st.markdown("<br>", unsafe_allow_html=True)

    # 6. Yapay Zeka Analizi
    if model_secim == "🌐 Google AI (Gemini)":
        _gemini_analiz_goster(aktif_sembol, grafik, haberler, profil)
    else:
        _yerel_analiz_goster(haberler, grafik, profil)


def _metrik_kartlari_goster(grafik, periyot_label):
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Son Kapanış", f"{grafik['son_fiyat']:,.2f}", f"{grafik['degisim_pct']:+.2f}%")
    with m2:
        st.metric(f"{periyot_label} Zirve", f"{grafik['en_yuksek']:,.2f}")
    with m3:
        st.metric(f"{periyot_label} Dip", f"{grafik['en_dusuk']:,.2f}")
    with m4:
        st.metric("Ortalama Hacim", f"{grafik['ort_hacim']:,}")


def _teknik_kartlar_goster(grafik):
    if not any(k in grafik for k in ['rsi', 'bollinger_ust', 'momentum_pct', 'destek1']):
        return
    st.markdown("#### 📏 Teknik Göstergeler")
    t1, t2, t3, t4 = st.columns(4)
    with t1:
        if 'rsi' in grafik:
            st.metric("RSI (14)", f"{grafik['rsi']}", grafik.get('rsi_durum', ''))
    with t2:
        if 'momentum_pct' in grafik:
            st.metric("Momentum (10g)", f"{grafik['momentum_pct']:+.1f}%", grafik.get('momentum_durum', ''))
    with t3:
        if 'destek1' in grafik:
            st.metric("Destek₁", f"{grafik['destek1']:,.2f}")
    with t4:
        if 'direnc1' in grafik:
            st.metric("Direnç₁", f"{grafik['direnc1']:,.2f}")


def _haberleri_goster(haberler):
    filtreli_sayisi = len(haberler)
    st.caption(f"📰 {filtreli_sayisi} ilgili haber bulundu (akıllı filtreleme)")

    for idx, h in enumerate(haberler, 1):
        ikon, etiket, bg_color, border_color = duyarlilik_analizi(h['baslik'])
        kaynak_str = f" - {h['kaynak']}" if h.get('kaynak') else ""
        tarih_str = ""
        if h.get('tarih_gosterim'):
            tarih_str = f" ({h['tarih_gosterim']})"
        elif h.get('tarih'):
            tarih_str = f" ({h['tarih']})"

        ilgililik = h.get('ilgililik_skoru', 0)
        ilgililik_bar = "█" * int(ilgililik * 5)
        ilgililik_str = f"<span style='font-size:0.7em; color:#64748B;'>{ilgililik_bar} {ilgililik:.0%}</span>"

        icerik_html = ""
        if h.get('icerik_ozeti'):
            icerik_html = f'<div style="font-size:0.82em; color:#CBD5E1; margin-top:5px; padding-left:8px; border-left:2px solid #475569;">{h["icerik_ozeti"][:200]}</div>'

        st.markdown(f"""
        <div style="background: {bg_color}; border-left: 4px solid {border_color}; padding: 10px 12px; margin-bottom: 8px; border-radius: 6px; font-size: 0.88em; color: #F8FAFC;">
            <div style="display:flex; justify-content:space-between; margin-bottom: 3px;">
                <strong style="color:#38BDF8;">#{idx}</strong>
                <span style="font-weight:600; color:{border_color};">{ikon} {etiket} {ilgililik_str}</span>
            </div>
            <div>{h['baslik']}</div>
            {icerik_html}
            <div style="font-size:0.78em; color:#94A3B8; margin-top:3px;">{kaynak_str}{tarih_str}</div>
        </div>
        """, unsafe_allow_html=True)


def _gemini_analiz_goster(aktif_sembol, grafik, haberler, profil):
    st.markdown("### 🌐 Google AI (Gemini) Finansal Değerlendirme")
    with st.spinner("Gemini modeli analiz raporu hazırlıyor..."):
        api_key = os.getenv("GEMINI_API_KEY", "")
        ozet, hata = llm_ozeti_uret(api_key, aktif_sembol, grafik, haberler, profil)
        if hata:
            st.warning(hata)
        elif ozet:
            st.markdown(f"""
            <div style="background: rgba(15, 23, 42, 0.95); border: 1px solid #38BDF8; border-radius: 14px; padding: 22px; margin-top: 10px; color: #F8FAFC; box-shadow: 0 4px 20px rgba(56,189,248,0.15);">
                <h4 style="color:#38BDF8; margin-top:0; font-size:1.15em;">🌐 Gemini AI Stratejik Rapor ({aktif_sembol})</h4>
                <div style="color: #F8FAFC; line-height: 1.65; font-size:0.98em;">
                    {ozet.replace(chr(10), '<br>')}
                </div>
            </div>
            """, unsafe_allow_html=True)


def _yerel_analiz_goster(haberler, grafik, profil):
    st.markdown("### ⚙️ Yerel Model (Makine Öğrenmesi) Değerlendirmesi")
    with st.spinner("Yerel ML modeli analiz üretiyor..."):
        rapor, hata = yerel_model_analiz(haberler, grafik, profil)
    if hata:
        st.warning(hata)
    elif rapor:
        st.markdown(f"""
        <div style="background: rgba(15, 23, 42, 0.95); border: 1px solid #818CF8; border-radius: 14px; padding: 22px; margin-top: 10px; color: #F8FAFC; box-shadow: 0 4px 20px rgba(129,140,248,0.15);">
            <div style="color: #F8FAFC; line-height: 1.65; font-size:0.98em;">
                {rapor.replace(chr(10), '<br>')}
            </div>
        </div>
        """, unsafe_allow_html=True)
