"""
finans_analiz.py - Gemini LLM Analizi, Yerel Model Analizi ve Haber Ozetleme
Gemini API cagrisi, yerel ML duyarlilik modeli, haber icerik ozetleme
(Gemini modunda API ile, yerel modda extractive ozetleme ile).
"""
import os
import pickle
import numpy as np
from dotenv import load_dotenv

load_dotenv()

# Gemini API destegi
try:
    from google import genai
    HAS_NEW_GENAI = True
except ImportError:
    HAS_NEW_GENAI = False

try:
    import google.generativeai as old_genai
    HAS_OLD_GENAI = True
except ImportError:
    HAS_OLD_GENAI = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

GEMINI_MODELLER = ['gemini-3.5-flash-lite', 'gemini-3.5-flash', 'gemini-3.6-flash']


#  Gemini API Cagri Altyapisi

def _gemini_cagri(api_key, prompt):
    """Gemini API'ye tek bir cagri yapar. Calisan ilk modeli kullanir."""
    son_hata = None

    if HAS_NEW_GENAI:
        try:
            client = genai.Client(api_key=api_key)
            for m_name in GEMINI_MODELLER:
                try:
                    response = client.models.generate_content(model=m_name, contents=prompt)
                    if response and response.text:
                        return response.text, None
                except Exception as ex:
                    err = str(ex)
                    if "429" in err or "RESOURCE_EXHAUSTED" in err or "Quota" in err:
                        son_hata = f"429_KOTA|{m_name}"
                        continue
                    elif "404" in err or "NOT_FOUND" in err:
                        continue
                    elif "API_KEY_INVALID" in err or "API key not valid" in err:
                        return None, "\U0001f511 **Gecersiz API Anahtari**: `.env` dosyasindaki anahtari kontrol edin."
                    son_hata = err
        except Exception as e:
            son_hata = str(e)

    if HAS_OLD_GENAI:
        try:
            old_genai.configure(api_key=api_key)
            for m_name in GEMINI_MODELLER:
                try:
                    model = old_genai.GenerativeModel(m_name)
                    res = model.generate_content(prompt)
                    if res and res.text:
                        return res.text, None
                except Exception as ex:
                    err = str(ex)
                    if "429" in err or "RESOURCE_EXHAUSTED" in err:
                        son_hata = f"429_KOTA|{m_name}"
                        continue
                    elif "404" in err or "NOT_FOUND" in err:
                        continue
                    son_hata = err
        except Exception as e:
            son_hata = str(e)

    if son_hata and "429_KOTA" in son_hata:
        return None, "\u23f3 **API Kota Asimi (429)**: Tum modellerde kota dolmus. `.env` dosyasindaki `GEMINI_API_KEY` degerini yeni bir anahtarla guncelleyin."
    if son_hata:
        return None, f"\u274c **Gemini API Hatasi**: {son_hata}"
    return None, "\u274c Gemini API'ye baglanilamadi. `.env` ve internet baglantisini kontrol edin."


#  Haber Icerik Ozetleme

def haber_icerik_ozetle_gemini(api_key, haberler, varlik_profili):
    """Gemini API ile haber iceriklerini ozetler (Gemini modunda 3. API cagrisi).
    Her haberin baslik + ozet bilgisini Gemini'ye gonderip finansal ozet alir.
    
    Returns:
        list: Guncellenmis haberler (icerik_ozeti alani dolu)
    """
    if not haberler:
        return haberler
    
    # Ilk 8 haberin baslik+ozet bilgisini topla
    haber_metinleri = []
    for i, h in enumerate(haberler[:8]):
        baslik = h['baslik'][:80]
        ozet = h.get('ozet', '')[:150]
        metin = f"[{i+1}] {baslik}"
        if ozet:
            metin += f" - {ozet}"
        haber_metinleri.append(metin)
    
    sirket_adi = varlik_profili.get('ad', '')
    sektor = varlik_profili.get('sektor', '')
    endustri = varlik_profili.get('endustri', '')
    
    prompt = f"""Asagidaki haberlerin her birini {sirket_adi} ({sektor}/{endustri}) perspektifinden 1-2 cumle ile finansal acidan ozetle.
Her haber icin [numara] formatinda cevap ver. Turkce yaz.

{chr(10).join(haber_metinleri)}"""
    
    sonuc, hata = _gemini_cagri(api_key, prompt)
    if hata or not sonuc:
        return haberler
    
    # Sonucu parse et ve haberlere ekle
    satirlar = sonuc.strip().split('\n')
    for satir in satirlar:
        satir = satir.strip()
        if not satir:
            continue
        # [1], [2] vb. formatini bul
        for i in range(min(8, len(haberler))):
            marker = f"[{i+1}]"
            if marker in satir:
                ozet_metin = satir.split(marker, 1)[-1].strip().lstrip(':').lstrip('-').strip()
                if ozet_metin:
                    haberler[i]['icerik_ozeti'] = ozet_metin
                break
    
    return haberler


def haber_icerik_ozetle_yerel(haberler):
    """Yerel extractive ozetleme modeli ile haber iceriklerini ozetler.
    Web scraping ile cekilmis icerik uzerinde calisir.
    
    Isleyis: TF-IDF bazli cumle skorlama -> en onemli 2-3 cumle secimi
    """
    ozet_model = _ozet_modeli_yukle()
    if ozet_model is None:
        # Model yoksa sadece mevcut ozet bilgisini kullan
        for h in haberler:
            if not h.get('icerik_ozeti') and h.get('ozet'):
                h['icerik_ozeti'] = h['ozet'][:200]
        return haberler
    
    vectorizer = ozet_model.get('vectorizer')
    finansal_kelimeler = ozet_model.get('finansal_terimler', set())
    
    from finans_haber import _haber_icerik_cek
    
    for h in haberler[:8]:
        # Oncelikle web scraping ile icerik cek
        icerik = ''
        if h.get('url'):
            icerik = _haber_icerik_cek(h['url'], timeout=4)
        
        if not icerik and h.get('ozet'):
            icerik = h['ozet']
        
        if not icerik:
            continue
        
        # Extractive ozetleme: cumlelere ayir ve skorla
        cumleler = _cumlelere_ayir(icerik)
        if not cumleler:
            continue
        
        skorlu = []
        for idx, cumle in enumerate(cumleler):
            if len(cumle.split()) < 5:
                continue
            skor = _cumle_skorla(cumle, idx, len(cumleler), vectorizer, finansal_kelimeler)
            skorlu.append((skor, cumle))
        
        if skorlu:
            skorlu.sort(reverse=True)
            # En iyi 2 cumleyi sec
            en_iyiler = [c for _, c in skorlu[:2]]
            h['icerik_ozeti'] = ' '.join(en_iyiler)[:300]
    
    return haberler


def _cumlelere_ayir(metin):
    """Metni cumlelere ayirir."""
    import re
    cumleler = re.split(r'[.!?]\s+', metin)
    return [c.strip() for c in cumleler if len(c.strip()) > 15]


def _cumle_skorla(cumle, pozisyon, toplam_cumle, vectorizer, finansal_kelimeler):
    """Bir cumlenin onem skorunu hesaplar."""
    skor = 0.0
    
    # 1. Pozisyon skoru (ilk ve son cumleler daha onemli)
    if pozisyon == 0:
        skor += 0.3
    elif pozisyon <= 2:
        skor += 0.15
    elif pozisyon >= toplam_cumle - 2:
        skor += 0.1
    
    # 2. Finansal terim yogunlugu
    kelimeler = cumle.lower().split()
    if kelimeler:
        finansal_sayi = sum(1 for k in kelimeler if k in finansal_kelimeler)
        skor += min(0.4, finansal_sayi * 0.08)
    
    # 3. TF-IDF onem skoru
    try:
        tfidf_vec = vectorizer.transform([cumle])
        tfidf_skor = tfidf_vec.sum() / max(1, len(kelimeler))
        skor += min(0.3, float(tfidf_skor) * 0.5)
    except Exception:
        pass
    
    # 4. Sayi/yuzde iceriyorsa onem artir (finansal veri)
    import re
    if re.search(r'\d+[.,]?\d*\s*%', cumle):
        skor += 0.15
    if re.search(r'\$[\d,.]+|[\d,.]+\s*(million|billion|milyar|milyon|TL|USD)', cumle, re.IGNORECASE):
        skor += 0.1
    
    return skor


def _ozet_modeli_yukle():
    """Egitilmis haber ozetleme modelini yukler."""
    model_path = os.path.join(BASE_DIR, "haber_ozet_modeli.pkl")
    try:
        with open(model_path, "rb") as f:
            return pickle.load(f)
    except Exception:
        return None


#  Yerel ML Model Yukle + Analiz

def yerel_model_yukle():
    """Egitilmis duyarlilik modelini ve TF-IDF vectorizer'i yukler."""
    model_path = os.path.join(BASE_DIR, "duyarlilik_modeli.pkl")
    try:
        with open(model_path, "rb") as f:
            data = pickle.load(f)
        if isinstance(data, dict):
            return data.get('model'), data.get('vectorizer')
        elif isinstance(data, (list, tuple)) and len(data) >= 2:
            return data[0], data[1]
        return None, None
    except Exception:
        return None, None


def yerel_model_analiz(haberler, grafik_ozeti, varlik_profili=None):
    """Yerel ML modeli ile haber duyarliligi + fiyat trendi + teknik gostergeler
    birlestirip kural tabanli rapor uretir.
    """
    fiyat = grafik_ozeti
    trend = fiyat.get('kisa_trend', 'Belirsiz')
    degisim = fiyat['degisim_pct']
    ma5 = fiyat.get('ma5')
    ma20 = fiyat.get('ma20')
    rsi = fiyat.get('rsi')
    rsi_durum = fiyat.get('rsi_durum', '')
    bollinger_durum = fiyat.get('bollinger_durum', '')
    momentum_pct = fiyat.get('momentum_pct')
    momentum_durum = fiyat.get('momentum_durum', '')
    destek1 = fiyat.get('destek1')
    direnc1 = fiyat.get('direnc1')
    pivot = fiyat.get('pivot')

    haber_basliklar = []
    if haberler:
        for h in haberler:
            # Icerik ozeti varsa onu kullan, yoksa basligi kullan
            metin = h.get('icerik_ozeti', '') or h['baslik']
            haber_basliklar.append(metin)
    haber_var = len(haber_basliklar) > 0

    # Haber analizi
    bilesik_skor = 0.0
    haber_detay = []
    olumlu_n = olumsuz_n = notr_n = toplam = 0

    if haber_var:
        model, vectorizer = yerel_model_yukle()
        if model is None:
            return None, "\u26a0\ufe0f Yerel duyarlilik modeli (`duyarlilik_modeli.pkl`) bulunamadi. Lutfen `model_egitimi/model.py` calistirin."

        etiket_map = {0: 'Olumsuz', 1: 'Notr', 2: 'Olumlu'}
        emoji_map = {0: '\U0001f534', 1: '\u26aa', 2: '\U0001f7e2'}

        X = vectorizer.transform(haber_basliklar)
        tahminler = model.predict(X)
        olasiliklar = model.predict_proba(X)

        haber_skorlari = []
        for i in range(len(haberler)):
            prob = olasiliklar[i]
            skor = float(prob[2] - prob[0])
            haber_skorlari.append(skor)

        agirliklar = [1.0 / (1 + 0.15 * idx) for idx in range(len(haber_skorlari))]
        agirlik_toplam = sum(agirliklar)
        bilesik_skor = sum(s * w for s, w in zip(haber_skorlari, agirliklar)) / agirlik_toplam

        olumlu_n = sum(1 for t in tahminler if t == 2)
        olumsuz_n = sum(1 for t in tahminler if t == 0)
        notr_n = sum(1 for t in tahminler if t == 1)
        toplam = len(tahminler)

        for i, h in enumerate(haberler):
            guven = max(olasiliklar[i]) * 100
            skor_str = f"{haber_skorlari[i]:+.2f}"
            baslik_goster = h['baslik'][:80]
            ozet_goster = ''
            if h.get('icerik_ozeti'):
                ozet_goster = f"\n  \u2514 _{h['icerik_ozeti'][:120]}_"
            haber_detay.append(
                f"{emoji_map[tahminler[i]]} **{etiket_map[tahminler[i]]}** "
                f"(guven:%{guven:.0f} | skor:{skor_str}) - {baslik_goster}{ozet_goster}"
            )

    # Strateji belirleme
    stratejiler = []
    if haber_var:
        if bilesik_skor > 0.2 and degisim > 0:
            genel_sinyal = "\U0001f7e2 GUCLU POZITIF"
            stratejiler.append("Haberler ve fiyat trendi uyumlu sekilde olumlu.")
        elif bilesik_skor > 0.2 and degisim < -2:
            genel_sinyal = "\U0001f7e1 DIKKAT - UYUMSUZLUK"
            stratejiler.append("Haberler olumlu ancak fiyat dususte. Duzeltme olabilir.")
        elif bilesik_skor < -0.2 and degisim > 2:
            genel_sinyal = "\U0001f7e1 DIKKAT - UYUMSUZLUK"
            stratejiler.append("Haberler olumsuz ancak fiyat artista. Spekulatif hareket olabilir.")
        elif bilesik_skor < -0.2:
            genel_sinyal = "\U0001f534 NEGATIF SINYAL"
            stratejiler.append("Hem haberler hem fiyat trendi olumsuz. Risk yonetimi oncelikli.")
        else:
            genel_sinyal = "\u26aa NOTR / BELIRSIZ"
            stratejiler.append("Net bir yon sinyali yok. Bekle-gor stratejisi uygun olabilir.")
    else:
        if degisim > 5:
            genel_sinyal = "\U0001f4c8 FIYAT YUKSELISTE"
            stratejiler.append(f"Fiyat {degisim:+.1f}% yukseliste.")
        elif degisim > 0:
            genel_sinyal = "\U0001f7e2 HAFIF POZITIF"
            stratejiler.append(f"Fiyat {degisim:+.1f}% hafif artista.")
        elif degisim > -5:
            genel_sinyal = "\U0001f7e1 HAFIF DUSUS"
            stratejiler.append(f"Fiyat {degisim:+.1f}% hafif dususte.")
        else:
            genel_sinyal = "\U0001f534 SERT DUSUS"
            stratejiler.append(f"Fiyat {degisim:+.1f}% sert dususte. Risk yonetimi oncelikli.")
        stratejiler.append("\u26a0\ufe0f Bu varlik icin haber bulunamadigindan analiz yalnizca teknik gostergeler uzerinden yapilmistir.")

    # Teknik gosterge stratejileri
    if ma5 and ma20:
        if ma5 > ma20:
            stratejiler.append(f"\U0001f4ca MA5 ({ma5}) > MA20 ({ma20}): Kisa vadeli yukselis sinyali.")
        else:
            stratejiler.append(f"\U0001f4ca MA5 ({ma5}) < MA20 ({ma20}): Kisa vadeli dusus baskisi.")
    if rsi is not None:
        if rsi > 70:
            stratejiler.append(f"\U0001f4c9 RSI ({rsi}): Asiri alim bolgesi.")
        elif rsi < 30:
            stratejiler.append(f"\U0001f4c8 RSI ({rsi}): Asiri satim bolgesi.")
        else:
            stratejiler.append(f"\U0001f4ca RSI ({rsi}): Normal bolge ({rsi_durum}).")
    if bollinger_durum:
        if 'Asiri Alim' in bollinger_durum:
            stratejiler.append("\U0001f4c9 Bollinger: Fiyat ust bandi asti.")
        elif 'Asiri Satim' in bollinger_durum:
            stratejiler.append("\U0001f4c8 Bollinger: Fiyat alt bandin altinda.")
        else:
            bb_poz = fiyat.get('bollinger_pozisyon')
            if bb_poz is not None:
                stratejiler.append(f"\U0001f4ca Bollinger: Fiyat bantlarin %{bb_poz}'inde.")
    if momentum_pct is not None:
        ikon = "\U0001f680" if abs(momentum_pct) > 5 else "\U0001f4ca"
        stratejiler.append(f"{ikon} Momentum (10g): {momentum_pct:+.1f}% - {momentum_durum}.")
    if destek1 is not None and direnc1 is not None:
        stratejiler.append(f"\U0001f3af Destek: {destek1} | Pivot: {pivot} | Direnc: {direnc1}")

    # Sektor bilgisi
    if varlik_profili and varlik_profili.get('sektor'):
        stratejiler.append(f"\U0001f3ed Sektor: {varlik_profili['sektor']} | Endustri: {varlik_profili.get('endustri', 'N/A')}")

    # Rapor
    haber_bolumu = ""
    if haber_var:
        haber_bolumu = f"""**Bilesik Duyarlilik Skoru:** {bilesik_skor:+.3f} (agirlikli, [-1,+1])
**Dagilim:** \U0001f7e2 {olumlu_n} Olumlu / \U0001f534 {olumsuz_n} Olumsuz / \u26aa {notr_n} Notr ({toplam} haber)

---
**Haber Bazli Duyarlilik Analizi:**
{chr(10).join(haber_detay)}

---"""
    else:
        haber_bolumu = """**\u26a0\ufe0f Haber Durumu:** Haber bulunamadi - analiz yalnizca teknik gostergeler uzerinden yapildi.

---
**Teknik Gostergeler:**"""
        teknik = []
        if rsi is not None:
            teknik.append(f"\u2022 RSI (14): {rsi} ({rsi_durum})")
        if fiyat.get('bollinger_ust'):
            teknik.append(f"\u2022 Bollinger: Alt={fiyat['bollinger_alt']} | Orta={fiyat['bollinger_orta']} | Ust={fiyat['bollinger_ust']}")
        if momentum_pct is not None:
            teknik.append(f"\u2022 Momentum (10g): {momentum_pct:+.1f}% ({momentum_durum})")
        if destek1 is not None:
            teknik.append(f"\u2022 Destek: {destek1} | Pivot: {pivot} | Direnc: {direnc1}")
        if ma5:
            teknik.append(f"\u2022 MA5: {ma5}" + (f" | MA20: {ma20}" if ma20 else ""))
        haber_bolumu += "\n" + "\n".join(teknik) + "\n\n---" if teknik else "\nYeterli veri yok.\n\n---"

    rapor = f"""**\U0001f916 Yerel Model Analiz Raporu**

**Genel Sinyal:** {genel_sinyal}
{haber_bolumu}
**Fiyat Trendi ({fiyat['periyot']}):** {trend} ({degisim:+.2f}%)

**Strateji:**
{chr(10).join(f'{chr(8226)} {s}' for s in stratejiler)}

---
*\U0001f52c {'TF-IDF + ML modeli + icerik analizi' if haber_var else 'teknik gostergeler (RSI, Bollinger, Momentum, Destek/Direnc)'} ile uretilmistir. Yatirim tavsiyesi degildir.*"""

    return rapor, None


#  Gemini LLM Analizi

def llm_ozeti_uret(api_key, hisse, grafik_ozeti, haberler, varlik_profili=None):
    """3 asamali LLM analizi:
    1. Haber basliklari ozeti
    2. Haber icerik ozetleme (varsa)
    3. Stratejik analiz
    """
    api_key = api_key.strip()
    if not api_key:
        return None, "\u26a0\ufe0f Gemini API Anahtari bulunamadi. `.env` dosyasina `GEMINI_API_KEY=...` ekleyin."

    g = grafik_ozeti

    # Asama 1: Haber ozetleme
    haber_ozet = ""
    if haberler:
        # Icerik ozetleri varsa onlari kullan
        icerikli = [h for h in haberler[:6] if h.get('icerik_ozeti')]
        if icerikli:
            basliklar = " | ".join(h['icerik_ozeti'][:80] for h in icerikli)
        else:
            basliklar = " | ".join(h['baslik'][:60] for h in haberler[:6])
        
        prompt1 = f"Bu haberleri 1 cumleyle ozetle (Turkce, max 30 kelime): {basliklar}"
        ozet_sonuc, hata1 = _gemini_cagri(api_key, prompt1)
        if hata1:
            return None, hata1
        haber_ozet = ozet_sonuc.strip()
    else:
        haber_ozet = "Guncel haber bulunamadi"

    # Asama 2: Stratejik Analiz
    ma_bilgi = ""
    if 'ma5' in g:
        ma_bilgi += f" MA5:{g['ma5']}"
    if 'ma20' in g:
        ma_bilgi += f" MA20:{g['ma20']}"

    teknik_bilgi = ""
    if 'rsi' in g:
        teknik_bilgi += f" RSI:{g['rsi']}({g.get('rsi_durum', '')})"
    if 'bollinger_ust' in g:
        teknik_bilgi += f" Bollinger:[{g['bollinger_alt']}-{g['bollinger_ust']}]"
    if 'momentum_pct' in g:
        teknik_bilgi += f" Momentum:{g['momentum_pct']:+.1f}%"
    if 'destek1' in g:
        teknik_bilgi += f" D/D:{g['destek1']}/{g['direnc1']}"

    # Sektor bilgisi
    sektor_bilgi = ""
    if varlik_profili:
        sektor = varlik_profili.get('sektor', '')
        endustri = varlik_profili.get('endustri', '')
        ad = varlik_profili.get('ad', '')
        if sektor:
            sektor_bilgi = f"\nSirket: {ad} | Sektor: {sektor} | Endustri: {endustri}"

    if haberler:
        prompt2 = f"""Sen üst düzey bir Sermaye Piyasası Başanalisti ve Yatırım Stratejistisin. Kurumsal yatırımcılara sunulacak kalitede, veri odaklı ve profesyonel bir rapor hazırla. Türkçe, net ve akademik/finansal bir dil kullan.

Varlık: {hisse}
Anlık Fiyat: {g['son_fiyat']} ({g['degisim_pct']:+.1f}% {g['periyot']})
Fiyat Aralığı: {g['en_dusuk']} - {g['en_yuksek']}
Hareketli Ortalamalar: {ma_bilgi}
Teknik Göstergeler: {teknik_bilgi}
Sektör Profili: {sektor_bilgi}
Haber Özeti: {haber_ozet}

Lütfen şu formatta cevap ver:
1) **Haber-Fiyat Uyumu ve Makroekonomik Bağlam:** Haberlerin fiyat üzerindeki etkisini, sektör dinamiklerini ve mevcut dünya konjonktürünü dikkate alarak yorumla.
2) **Teknik Trend ve İndikatör Analizi:** RSI, Bollinger ve Momentum verilerini fiyat trendiyle birleştirip destek/direnç kırılımlarına dair projeksiyon çiz.
3) **Stratejik Öneriler:** Kısa/Orta vadeli 3 adet (Al/Tut/Sat seviyeleri ve Risk/Ödül oranlarını barındıran) profesyonel strateji önerisi sun."""
    else:
        prompt2 = f"""Sen üst düzey bir Teknik Analiz Uzmanı ve Algoritmik Trade Stratejistisin. Sadece sayısal verilere dayalı, kurumsal kalitede bir teknik rapor hazırla. Türkçe ve net bir dil kullan.
⚠️ Güncel haber bulunamadı. Analizi YALNIZCA teknik göstergeler üzerinden yap.

Varlık: {hisse}
Anlık Fiyat: {g['son_fiyat']} ({g['degisim_pct']:+.1f}% {g['periyot']})
Fiyat Aralığı: {g['en_dusuk']} - {g['en_yuksek']}
Hareketli Ortalamalar: {ma_bilgi}
Teknik Göstergeler: {teknik_bilgi}
Sektör Profili: {sektor_bilgi}

Lütfen şu formatta cevap ver:
1) **Fiyat Trendi ve Momentum:** Fiyatın geçmiş hareketi ve anlık ivmesi (momentum) ne yönde ilerliyor?
2) **RSI ve Bollinger Yorumu:** Aşırı alım/satım veya volatilite sıkışması var mı? Hangi seviyelere dikkat edilmeli?
3) **Stratejik Eylem Planı:** Teknik göstergelere dayanan 3 farklı pozisyon alma senaryosu/önerisi sun.
4) ⚠️ Haber verisi olmadan sadece tekniğe dayalı analiz yapıldığını belirten kısa bir risk uyarısı ekle."""

    analiz_sonuc, hata2 = _gemini_cagri(api_key, prompt2)
    if hata2:
        return None, hata2

    return analiz_sonuc, None
