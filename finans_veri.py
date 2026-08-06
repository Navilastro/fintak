"""
finans_veri.py - Piyasa Verisi, Teknik Gostergeler ve Sabitler
Varlik profili cikarimi, fiyat verisi cekme, RSI/Bollinger/Momentum hesaplama.
"""
import os
import numpy as np
import yfinance as yf
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

PERIYOT_MAP = {
    "1 Hafta": "7d",
    "1 Ay": "1mo",
    "3 Ay": "3mo",
    "6 Ay": "6mo",
    "1 Yil": "1y",
    "3 Yil": "3y",
    "5 Yil": "5y"
}

POPULE_VARLIKLAR = {
    "BIST Hisseleri": {
        "🇹🇷 Türk Hava Yolları (THYAO)": "THYAO.IS",
        "🇹🇷 Garanti BBVA (GARAN)": "GARAN.IS",
        "🇹🇷 Ereğli Demir Çelik (EREGL)": "EREGL.IS",
        "🇹🇷 Aselsan (ASELS)": "ASELS.IS",
        "🇹🇷 Tüpraş (TUPRS)": "TUPRS.IS",
        "🇹🇷 Şişecam (SISE)": "SISE.IS",
        "🇹🇷 Koç Holding (KCHOL)": "KCHOL.IS",
        "🇹🇷 BİM Mağazalar (BIMAS)": "BIMAS.IS"
    },
    "BIST Fon ve Sertifikalar": {
        "🇹🇷 QNB Finans Altın Fonu (GLDTR)": "GLDTR.IS",
        "🇹🇷 Ziraat Altın Fonu (ZGOLD)": "ZGOLD.IS"
    },
    "Global Endeksler ve Borsalar": {
        "🇹🇷 BIST 100 Endeksi (XU100)": "XU100.IS",
        "🇺🇸 S&P 500 Endeksi (^GSPC)": "^GSPC",
        "🇺🇸 Nasdaq Endeksi (^IXIC)": "^IXIC",
        "🇺🇸 Apple Inc. (AAPL)": "AAPL",
        "🇺🇸 Tesla Inc. (TSLA)": "TSLA",
        "🇺🇸 NVIDIA Corp. (NVDA)": "NVDA",
        "🇩🇪 SAP SE (SAP.DE)": "SAP.DE",
        "🇩🇪 Siemens (SIE.DE)": "SIE.DE",
        "🇬🇧 HSBC Holdings (HSBA.L)": "HSBA.L",
        "🇯🇵 Toyota Motor (7203.T)": "7203.T",
        "🇭🇰 Tencent (0700.HK)": "0700.HK",
        "🇧🇷 Petrobras (PETR4.SA)": "PETR4.SA"
    },
    "Kripto Paralar": {
        "₿ Bitcoin (BTC/USD)": "BTC-USD",
        "💠 Ethereum (ETH/USD)": "ETH-USD",
        "🪙 Solana (SOL/USD)": "SOL-USD",
        "☀️ Binance Coin (BNB/USD)": "BNB-USD"
    },
    "Diğer": {
        "💵 Dolar / TL (USDTRY=X)": "USDTRY=X",
        "💶 Euro / TL (EURTRY=X)": "EURTRY=X",
        "🥇 Ons Altın (GC=F)": "GC=F",
        "✏️ Elle Farklı Sembol Gir...": "CUSTOM"
    }
}

# 30+ global borsa suffix listesi
BORSA_SUFFIXLERI = [
    ".IS", ".DE", ".F", ".L", ".T", ".KS", ".HK", ".SS", ".SZ",
    ".SA", ".MC", ".PA", ".AS", ".MI", ".SW", ".AX", ".TO", ".V",
    ".NS", ".BO", ".JK", ".TW", ".SI", ".KL", ".BK", ".WA", ".ST",
    ".HE", ".CO", ".OL", ".ME", ".NZ", "-USD", "=X",
]


#  Varlik Profili

def varlik_profili_cek(sembol):
    """yfinance ticker.info'dan sektor, endustri, sirket adi ve is tanimi cikarir.
    Bu profil haber filtreleme ve LLM analizinde kullanilir.
    
    Returns:
        dict: {sembol, ad, sektor, endustri, tanim, anahtar_kelimeler}
    """
    profil = {
        'sembol': sembol,
        'ad': sembol,
        'sektor': '',
        'endustri': '',
        'tanim': '',
        'quote_type': 'EQUITY',
        'anahtar_kelimeler': []
    }
    try:
        ticker = yf.Ticker(sembol)
        info = ticker.info
        if info:
            profil['ad'] = info.get('longName', info.get('shortName', sembol))
            profil['sektor'] = info.get('sector', '')
            profil['endustri'] = info.get('industry', '')
            profil['quote_type'] = info.get('quoteType', 'EQUITY')
            
            tanim = info.get('longBusinessSummary', '')
            if tanim:
                profil['tanim'] = tanim[:500]
            
            # Anahtar kelimeler cikar (sirket adi + sektor + endustri)
            kelimeler = set()
            ad = profil['ad']
            # Sirket adi parcalari (en az 3 karakter olanlar)
            for parca in ad.replace('.', ' ').replace(',', ' ').split():
                if len(parca) >= 3 and parca.upper() not in ('INC', 'LTD', 'PLC', 'A.S', 'THE', 'AND', 'CO.'):
                    kelimeler.add(parca.lower())
            
            # Sembolun temiz hali
            temiz_sembol = sembol.split('.')[0].split('-')[0].split('=')[0]
            if len(temiz_sembol) >= 2:
                kelimeler.add(temiz_sembol.lower())
            
            if profil['sektor']:
                kelimeler.add(profil['sektor'].lower())
            if profil['endustri']:
                for k in profil['endustri'].lower().split():
                    if len(k) >= 3:
                        kelimeler.add(k)
            
            profil['anahtar_kelimeler'] = list(kelimeler)
    except Exception:
        pass
    return profil


#  Piyasa Verisi Cekme

@st.cache_data(ttl=600, show_spinner=False)
def _get_yf_history(sembol, period_code):
    """yfinance verilerini cacheleyerek API sinirlamalarini ve beklemeyi azaltir."""
    try:
        ticker = yf.Ticker(sembol)
        return ticker.history(period=period_code)
    except Exception:
        return None

def piyasa_verisi_cek(hisse, period_code):
    """Verilen hisse/varlik sembolunu normalize eder ve yfinance verisini guvenli ceker.
    30+ borsa suffix'i ile otomatik arama. Bulunamazsa yf.Search fallback.
    """
    sembol = hisse.strip().upper()
    if not sembol:
        return None, "", "Lutfen gecerli bir varlik sembolu girin."

    adaylar = [sembol]
    if not any(char in sembol for char in ['.', '-', '=']):
        for suffix in BORSA_SUFFIXLERI:
            adaylar.append(f"{sembol}{suffix}")

    for s in adaylar:
        try:
            df = _get_yf_history(s, period_code)
            if df is not None and not df.empty:
                return df, s, None
        except Exception:
            continue

    # yf.Search fallback
    denenen = ", ".join(BORSA_SUFFIXLERI[:10]) + "..."
    try:
        arama = yf.Search(sembol)
        if arama.quotes:
            for q in arama.quotes[:10]:
                bulunan = q.get('symbol', '')
                if bulunan:
                    try:
                        df = _get_yf_history(bulunan, period_code)
                        if df is not None and not df.empty:
                            return df, bulunan, None
                    except Exception:
                        continue
    except Exception:
        pass

    return None, sembol, (
        f"\U0001f50d '{sembol}' icin piyasa verisi bulunamadi.\n\n"
        f"**Aranan borsalar:** {denenen}\n\n"
        f"Sembolu kontrol edin veya tam Yahoo Finance sembolu girin "
        f"(orn: SAP.DE, BMW.DE, 7203.T, 0700.HK, PETR4.SA)."
    )


#  Teknik Gostergeler

def grafik_ozeti_hazirla(gecmis_veri, periyot_label):
    """Fiyat serisinden kompakt sayisal ozet uretir.
    RSI, Bollinger Bantlari, Momentum ve Destek/Direnc seviyeleri dahil.
    """
    close = gecmis_veri['Close'].dropna()
    high = gecmis_veri['High'].dropna()
    low = gecmis_veri['Low'].dropna()
    volume = gecmis_veri['Volume'].dropna()

    if close.empty:
        return None

    son = close.iloc[-1]
    ilk = close.iloc[0]
    degisim_pct = ((son - ilk) / ilk) * 100

    ozet = {
        'son_fiyat': round(float(son), 2),
        'ilk_fiyat': round(float(ilk), 2),
        'degisim_pct': round(float(degisim_pct), 2),
        'en_yuksek': round(float(high.max()), 2),
        'en_dusuk': round(float(low.min()), 2),
        'ort_hacim': int(volume.mean()) if not volume.empty else 0,
        'periyot': periyot_label
    }

    son_10 = [round(float(v), 2) for v in close.tail(10).tolist()]
    ozet['son_10_kapanis'] = son_10

    if len(close) >= 5:
        ozet['ma5'] = round(float(close.tail(5).mean()), 2)
    if len(close) >= 20:
        ozet['ma20'] = round(float(close.tail(20).mean()), 2)

    # RSI (14 gunluk)
    if len(close) >= 15:
        delta = close.diff()
        gain = delta.where(delta > 0, 0.0)
        loss = (-delta.where(delta < 0, 0.0))
        avg_gain = gain.rolling(window=14).mean()
        avg_loss = loss.rolling(window=14).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        rsi = 100 - (100 / (1 + rs))
        rsi_son = rsi.iloc[-1]
        if not np.isnan(rsi_son):
            ozet['rsi'] = round(float(rsi_son), 2)
            if rsi_son > 70:
                ozet['rsi_durum'] = 'Asiri Alim'
            elif rsi_son < 30:
                ozet['rsi_durum'] = 'Asiri Satim'
            else:
                ozet['rsi_durum'] = 'Normal'

    # Bollinger Bantlari (20 gun, 2 std)
    if len(close) >= 20:
        sma20 = close.rolling(window=20).mean()
        std20 = close.rolling(window=20).std()
        upper_band = sma20 + (std20 * 2)
        lower_band = sma20 - (std20 * 2)
        bb_upper = upper_band.iloc[-1]
        bb_lower = lower_band.iloc[-1]
        bb_mid = sma20.iloc[-1]
        if not np.isnan(bb_upper):
            ozet['bollinger_ust'] = round(float(bb_upper), 2)
            ozet['bollinger_alt'] = round(float(bb_lower), 2)
            ozet['bollinger_orta'] = round(float(bb_mid), 2)
            if float(son) > bb_upper:
                ozet['bollinger_durum'] = 'Ust Bant Uzerinde (Asiri Alim)'
            elif float(son) < bb_lower:
                ozet['bollinger_durum'] = 'Alt Bant Altinda (Asiri Satim)'
            else:
                band_genislik = bb_upper - bb_lower
                if band_genislik > 0:
                    pozisyon = (float(son) - bb_lower) / band_genislik
                    ozet['bollinger_pozisyon'] = round(pozisyon * 100, 1)
                ozet['bollinger_durum'] = 'Bantlar Icinde'

    # Momentum (10 gun)
    if len(close) >= 11:
        momentum = float(son) - float(close.iloc[-11])
        momentum_pct = (momentum / float(close.iloc[-11])) * 100
        ozet['momentum'] = round(momentum, 2)
        ozet['momentum_pct'] = round(momentum_pct, 2)
        if momentum > 0:
            ozet['momentum_durum'] = 'Pozitif Ivme'
        elif momentum < 0:
            ozet['momentum_durum'] = 'Negatif Ivme'
        else:
            ozet['momentum_durum'] = 'Notr'

    # Destek/Direnc Seviyeleri
    pivot_pencere = min(20, len(close))
    if pivot_pencere >= 5:
        son_high = high.tail(pivot_pencere)
        son_low = low.tail(pivot_pencere)
        son_close_vals = close.tail(pivot_pencere)
        pivot = (float(son_high.max()) + float(son_low.min()) + float(son_close_vals.iloc[-1])) / 3
        destek1 = 2 * pivot - float(son_high.max())
        direnc1 = 2 * pivot - float(son_low.min())
        ozet['pivot'] = round(pivot, 2)
        ozet['destek1'] = round(destek1, 2)
        ozet['direnc1'] = round(direnc1, 2)

    # Trend yonu
    if len(close) >= 5:
        son5_trend = close.tail(5)
        if son5_trend.iloc[-1] > son5_trend.iloc[0]:
            ozet['kisa_trend'] = 'Yukselis'
        elif son5_trend.iloc[-1] < son5_trend.iloc[0]:
            ozet['kisa_trend'] = 'Dusus'
        else:
            ozet['kisa_trend'] = 'Yatay'

    return ozet
