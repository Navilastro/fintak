"""
finans_haber.py - Haber Cekme, Filtreleme, Web Scraping ve Ilgililik Skorlama
Coklu kaynak haber toplama, varlik profili bazli akilli filtreleme,
web scraping ile haber icerigi cekme.
"""
import re
from datetime import datetime

try:
    import feedparser
    HAS_FEEDPARSER = True
except ImportError:
    HAS_FEEDPARSER = False

try:
    import requests
    from bs4 import BeautifulSoup
    HAS_SCRAPING = True
except ImportError:
    HAS_SCRAPING = False

import yfinance as yf


# Finansal terimler (haber ilgililik skorlama icin)
FINANSAL_TERIMLER_TR = {
    'hisse', 'borsa', 'kar', 'zarar', 'gelir', 'ciro', 'temettuu',
    'sermaye', 'yatirim', 'faiz', 'enflasyon', 'bilancos', 'kredi',
    'piyasa', 'endeks', 'fiyat', 'satis', 'ihracat', 'ithalat',
    'buyume', 'kurlari', 'doviz', 'mevduat', 'tahvil', 'opsiyon',
    'aciklama', 'rapor', 'denetim', 'ortaklik', 'anlasma', 'ihale',
    'kapasite', 'uretim', 'tesis', 'fabrika', 'yonetim', 'CEO',
    'mali', 'finansal', 'ekonomi', 'sektor', 'holding'
}
FINANSAL_TERIMLER_EN = {
    'stock', 'share', 'market', 'earnings', 'revenue', 'profit',
    'loss', 'dividend', 'equity', 'investment', 'interest', 'inflation',
    'balance', 'credit', 'index', 'price', 'sales', 'export', 'import',
    'growth', 'currency', 'bond', 'option', 'report', 'audit',
    'partnership', 'contract', 'capacity', 'production', 'facility',
    'management', 'financial', 'economy', 'sector', 'holding',
    'quarterly', 'annual', 'forecast', 'analyst', 'upgrade', 'downgrade',
    'IPO', 'merger', 'acquisition', 'buyback', 'capitalization',
    'trading', 'volume', 'rally', 'decline', 'surge', 'bull', 'bear'
}
FINANSAL_TERIMLER = FINANSAL_TERIMLER_TR | FINANSAL_TERIMLER_EN

# Ilgisiz haber isaretcileri (bu terimler varsa genellikle alakasiz haber)
ILGISIZ_TERIMLER = {
    'recipe', 'cooking', 'food', 'drink', 'travel', 'tourism',
    'pet bottle', 'plastic bottle', 'bottle recycling', 'weather',
    'sports score', 'celebrity', 'gossip', 'horoscope', 'movie review',
    'music album', 'video game', 'fashion', 'beauty tips'
}


#  Yardimci Fonksiyonlar

def _haber_parse(raw_news, max_adet=15):
    """Ham yfinance haber verisini standart formata donusturur."""
    haberler = []
    for item in raw_news[:max_adet]:
        content = item.get('content', item)
        baslik = content.get('title', '')
        ozet = content.get('summary', '')
        tarih = content.get('pubDate', content.get('displayTime', ''))
        kaynak = ''
        provider = content.get('provider', {})
        if isinstance(provider, dict):
            kaynak = provider.get('displayName', '')
        
        # URL cikar
        url = ''
        url_obj = content.get('canonicalUrl', content.get('clickThroughUrl', {}))
        if isinstance(url_obj, dict):
            url = url_obj.get('url', '')
        elif isinstance(url_obj, str):
            url = url_obj

        if baslik:
            haberler.append({
                'baslik': baslik,
                'ozet': ozet[:300] if ozet else '',
                'tarih': tarih[:10] if tarih else '',
                'kaynak': kaynak,
                'url': url,
                'icerik_ozeti': '',  # Sonradan doldurulacak
                'ilgililik_skoru': 1.0,  # Varsayilan: ilgili
            })
    return haberler


def _tarih_farki_metin(tarih_str):
    """Tarih string'inden goreceli metin uretir (orn: '3 gun once')."""
    if not tarih_str:
        return ""
    try:
        for fmt in ["%Y-%m-%d", "%Y-%m-%dT%H:%M:%S", "%a, %d %b %Y %H:%M:%S"]:
            try:
                dt = datetime.strptime(tarih_str[:19], fmt)
                break
            except ValueError:
                continue
        else:
            return tarih_str[:10]

        fark = datetime.now() - dt
        gun = fark.days
        if gun == 0:
            return "Bugun"
        elif gun == 1:
            return "Dun"
        elif gun < 7:
            return f"{gun} gun once"
        elif gun < 30:
            return f"{gun // 7} hafta once"
        elif gun < 365:
            return f"{gun // 30} ay once"
        else:
            return f"{gun // 365} yil once"
    except Exception:
        return tarih_str[:10] if tarih_str else ""


def _rss_haber_cek(arama_terimi, max_adet=10):
    """Google News RSS uzerinden haber ceker."""
    if not HAS_FEEDPARSER:
        return []

    haberler = []
    rss_urls = [
        f"https://news.google.com/rss/search?q={arama_terimi}&hl=tr&gl=TR&ceid=TR:tr",
        f"https://news.google.com/rss/search?q={arama_terimi}&hl=en&gl=US&ceid=US:en",
    ]

    gorulen = set()
    for url in rss_urls:
        try:
            feed = feedparser.parse(url)
            for entry in feed.entries[:max_adet]:
                baslik = entry.get('title', '')
                if not baslik or baslik.lower() in gorulen:
                    continue
                gorulen.add(baslik.lower())
                tarih_raw = entry.get('published', '')
                haberler.append({
                    'baslik': baslik,
                    'ozet': entry.get('summary', '')[:300],
                    'tarih': tarih_raw[:10] if tarih_raw else '',
                    'kaynak': 'Google News RSS',
                    'url': entry.get('link', ''),
                    'icerik_ozeti': '',
                    'ilgililik_skoru': 0.5,  # RSS daha dusuk baslangic skoru
                })
        except Exception:
            continue
    return haberler[:max_adet]


#  Ilgililik Skorlama

def _haber_ilgililik_skorla(haber, varlik_profili):
    """Bir haberin varliga ilgilililigini skorlar (0.0 - 1.0).
    
    Skorlama kriterleri:
    - Sirket adi haberde geciyorsa: +0.35
    - Sembol haberde geciyorsa: +0.25
    - Sektor/endustri anahtar kelimeleri: +0.15
    - Finansal terimler iceriyorsa: +0.15
    - Ilgisiz terimler varsa: -0.4
    """
    metin = (haber['baslik'] + ' ' + haber['ozet']).lower()
    skor = 0.0
    
    # Sirket adi kontrolu
    ad = varlik_profili.get('ad', '').lower()
    if ad and len(ad) >= 3:
        # Sirket adinin parcalarini kontrol et (en az 3 karakter)
        ad_parcalari = [p for p in ad.replace('.', ' ').replace(',', ' ').split() if len(p) >= 3]
        for parca in ad_parcalari:
            if parca.lower() not in ('inc', 'ltd', 'plc', 'the', 'and', 'co.', 'a.s'):
                if parca in metin:
                    skor += 0.35
                    break
    
    # Sembol kontrolu
    sembol = varlik_profili.get('sembol', '')
    temiz_sembol = sembol.split('.')[0].split('-')[0].split('=')[0].lower()
    if temiz_sembol and len(temiz_sembol) >= 2 and temiz_sembol in metin:
        skor += 0.25
    
    # Anahtar kelimeler (sektor/endustri)
    anahtar_kelimeler = varlik_profili.get('anahtar_kelimeler', [])
    eslesen = sum(1 for k in anahtar_kelimeler if k in metin)
    if eslesen > 0:
        skor += min(0.15, eslesen * 0.05)
    
    # Finansal terim kontrolu
    finansal_eslesen = sum(1 for t in FINANSAL_TERIMLER if t in metin)
    if finansal_eslesen >= 2:
        skor += 0.15
    elif finansal_eslesen == 1:
        skor += 0.08
    
    # Ilgisiz terim penalti
    for terim in ILGISIZ_TERIMLER:
        if terim in metin:
            skor -= 0.4
            break
    
    return max(0.0, min(1.0, skor))


def duyarlilik_analizi(metin):
    """Haber basliginin Turkce/Ingilizce finansal duyarliligini analiz eder."""
    metin_lower = metin.lower()
    olumlu = [
        'buyume', 'rekor', 'artis', 'yukselis', 'kar', 'pozitif', 'onay', 'anlasma',
        'prim', 'tavan', 'sicrama', 'kazanc', 'destek', 'basari', 'bull', 'gain',
        'profit', 'record', 'growth', 'rise', 'surge', 'strong', 'beat', 'outperform'
    ]
    olumsuz = [
        'dusus', 'zarar', 'kriz', 'enflasyon', 'kayip', 'gerileme', 'cokus', 'taban',
        'borc', 'faiz artis', 'istifa', 'ceza', 'savas', 'risk', 'dava', 'cakilma',
        'loss', 'decline', 'fall', 'drop', 'crash', 'bankruptcy', 'miss', 'struggle'
    ]
    pos = sum(1 for w in olumlu if w in metin_lower)
    neg = sum(1 for w in olumsuz if w in metin_lower)

    if pos > neg:
        return "\U0001f7e2", "Olumlu", "rgba(16, 185, 129, 0.15)", "#10B981"
    elif neg > pos:
        return "\U0001f534", "Olumsuz", "rgba(239, 68, 68, 0.15)", "#EF4444"
    else:
        return "\u26aa", "Notr", "rgba(148, 163, 184, 0.15)", "#94A3B8"


#  Web Scraping (Yerel Model icin)

def _haber_icerik_cek(url, timeout=5):
    """Haber URL'sinden makale icerigini web scraping ile ceker.
    Yalnizca yerel model modunda kullanilir.
    
    Returns:
        str: Makale metni (max 2000 karakter) veya bos string
    """
    if not HAS_SCRAPING or not url:
        return ""
    
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        resp = requests.get(url, headers=headers, timeout=timeout)
        if resp.status_code != 200:
            return ""
        
        soup = BeautifulSoup(resp.text, 'html.parser')
        
        # Script/style/nav etiketlerini kaldir
        for tag in soup.find_all(['script', 'style', 'nav', 'header', 'footer', 'aside']):
            tag.decompose()
        
        # Yaygin makale container'lari dene
        article = None
        selectors = [
            'article',
            '[class*="article-body"]',
            '[class*="story-body"]',
            '[class*="post-content"]',
            '[class*="entry-content"]',
            '[itemprop="articleBody"]',
            '.caas-body',  # Yahoo Finance
        ]
        for sel in selectors:
            found = soup.select_one(sel)
            if found:
                article = found
                break
        
        if article is None:
            # Fallback: body'den tum p etiketlerini al
            paragraphs = soup.find_all('p')
            text = ' '.join(p.get_text(strip=True) for p in paragraphs if len(p.get_text(strip=True)) > 30)
        else:
            paragraphs = article.find_all('p')
            text = ' '.join(p.get_text(strip=True) for p in paragraphs if len(p.get_text(strip=True)) > 20)
        
        # Temizle ve kisalt
        text = re.sub(r'\s+', ' ', text).strip()
        return text[:2000] if text else ""
    except Exception:
        return ""


#  Ana Haber Orkestratoru

def akilli_haber_cek(sembol, varlik_profili, min_ilgililik=0.25):
    """Coklu kaynaklardan haber ceker, filtreler ve skorlar.
    
    1. ticker.news (varliga ozel, en guvenilir)
    2. yf.Search (sirket adi ile arama)
    3. Google News RSS (finansal terimlerle zenginlestirilmis arama)
    
    Ilgililik skoru dusuk haberler filtrelenir.
    """
    tum_haberler = []
    gorulen = set()

    def _ekle(haber_listesi):
        for h in haber_listesi:
            key = h['baslik'].lower().strip()
            if key not in gorulen:
                gorulen.add(key)
                tum_haberler.append(h)

    # 1. ticker.news (en guvenilir kaynak)
    try:
        ticker = yf.Ticker(sembol)
        raw_news = ticker.news
        if raw_news:
            parsed = _haber_parse(raw_news, max_adet=15)
            # ticker.news zaten varliga ozel, yuksek baslangic skoru
            for h in parsed:
                h['ilgililik_skoru'] = 0.9
            _ekle(parsed)
    except Exception:
        pass

    # 2. yf.Search - sirket adi ile zenginlestirilmis arama
    try:
        sirket_adi = varlik_profili.get('ad', '')
        # Sirket adindan kisa arama terimi olustur
        arama_adi = sirket_adi.split('(')[0].strip() if sirket_adi else ''
        if not arama_adi or len(arama_adi) < 3:
            arama_adi = sembol.split('.')[0].split('-')[0].split('=')[0]
        
        search = yf.Search(arama_adi, news_count=10)
        if search.news:
            _ekle(_haber_parse(search.news, max_adet=10))
    except Exception:
        pass

    # 3. Google News RSS - finansal terimlerle zenginlestirilmis
    try:
        temiz_sembol = sembol.split('.')[0].split('-')[0].split('=')[0]
        sirket_adi = varlik_profili.get('ad', temiz_sembol)
        kisa_ad = sirket_adi.split('(')[0].strip().split(',')[0].strip()
        if len(kisa_ad) > 30:
            kisa_ad = temiz_sembol
        
        # Finansal baglamla arama (ilgisiz haberleri azaltmak icin)
        rss_terim = f"{kisa_ad} stock financial"
        rss_haberler = _rss_haber_cek(rss_terim, max_adet=10)
        _ekle(rss_haberler)
    except Exception:
        pass

    # Ilgililik skorlama ve filtreleme
    for h in tum_haberler:
        # ticker.news zaten yuksek skorlu, sadece diger kaynaklari skorla
        if h['ilgililik_skoru'] < 0.9:
            h['ilgililik_skoru'] = _haber_ilgililik_skorla(h, varlik_profili)
    
    # Dusuk ilgililik skorlu haberleri filtrele
    filtreli = [h for h in tum_haberler if h['ilgililik_skoru'] >= min_ilgililik]
    
    # Ilgililik skoruna gore sirala (yuksekten dusuge)
    filtreli.sort(key=lambda h: h['ilgililik_skoru'], reverse=True)
    
    # Tarih gosterimi ekle
    for h in filtreli:
        if h.get('tarih'):
            h['tarih_gosterim'] = _tarih_farki_metin(h['tarih'])
        else:
            h['tarih_gosterim'] = ''

    return filtreli[:15]
