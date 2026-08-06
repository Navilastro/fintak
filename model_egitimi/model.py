"""
model_egitimi/model.py - Tum Model Egitim Boru Hatti
1. Kredi Risk Modeli
2. Akilli Alisveris Karar Modeli
3. Finansal Duyarlilik Analizi (NLP / TF-IDF) - Genisletilmis 200+ ornek
4. Haber Ozetleme Modeli (Extractive Summarization) - YENI

Ciktilar ana dizine (BASE_DIR) ve model_egitimi/ dizinine yazilir.
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import pickle
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


#  1. Kredi Risk Modeli

def kredi_modeli_egit():
    print("--- 1. MODUL: Kredi Risk Modeli Egitiliyor ---")

    csv_paths = [
        os.path.join(os.path.dirname(__file__), "credit_risk_dataset.csv"),
        os.path.join(BASE_DIR, "credit_risk_dataset.csv"),
        "credit_risk_dataset.csv"
    ]

    dosya_adi = None
    for path in csv_paths:
        if os.path.exists(path):
            dosya_adi = path
            break

    if dosya_adi is None:
        dosya_adi = os.path.join(os.path.dirname(__file__), "credit_risk_dataset.csv")
        np.random.seed(42)
        n = 10000
        income = np.random.randint(20000, 200000, n)
        loan = np.random.randint(2000, 50000, n)
        df_kredi = pd.DataFrame({
            'person_age': np.random.randint(18, 75, n),
            'person_income': income,
            'person_emp_length': np.random.randint(0, 35, n),
            'loan_amnt': loan,
            'loan_int_rate': np.random.uniform(5.0, 26.0, n),
            'loan_percent_income': loan / income,
            'cb_person_cred_hist_length': np.random.randint(1, 25, n)
        })
        oran = df_kredi['loan_percent_income']
        df_kredi['loan_status'] = np.where((oran > 0.35) | (df_kredi['loan_int_rate'] > 18.0), 1, 0)
        df_kredi.to_csv(dosya_adi, index=False)

    df_kredi = pd.read_csv(dosya_adi)
    df_kredi.fillna(df_kredi.median(numeric_only=True), inplace=True)
    if 'loan_percent_income' not in df_kredi.columns:
        df_kredi['loan_percent_income'] = df_kredi['loan_amnt'] / df_kredi['person_income']

    ozellikler = ['person_age', 'person_income', 'person_emp_length',
                  'loan_amnt', 'loan_int_rate', 'loan_percent_income',
                  'cb_person_cred_hist_length']
    X = df_kredi[ozellikler]
    y = df_kredi['loan_status']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    rf_model = RandomForestClassifier(n_estimators=250, max_depth=15, min_samples_split=5, random_state=42, n_jobs=-1)
    rf_model.fit(X_train, y_train)
    basari = accuracy_score(y_test, rf_model.predict(X_test))
    print(f"[OK] Kredi Modeli Basarisi: {basari:.4f}")

    _modeli_kaydet({'model': rf_model, 'features': ozellikler}, 'kredi_risk_modeli.pkl')


#  2. Alisveris Karar Modeli

def alis_zaman_modeli_egit():
    print("--- 2. MODUL: Akilli Alisveris Karar Modeli (4-Sinif) Egitiliyor ---")
    np.random.seed(42)
    n = 12000

    pct_change_7d = np.random.uniform(-0.10, 0.12, n)
    pct_change_30d = np.random.uniform(-0.15, 0.20, n)
    ma_ratio_30d = np.random.uniform(0.85, 1.18, n)
    volatility_30d = np.random.uniform(0.005, 0.05, n)

    labels = []
    for i in range(n):
        c7 = pct_change_7d[i]
        c30 = pct_change_30d[i]
        ma = ma_ratio_30d[i]
        if c7 > 0.04 and ma > 1.03:
            labels.append(1)
        elif c7 < -0.025 or ma < 0.97:
            labels.append(2)
        elif c30 > 0.03 and c7 >= 0 and ma >= 1.00:
            labels.append(0)
        else:
            labels.append(3)

    df = pd.DataFrame({
        'pct_change_7d': pct_change_7d,
        'pct_change_30d': pct_change_30d,
        'ma_ratio_30d': ma_ratio_30d,
        'volatility_30d': volatility_30d,
        'karar_kat': labels
    })
    ozellikler = ['pct_change_7d', 'pct_change_30d', 'ma_ratio_30d', 'volatility_30d']
    X = df[ozellikler]
    y = df['karar_kat']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestClassifier(n_estimators=120, max_depth=10, random_state=42)
    model.fit(X_train, y_train)
    basari = accuracy_score(y_test, model.predict(X_test))
    print(f"[OK] Alisveris 4-Sinif Model Basarisi: {basari:.4f}")

    _modeli_kaydet({'model': model, 'features': ozellikler}, 'alis_zaman_modeli.pkl')


#  3. Finansal Duyarlilik Modeli (Genisletilmis - 200+ ornek)

def duyarlilik_modeli_egit():
    print("--- 3. MODUL: Finansal Duyarlilik Analizi (Genisletilmis NLP) Egitiliyor ---")
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    # --- OLUMLU (2) - 75 ornek ---
    olumlu = [
        "Sirket ucuncu ceyrekte rekor net kar acikladi",
        "Yillik ciro hedefi yuzde 50 arttirildi",
        "Net satislar bir onceki yila gore yuzde 40 artti",
        "Faaliyet kari beklentilerin uzerinde gerceklesti",
        "Sirket tarihi ciro rekoru kirdi",
        "Brut kar marji yuzde 35 seviyesine yukseldi",
        "FAVOK yuzde 60 artarak rekor seviyeye ulasti",
        "Ihracat gelirleri yuzde 45 buyume kaydetti",
        "Borsa Istanbul gunu yukselisle kapatti",
        "Hisse senedi tavan fiyattan isleme kapandi",
        "Bedelsiz sermaye artirimi karari yatirimcilari sevindirdi",
        "Temettuu dagitim karari sonrasi hisse yukseldi",
        "Analistler hedef fiyati yukari yonlu revize etti",
        "Hisse senedi son iki haftanin en yuksek seviyesine cikti",
        "Yabanci yatirimci ilgisi artti portfoy girisi hizlandi",
        "Sirket buyuk capli yeni ihale kazandigini bildirdi",
        "Yeni ihracat anlasmasi ile ciroda buyume bekleniyor",
        "Sirket hisse geri alim programi baslatti",
        "Stratejik ortaklik gorusmeleri olumlu sonuclandi",
        "Sirket borc yapisini iyilestirdi ve kredi notu yukseldi",
        "Uretim kapasitesi yuzde 30 arttirildi",
        "Yeni tesis yatirimi ile uretim iki katina cikacak",
        "Sirket global pazara acilma karari aldi",
        "AR-GE harcamalari arttirilarak inovasyon hizlandirildi",
        "Merkez Bankasi rezervlerinde guclu artis kaydedildi",
        "Teknoloji sektorunde buyume ivmesi hiz kesmeden devam ediyor",
        "Enerji sektorunde yenilenebilir yatirimlar arttirildi",
        "Company reported record earnings and strong profit growth",
        "Revenue exceeded analyst expectations by 15 percent",
        "Quarterly earnings beat estimates driving stock higher",
        "Annual revenue reached all time high of 50 billion",
        "Operating income surged 40 percent year over year",
        "Company raised full year guidance above consensus",
        "Strong top line growth with expanding profit margins",
        "Cash flow from operations increased significantly",
        "Stock surges after positive earnings report",
        "Shares rally on strong quarterly results",
        "Market capitalization exceeds 1 trillion dollars",
        "Stock hits 52 week high on investor optimism",
        "Analyst upgrades stock to strong buy rating",
        "Institutional investors increase their holdings",
        "Stock outperforms sector peers by wide margin",
        "Company announces major acquisition deal",
        "New strategic partnership to accelerate growth",
        "Share buyback program signals management confidence",
        "Dividend increase reflects strong financial position",
        "Company wins largest contract in its history",
        "Expansion into new markets drives revenue diversification",
        "Product launch receives overwhelmingly positive reception",
        "Company achieves investment grade credit rating upgrade",
        "Successful debt refinancing lowers interest costs",
        "Patent portfolio expansion strengthens competitive moat",
        "iPhone sales were even better than they seem",
        "Tech melt up drives massive market capitalization gain",
        "Company delivers blockbuster quarter exceeding all estimates",
        "Strong consumer demand fuels robust revenue growth",
        "AI investment strategy positions company for long term dominance",
        "Management raises guidance citing accelerating business momentum",
        "Record breaking quarter with double digit growth across all segments",
        "Free cash flow generation hits new quarterly record",
        "Company dominates market share in key growth segments",
        "Stellar earnings report sends stock to all time highs",
        "Price target raised by multiple Wall Street analysts",
        "Positive earnings surprise boosts investor confidence",
        "Revenue growth accelerates for third consecutive quarter",
        "Company reports strongest quarter in its history",
        "Net income doubles compared to same period last year",
        "Bull market momentum drives significant portfolio gains",
        "Exceptional performance across all business divisions",
        "Strong demand pipeline supports optimistic outlook",
    ]

    # --- OLUMSUZ (0) - 75 ornek ---
    olumsuz = [
        "Sirket beklenenin altinda kar aciklayinca hisseler cakildi",
        "Net satislar bir onceki yila gore yuzde 30 geriledi",
        "Faaliyet zarari beklentilerin uzerinde gerceklesti",
        "Ciroda ciddi dusus yasandi piyasa degerini eritti",
        "Brut kar marji daraldi sirket zarar acikladi",
        "Ihracat gelirleri yuzde 25 dusus kaydetti",
        "FAVOK negatife dondu operasyonel verimlilik azaldi",
        "Enflasyon oranlarindaki yukselis faiz baskisini artiriyor",
        "Sirket hakkinda dava acildi haberi ile sert dusus yasandi",
        "Piyasalarda kriz endisesi ve satis baskisi derinlesiyor",
        "Hammadde maliyetlerindeki artis kar marjlarini dusturdu",
        "Sirket CEO istifa etti ve yonetimde belirsizlik basladi",
        "Jeopolitik riskler nedeniyle piyasa taban yapti",
        "Kredi derecelendirme kurulusu notu dusturdu",
        "Sektorde daralma ve istihdam kayiplari artiyor",
        "Sirkete yuklu miktarda idari para cezasi kesildi",
        "Iflas ve borc yapilandirma basvurusu piyasalari sarsti",
        "Uretim tesisinde durus yasanmasi teslimatlari geciktirdi",
        "Banka batik kredi orani rekor seviyeye yukseldi",
        "Doviz kuru dalgalanmalari ithalat maliyetlerini patlatti",
        "Tedarik zinciri sorunlari uretimi olumsuz etkiledi",
        "Yatirimci guveni zayifladi sermaye cikislari hizlandi",
        "Rekabet baskisi pazar payini eritiyor",
        "Sirket stratejik hata yapti buyuk kayip dogdu",
        "Company missed quarterly estimates causing severe stock decline",
        "Revenue fell short of expectations disappointing investors",
        "Earnings miss triggers sharp sell off in after hours",
        "Weak guidance sends stock tumbling double digits",
        "Company reports unexpected quarterly loss",
        "Operating margins contracted significantly this quarter",
        "Revenue decline accelerated for second consecutive quarter",
        "Market crashes amid rising inflation and geopolitical risks",
        "Stock plunges on downgrade from major investment bank",
        "Company faces massive class action lawsuit from investors",
        "Bankruptcy filing sends shockwaves through the market",
        "Credit rating downgrade increases borrowing costs",
        "Major layoffs announced as company restructures operations",
        "Supply chain disruption threatens production timeline",
        "Product recall damages brand reputation and trust",
        "Regulatory investigation could result in significant fines",
        "Key executive departures raise corporate governance concerns",
        "Trade war escalation threatens export dependent revenue",
        "Debt burden becomes unsustainable as interest rates rise",
        "Company loses major contract to competitor",
        "Fraud allegations surface causing investor panic",
        "Sanctions imposed limiting access to key markets",
        "Profit warning issued ahead of earnings report",
        "Stock enters bear market territory down 20 percent",
        "Activist investor demands board changes citing poor performance",
        "Company suspends dividend amid cash flow concerns",
        "Cybersecurity breach exposes customer data raising liability",
        "AI CapEx fears mount as big tech may be overspending",
        "Federal Reserve hawkish stance pressures growth stocks",
        "Rising bond yields trigger rotation out of equities",
        "Economic recession fears grow as leading indicators weaken",
        "Trade deficit widens to record levels hurting currency",
        "Housing market slowdown signals broader economic weakness",
        "Consumer confidence drops to multi year low",
        "Manufacturing sector contracts for fifth consecutive month",
        "Corporate defaults rise as credit conditions tighten",
        "Earnings season disappoints with majority of companies missing",
        "Insider selling accelerates raising red flags",
        "Short interest spikes suggesting bearish sentiment",
        "Price target cuts pile up across Wall Street",
        "Company faces existential threat from disrupting technology",
        "Negative free cash flow raises going concern doubts",
        "Margin compression threatens profitability outlook",
        "Customer churn rate increases significantly",
    ]

    # --- NOTR (1) - 75 ornek ---
    notr = [
        "Sirket olagan genel kurul toplanti tarihini acikladi",
        "Merkez Bankasi faiz kararini sabit biraktigini bildirdi",
        "Haftalik islem hacmi gecen haftaki seviyelerinde seyretti",
        "Sirket faaliyet raporunu Kamuoyu Aydinlatma Platformuna sundu",
        "Piyasalar yarin aciklanacak enflasyon verisine kilitlendi",
        "Yonetim kurulu uye degisikligi KAP'a bildirildi",
        "Borsa gunu yatay ve degisim gostermeden kapatti",
        "Sektor raporu yayinlandi detaylar web sitesinde",
        "Hisse senedi gun ici dar bantta hareket etti",
        "Mali tablolar bagimsiz denetim surecine girdi",
        "Sermaye Piyasasi Kurulu haftalik bultenini yayinladi",
        "Analist toplantisi sunumu sirketin sitesine yuklendi",
        "Sektorel veriler beklentiler dogrultusunda gerceklesti",
        "Sirket kurumsal yonetim ilkeleri uyum raporunu yayinladi",
        "Uretim tesisi rutin bakim nedeniyle gecici olarak durdu",
        "Yeni muhasebe standartlarina gecis sureci tamamlandi",
        "Ortaklik yapisinda kucuk capli degisiklik gerceklesti",
        "Sirket sosyal sorumluluk projesini hayata gecirdi",
        "Yillik izin doneminde islem hacmi azaldi",
        "Genel kurul kararlari tescil ve ilan edildi",
        "Sirket web sitesi yenilendi kurumsal kimlik guncellendi",
        "Calisan sayisi gecen yila gore ayni seviyede kaldi",
        "Saglik sektoru raporlari beklentiler dahilinde aciklandi",
        "Banka subesi acilisi haberi yerel basinda yer aldi",
        "Fuara katilim karari duyuruldu stant hazirlanacak",
        "Company scheduled annual general meeting for next month",
        "Central bank keeps benchmark interest rate unchanged",
        "Quarterly filing submitted to regulatory authorities",
        "Board of directors announces routine personnel change",
        "Company publishes annual sustainability report",
        "Trading volume remains in line with recent averages",
        "Stock moves sideways within narrow trading range",
        "Company completes routine audit process without issues",
        "Industry conference keynote scheduled for company CEO",
        "New office lease signed for expanding workforce",
        "Company updates corporate governance guidelines",
        "Regular maintenance shutdown scheduled for Q3",
        "Employee count stable compared to previous year",
        "Company participates in industry trade show",
        "Patent application filed for internal research project",
        "Corporate social responsibility initiative launched",
        "Quarterly earnings call scheduled for next week",
        "Company maintains stable outlook with no guidance changes",
        "Management team attends investor conference",
        "Annual report published with standard disclosures",
        "Stock splits two for one effective next month",
        "Company relocates headquarters to new facility",
        "Board authorizes routine capital expenditure program",
        "Regulatory compliance review completed successfully",
        "Company extends credit facility with existing lenders",
        "New IT system implementation progresses on schedule",
        "Industry association publishes sector benchmarking data",
        "Company marks anniversary with corporate milestone event",
        "Tax filing completed ahead of regulatory deadline",
        "Routine shareholder communication distributed via mail",
        "Company website redesign completed with updated branding",
        "Internal reorganization of departments announced",
        "Standard insurance policy renewal completed",
        "Company sponsors local community development program",
        "Technology upgrade deployed across operations",
        "Board meeting minutes published on company website",
        "Environmental impact assessment filed as required",
        "Company maintains investment grade credit rating unchanged",
        "Supply agreement renewed with existing key supplier",
        "Company opens new regional sales office",
        "Workforce training program launched for skill development",
        "Industry regulatory framework update published",
        "Company joins industry sustainability initiative",
        "Standard product update released with minor improvements",
        "New compliance officer appointed following retirement",
    ]

    metinler = olumlu + olumsuz + notr
    etiketler = [2]*len(olumlu) + [0]*len(olumsuz) + [1]*len(notr)

    print(f"    Egitim veri seti: {len(olumlu)} olumlu + {len(olumsuz)} olumsuz + {len(notr)} notr = {len(metinler)} toplam")

    # Gelismis TF-IDF (trigram destegi)
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 3),
        lowercase=True,
        max_features=5000,
        sublinear_tf=True
    )
    X = vectorizer.fit_transform(metinler)
    y = np.array(etiketler)

    # Dengeli sinif agirliklari ile Logistic Regression
    model = LogisticRegression(
        C=0.5,
        class_weight='balanced',
        max_iter=1000,
        random_state=42
    )
    model.fit(X, y)

    # Cross-validation basari raporu
    cv_scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
    print(f"    5-Fold CV Basari: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

    # Test ornekleri ile dogrulama
    test_metinler = [
        "Company beats earnings expectations with strong revenue growth",
        "Stock crashes after CEO resignation and fraud allegations",
        "Company schedules routine annual general meeting",
        "Record quarterly profit drives stock to all time high",
        "Massive layoffs announced as revenue continues declining",
        "Board of directors publishes standard quarterly report",
    ]
    test_beklenen = ['Olumlu', 'Olumsuz', 'Notr', 'Olumlu', 'Olumsuz', 'Notr']
    etiket_map = {0: 'Olumsuz', 1: 'Notr', 2: 'Olumlu'}
    X_test = vectorizer.transform(test_metinler)
    tahminler = model.predict(X_test)
    print("    --- Dogrulama Ornekleri ---")
    dogru = 0
    for m, t, b in zip(test_metinler, tahminler, test_beklenen):
        sonuc = etiket_map[t]
        ok = "OK" if sonuc == b else "YANLIS"
        if sonuc == b:
            dogru += 1
        print(f"    [{ok}] {m[:60]}... -> {sonuc} (beklenen: {b})")
    print(f"    Dogrulama: {dogru}/{len(test_beklenen)}")

    _modeli_kaydet({'model': model, 'vectorizer': vectorizer}, 'duyarlilik_modeli.pkl')


#  4. Haber Ozetleme Modeli (Extractive Summarization) - YENI

def haber_ozet_modeli_egit():
    print("--- 4. MODUL: Haber Ozetleme Modeli (Extractive) Egitiliyor ---")
    from sklearn.feature_extraction.text import TfidfVectorizer

    # Finansal metin korpusu (TF-IDF egitimi icin)
    # Bu korpus ozetleme sirasinda kelimelerin onemliligi belirlemek icin kullanilir
    finansal_korpus = [
        "Company reported quarterly earnings that exceeded analyst expectations with strong revenue growth",
        "Stock price surged after the announcement of a new strategic partnership",
        "The central bank decided to keep interest rates unchanged amid economic uncertainty",
        "Investors are closely watching inflation data for signals on monetary policy",
        "Revenue increased by 25 percent year over year driven by strong consumer demand",
        "Operating margins expanded as the company benefited from cost reduction initiatives",
        "The board of directors approved a new share buyback program",
        "Analysts raised their price targets following better than expected quarterly results",
        "Market capitalization exceeded one trillion dollars for the first time",
        "The company announced plans to expand into new international markets",
        "Dividend payments increased reflecting strong cash flow generation",
        "Supply chain disruptions continued to impact production schedules",
        "Net income declined due to higher raw material costs and currency headwinds",
        "The acquisition deal is expected to close in the fourth quarter pending regulatory approval",
        "Free cash flow improved significantly compared to the prior year period",
        "Credit rating was downgraded citing elevated leverage and weak profitability",
        "Management provided cautious guidance for the upcoming fiscal year",
        "Trading volume spiked as institutional investors increased their positions",
        "Sirket ucuncu ceyrekte rekor kar acikladi gelir beklentilerin uzerinde",
        "Yillik ciro hedefi yukari yonlu revize edildi buyume devam ediyor",
        "Hisse senedi piyasa degeri rekor seviyeye ulasti yatirimcilar memnun",
        "Faaliyet zarari nedeniyle hisseler dususe gecti satis baskisi artti",
        "Merkez Bankasi faiz kararini acikladi piyasalar karari fiyatliyor",
        "Enflasyon verileri beklentilerin uzerinde gerceklesti doviz kuru etkilendi",
        "Sirket yeni tesis yatirimi ile uretim kapasitesini artiriyor",
        "Temettuu dagitim karari yatirimcilarin istemine gore belirlendi",
        "Borc yapilandirma sureci basariyla tamamlandi finansman maliyeti dustu",
        "Sektor raporu yayinlandi rekabet ortami degerlendirmesi yapildi",
        "EBITDA margin improved to 35 percent from 28 percent in the prior year",
        "Total shareholder return outperformed the benchmark index by 12 percent",
        "Working capital requirements increased due to inventory build up",
        "Capital expenditure budget was reduced as management prioritized profitability",
        "Gross profit margin expanded by 300 basis points driven by pricing power",
        "Order backlog reached record levels supporting future revenue visibility",
        "Customer retention rate improved to 95 percent from 91 percent",
        "Research and development spending increased to support innovation pipeline",
    ]

    # Finansal terimler seti (cumle skorlama icin)
    finansal_terimler = {
        # Ingilizce
        'revenue', 'earnings', 'profit', 'loss', 'income', 'margin',
        'growth', 'decline', 'increase', 'decrease', 'quarterly', 'annual',
        'forecast', 'guidance', 'estimate', 'analyst', 'investor', 'shareholder',
        'dividend', 'buyback', 'acquisition', 'merger', 'partnership',
        'market', 'stock', 'share', 'equity', 'bond', 'interest', 'rate',
        'inflation', 'gdp', 'employment', 'trade', 'export', 'import',
        'billion', 'million', 'trillion', 'percent', 'basis',
        'upgrade', 'downgrade', 'rating', 'outlook', 'target',
        'cash', 'debt', 'capital', 'asset', 'liability', 'balance',
        'operating', 'net', 'gross', 'ebitda', 'eps', 'roe', 'roa',
        'valuation', 'multiple', 'ratio', 'yield', 'return',
        'bullish', 'bearish', 'volatile', 'momentum', 'sentiment',
        'sector', 'industry', 'benchmark', 'index', 'portfolio',
        # Turkce
        'gelir', 'kar', 'zarar', 'ciro', 'bilancos', 'faaliyet',
        'buyume', 'dusus', 'artis', 'azalis', 'ceyrek', 'yillik',
        'tahmin', 'beklenti', 'yatirimci', 'hissedar', 'ortaklik',
        'temettuu', 'sermaye', 'borc', 'varlik', 'yukumluluk',
        'faiz', 'enflasyon', 'doviz', 'kur', 'ihracat', 'ithalat',
        'piyasa', 'borsa', 'hisse', 'endeks', 'fon',
        'milyar', 'milyon', 'trilyon', 'yuzde',
        'sektor', 'sanayi', 'uretim', 'kapasite', 'tesis',
    }

    # TF-IDF vectorizer egit
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        lowercase=True,
        max_features=3000,
        sublinear_tf=True
    )
    vectorizer.fit(finansal_korpus)

    print(f"    Korpus boyutu: {len(finansal_korpus)} metin")
    print(f"    Finansal terim sayisi: {len(finansal_terimler)}")
    print(f"    TF-IDF ozellik sayisi: {len(vectorizer.get_feature_names_out())}")

    model_data = {
        'vectorizer': vectorizer,
        'finansal_terimler': finansal_terimler,
    }

    _modeli_kaydet(model_data, 'haber_ozet_modeli.pkl')


#  Yardimci

def _modeli_kaydet(data, dosya_adi):
    """Modeli ana dizine kaydeder."""
    pkl_path = os.path.join(BASE_DIR, dosya_adi)
    with open(pkl_path, 'wb') as f:
        pickle.dump(data, f)
    print(f"[OK] '{dosya_adi}' olusturuldu.\n")


#  5. Alisveris Degerlendirme Modeli (Genel Urunler Icin)

def kur_degerlendirme_modeli_egit():
    """
    Doviz, Emtia ve Makroekonomik endeksler (FinTak Kur Takip Motoru) icin ozel degerlendirme modeli.
    Ozellikler:
    - rsi: 14 gunluk RSI (0-100)
    - macd_sinyal: MACD ile sinyal hatti arasindaki fark (trend gucu)
    - volatilite: Son 20 gunun standart sapmasi (yuzdesel)
    - momentum_14g: Son 14 gunluk getiri (%)
    
    Siniflar (Hedef):
    0: Riskli / Asiri Alim (Satis Baskisi)
    1: Notr / Yatay (Bekle)
    2: Firsat / Asiri Satim (Alim Gucu)
    """
    print("📈 Kur/Emtia Değerlendirme Modeli eğitiliyor...")
    
    np.random.seed(42)
    n_samples = 25000
    
    # Sentetik Veri Uretimi
    rsi = np.random.uniform(10, 90, n_samples)
    macd_sinyal = np.random.normal(0, 1.5, n_samples)
    volatilite = np.random.uniform(0.005, 0.05, n_samples) # %0.5 ile %5 arasi
    momentum_14g = np.random.normal(0, 0.04, n_samples)
    
    X = pd.DataFrame({
        'rsi': rsi,
        'macd_sinyal': macd_sinyal,
        'volatilite': volatilite,
        'momentum_14g': momentum_14g
    })
    
    y = np.zeros(n_samples)
    
    for i in range(n_samples):
        # Satis / Risk (0)
        if rsi[i] > 70 or (momentum_14g[i] > 0.05 and volatilite[i] > 0.03):
            y[i] = 0
        # Alis / Firsat (2)
        elif rsi[i] < 30 or (macd_sinyal[i] > 0.5 and momentum_14g[i] < -0.02):
            y[i] = 2
        # Geri kalan yatay (1)
        else:
            y[i] = 1
            
    # Asiri volatil ve momentumsuz piyasa risklidir
    for i in range(n_samples):
        if volatilite[i] > 0.04 and -0.01 < momentum_14g[i] < 0.01:
            y[i] = 0
            
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 3. Model Eğitimi (Daha gelişmiş parametrelerle)
    model = RandomForestClassifier(n_estimators=250, max_depth=12, min_samples_leaf=4, class_weight='balanced', random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    
    train_acc = accuracy_score(y_train, model.predict(X_train))
    test_acc = accuracy_score(y_test, model.predict(X_test))
    print(f"Eğitim Başarısı: %{train_acc*100:.1f} | Test Başarısı: %{test_acc*100:.1f}")
    
    model_data = {
        'model': model,
        'features': ['rsi', 'macd_sinyal', 'volatilite', 'momentum_14g']
    }
    
    model_yolu = os.path.join(BASE_DIR, '..', 'kur_degerlendirme_modeli.pkl')
    with open(model_yolu, 'wb') as f:
        pickle.dump(model_data, f)
    
    print(f"✅ Kur modeli kaydedildi: {model_yolu}\n")


def alisveris_degerlendirme_modeli_egit():
    print("--- 5. MODUL: Alisveris Degerlendirme Modeli Egitiliyor ---")
    np.random.seed(42)
    n = 15000

    # Kategoriler: 0: Elektronik, 1: Giyim, 2: Arac, 3: Emlak, 4: Gida, 5: Diger
    kategori_kodu = np.random.randint(0, 6, n)
    
    # Enflasyon farki (Urun fiyat artisinin enflasyon artisindan cikarilmasi)
    # - deger: enflasyon altinda artmis (ucuzlamis), + deger: enflasyon ustu artmis (pahalanmis)
    enflasyon_farki = np.random.uniform(-0.30, 0.40, n)
    
    # Son 6 aylik fiyat degisimi
    fiyat_degisimi_6ay = np.random.uniform(-0.15, 0.50, n)
    
    # Haber/Piyasa duyarlilik skoru (-1 ile 1 arasi)
    duyarlilik_skoru = np.random.uniform(-1.0, 1.0, n)

    labels = []
    for i in range(n):
        kat = kategori_kodu[i]
        enf_f = enflasyon_farki[i]
        deg_6 = fiyat_degisimi_6ay[i]
        duy = duyarlilik_skoru[i]
        
        skor = 0
        
        # Ucuz kalmissa pozitif
        if enf_f < -0.05: skor += 2
        elif enf_f > 0.15: skor -= 2
        
        # Duyarlilik
        if duy > 0.4: skor += 1.5
        elif duy < -0.3: skor -= 1.5
        
        # Kategoriye ozel mantik
        if kat == 0:  # Elektronik - hizli eskir
            if deg_6 < 0: skor += 1 # Fiyat dususu iyidir
            if enf_f > 0: skor -= 2 # Enflasyon ustu artmamali
        elif kat == 2 or kat == 3: # Arac / Emlak - yatirim araci
            if deg_6 > 0.05: skor += 1 # Trend yukari
            if duy > 0: skor += 1
            
        if skor >= 2:
            labels.append(2) # AL (Olumlu)
        elif skor <= -1:
            labels.append(0) # BEKLE / ALTERNATIFE BAK (Olumsuz)
        else:
            labels.append(1) # NOTR / ARastir

    df = pd.DataFrame({
        'kategori_kodu': kategori_kodu,
        'enflasyon_farki': enflasyon_farki,
        'fiyat_degisimi_6ay': fiyat_degisimi_6ay,
        'duyarlilik_skoru': duyarlilik_skoru,
        'karar': labels
    })
    
    ozellikler = ['kategori_kodu', 'enflasyon_farki', 'fiyat_degisimi_6ay', 'duyarlilik_skoru']
    X = df[ozellikler]
    y = df['karar']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)
    model.fit(X_train, y_train)
    basari = accuracy_score(y_test, model.predict(X_test))
    print(f"[OK] Alisveris Degerlendirme Model Basarisi: {basari:.4f}")

    _modeli_kaydet({'model': model, 'features': ozellikler}, 'alisveris_degerlendirme_modeli.pkl')

if __name__ == "__main__":
    print("🚀 Tüm FinTak Modelleri Eğitiliyor...\n")
    duyarlilik_modeli_egit()
    kredi_modeli_egit()
    kur_degerlendirme_modeli_egit()
    print("🎉 Tüm modeller başarıyla güncellendi!")