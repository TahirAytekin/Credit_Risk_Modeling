# Credit Risk Modeling — Kredi Risk Tahmin Uygulaması

Makine öğrenmesi kullanarak kredi başvuru sahiplerini yüksek veya düşük risk olarak sınıflandıran, Streamlit tabanlı interaktif bir kredi risk tahmin uygulaması.

---

## Özellikler

- **Otomatik Risk Sınıflandırması** — ExtraTreesClassifier ile İYİ / KÖTÜ risk etiketi üretme
- **İnteraktif Web Arayüzü** — Kullanıcı dostu form ile anlık tahmin
- **Çoklu Değişken Desteği** — Yaş, gelir, konut durumu, hesap bilgileri ve kredi amacı
- **Eğitilmiş Model** — German Credit Dataset üzerinde önceden eğitilmiş `.pkl` modeli
- **Kategorik Encoding** — 5 ayrı encoder ile metin değerlerinin sayısala dönüştürülmesi

---

## Teknolojiler

| Teknoloji | Kullanım Amacı |
|-----------|----------------|
| Python | Ana programlama dili |
| Streamlit | Web arayüzü |
| scikit-learn | ExtraTreesClassifier modeli |
| Pandas | Veri işleme |
| NumPy | Sayısal hesaplama |
| Matplotlib | Görselleştirme |

---

## Kurulum

### Gereksinimler

- Python 3.8+

### Adım 1 — Repoyu klonla

```bash
git clone https://github.com/TahirAytekin/Credit_Risk_Modeling.git
cd Credit_Risk_Modeling
```

### Adım 2 — Bağımlılıkları yükle

```bash
pip install -r requirements.txt
```

### Adım 3 — Uygulamayı çalıştır

```bash
streamlit run app.py
```

Tarayıcıda `http://localhost:8501` adresinde açılır.

---

## Kullanım

Uygulama açıldığında aşağıdaki bilgileri girin:

| Alan | Açıklama | Örnek |
|------|----------|-------|
| Yaş | Başvuru sahibinin yaşı | 35 |
| Cinsiyet | Erkek / Kadın | Erkek |
| İş Durumu | İşletme seviyesi | Skilled |
| Konut Durumu | Mülk sahibi / kiracı | Own |
| Tasarruf Hesabı | Bakiye seviyesi | Moderate |
| Çek Hesabı | Bakiye seviyesi | Little |
| Kredi Tutarı | Talep edilen miktar ($) | 5000 |
| Kredi Vadesi | Ay cinsinden | 24 |
| Kredi Amacı | Araç, mobilya, eğitim vb. | Car |

**Tahmin** butonuna tıklandığında model sonucu görüntüler:
- **İYİ** — Düşük risk, kredi onaylanabilir
- **KÖTÜ** — Yüksek risk, dikkatli değerlendirme gerekli

---

## Model Bilgisi

| Özellik | Detay |
|---------|-------|
| Algoritma | ExtraTreesClassifier |
| Veri Seti | German Credit Dataset |
| Model Dosyası | `extra_trees_credit_model.pkl` |

---

## Proje Yapısı

```
Credit_Risk_Modeling/
├── app.py                          # Streamlit web arayüzü
├── main.py                         # Model eğitim ve değerlendirme scripti
├── german_credit_data.csv          # Eğitim veri seti
├── extra_trees_credit_model.pkl    # Eğitilmiş model
├── requirements.txt                # Python bağımlılıkları
└── *.pkl                           # Kategorik encoder dosyaları
```

---

## Lisans

MIT License
