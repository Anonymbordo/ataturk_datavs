# Audio Data Preprocessing Mini Project

## Title
**Audio Preprocessing Pipeline for Historical Speech Data: A Case Study on Ataturk Speeches**

## 1. Veri Seti Tanimi

Bu mini projede veri seti, Mustafa Kemal Ataturk'un tarihi konusmalarindan elde edilen `.wav` uzantili ses kayitlarindan olusur. Ders kapsami icin 5-10 dosyalik kucuk bir koleksiyon yeterlidir. Eger arsivde tek bir uzun konusma kaydi varsa, bu kayit anlamli parcalara bolunerek veri seti olusturulabilir.

### Onerilen mini dataset

| Dosya | Icerik | Yaklasik Sure |
|---|---|---:|
| `speech_01_10th_year_opening.wav` | 10. Yil Nutku giris bolumu | 30-60 sn |
| `speech_02_10th_year_reforms.wav` | Cumhuriyet reformlari vurgusu | 30-60 sn |
| `speech_03_10th_year_nation.wav` | Millet ve birlik temasi | 30-60 sn |
| `speech_04_10th_year_future.wav` | Gelecek vizyonu | 30-60 sn |
| `speech_05_10th_year_closing.wav` | Kapanis ve hitap bolumu | 30-60 sn |
| `speech_06_parliament_excerpt.wav` | Meclis konusmasi kesiti | 30-60 sn |

### Ornek klasor yapisi

```text
ataturk_audio_project/
├── dataset/
│   ├── raw/
│   │   ├── speech_01_10th_year_opening.wav
│   │   ├── speech_02_10th_year_reforms.wav
│   │   ├── speech_03_10th_year_nation.wav
│   │   ├── speech_04_10th_year_future.wav
│   │   ├── speech_05_10th_year_closing.wav
│   │   └── speech_06_parliament_excerpt.wav
│   └── metadata.csv
├── outputs/
│   ├── processed_audio/
│   └── plots/
├── preprocess_audio.py
└── mini_project.md
```

Not: Bu repository'de su anda `dataset/` altinda tek bir uzun `.wav` dosyasi bulunuyor. Ders sunumu icin bu kaydin birden fazla klibe ayrilmasi veya benzer konusmalarla genisletilmesi uygundur.

## 2. Audio Preprocessing Pipeline

Bu calismada uygulanan pipeline asagidaki adimlardan olusur:

1. **Noise Reduction**
   Kaydin ilk kisa bolumu gurultu profili olarak kabul edilir. Kisa zamanli Fourier donusumu (STFT) ile frekans alani elde edilir ve basit spectral gating uygulanir.

2. **Normalization**
   Ses genligi en yuksek tepe degerine gore yeniden olceklendirilir. Böylece tum kayitlar benzer ses seviyesine getirilir.

3. **Resampling**
   Ham ses 44.1 kHz veya farkli bir ornekleme hizinda olsa bile model uyumlulugu icin 16 kHz'e donusturulur.

4. **Silence Removal**
   `librosa.effects.split()` ile dusuk enerjili ve anlamsal bilgi tasimayan sessiz bolgeler temizlenir.

5. **Feature Extraction**
   Islenmis sesten 13 boyutlu MFCC (Mel-Frequency Cepstral Coefficients) cikarilir. MFCC, konusma tanima ve siniflandirma problemlerinde yaygin olarak kullanilir.

## 3. Python Kodlari

Bu projede ana betik [`preprocess_audio.py`](/Users/murathandede/Desktop/websitesi/ataturk_audio_project/preprocess_audio.py) dosyasidir. Kod `librosa`, `numpy` ve `matplotlib` kutuphanelerini kullanir.

### Calistirma

```bash
pip install -r requirements.txt
python3 preprocess_audio.py --data-dir dataset --create-dataset --clip-duration 45 --clips-per-file 3
```

### Kodun yaptiklari

- Uzun `.wav` dosyalarindan 45 saniyelik kisa klipler olusturur
- `outputs/dataset_metadata.csv` dosyasina mini dataset bilgisini yazar
- Gurultu azaltma uygular
- Ses seviyesini normalize eder
- 16 kHz'e yeniden ornekler
- Sessiz kisimlari kaldirir
- MFCC cikarir
- Islenmis sesi `outputs/processed_audio/` altina yazar
- Waveform, spectrogram ve MFCC grafiklerini `outputs/plots/` altina kaydeder
- `outputs/preprocessing_summary.csv` dosyasinda sure ve MFCC boyutlarini raporlar

## 4. Sonuclarin Gorsellestirilmesi

Uretilen grafikler sunum veya posterde dogrudan kullanilabilir:

- **Ham ses vs. islenmis ses waveform karsilastirmasi**
- **Pipeline waveform grafigi:** raw, denoised, normalized, resampled, silence removed
- **Ham ses vs. islenmis ses spectrogram karsilastirmasi**
- **MFCC isı haritasi**
- **Feature overview:** spectrogram, chroma, zero crossing rate
- **Dataset processing metrics:** ham ve islenmis sure / sample rate karsilastirmasi

Beklenen gozlemler:

- Gurultu azaltmadan sonra arka plan enerjisi azalir.
- Normalizasyondan sonra tepe genlikleri standardize olur.
- Sessizlik temizleme sonrasi toplam sure kisalir.
- MFCC temsili, konusma segmentlerinin akustik yapisini daha kompakt bir ozellik uzayina tasir.

## 5. Poster Icerigi

### Title
**Audio Preprocessing Pipeline for Historical Speech Data: A Case Study on Ataturk Speeches**

### Introduction
Historical speech recordings often contain background noise, non-uniform volume, silent intervals, and inconsistent sampling rates. These issues reduce the effectiveness of machine learning models. Therefore, preprocessing is essential before applying speech classification, speaker identification, or archival analysis methods.

### Dataset
The dataset consists of a small collection of digitized Ataturk speech recordings stored in WAV format. For this mini project, a 5-10 file subset is sufficient. Each file corresponds to a short speech segment or archival excerpt and includes historical speech characteristics such as recording artifacts, room noise, and pauses.

### Methodology
The preprocessing pipeline contains five stages:

1. Noise reduction using spectral gating
2. Amplitude normalization
3. Resampling from 44.1 kHz to 16 kHz
4. Silence removal using energy-based segmentation
5. MFCC extraction for machine learning-ready features

### Results
The processed audio is cleaner, more uniform, and shorter due to silence removal. Waveform and spectrogram comparisons show lower background energy and a more compact signal structure. MFCC visualizations demonstrate that the acoustic information can be represented in a form suitable for downstream machine learning tasks.

### Conclusion
This mini project shows that even a simple preprocessing pipeline can substantially improve the usability of historical speech recordings. The resulting outputs are appropriate for tasks such as speech analysis, content classification, and archival machine learning applications.

## 6. Poster Basligi Onerisi

**Audio Preprocessing Pipeline for Historical Speech Data: A Case Study on Ataturk Speeches**
