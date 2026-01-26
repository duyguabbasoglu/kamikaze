# Kamikaze Tool Module

Teknofest SIHA Kamikaze görev yazılımı modülleri.

## Modül Yapısı

```
tool/
├── main.py          # Ana pipeline - giriş noktası
├── comms.py         # Sunucu haberleşmesi (API)
├── detection.py     # YOLOv8 nesne tespiti
├── guidance.py      # Yönlendirme hesaplamaları
├── qr_read.py       # QR kod okuma ve decode
├── utils.py         # Yardımcı fonksiyonlar (Timer, logging)
└── data_generator.py # Eğitim verisi üreteci
```

## Kullanım

### Temel Çalıştırma

```bash
# Gerçek mod - kamera ile
python main.py --camera 0

# Mock test modu (sunucu bağlantısı olmadan)
python main.py --mock

# Video dosyasından
python main.py --video path/to/video.mp4

# Model belirterek
python main.py --model path/to/best.pt --camera 0
```

### Argümanlar

| Argüman | Açıklama | Varsayılan |
|---------|----------|------------|
| `--mock` | Mock test modu | False |
| `--video` | Video dosyası yolu | None |
| `--camera` | Kamera ID | None |
| `--model` | YOLO model yolu | None |
| `--server` | Sunucu adresi | http://127.0.0.25:5000 |
| `--kadi` | Kullanıcı adı | TAKIM_001 |
| `--sifre` | Şifre | password |
| `--no-display` | Görüntü gösterme | False |

## Pipeline Akışı

```
1. Sisteme giriş yap (POST /api/giris)
2. QR koordinatını al (GET /api/qr_koordinati)
3. Kamera/video akışını başlat
4. Loop:
   ├── Frame al
   ├── Station/QR tespit et (YOLO)
   ├── Station bulunca dalış başlat
   ├── QR görünürse decode dene
   ├── Guidance hesapla
   └── Telemetri gönder (1 Hz)
5. QR decode başarılı → kamikaze_bilgisi gönder
6. GÖREV TAMAMLANDI
```

## API Formatları

### Telemetri (POST /api/telemetri_gonder)

```json
{
    "takim_numarasi": 1,
    "iha_enlem": 41.508775,
    "iha_boylam": 36.118335,
    "iha_irtifa": 38,
    "iha_dikilme": 7,
    "iha_yonelme": 210,
    "iha_yatis": -30,
    "iha_hiz": 28,
    "iha_batarya": 50,
    "iha_otonom": 1,
    "iha_kilitlenme": 1,
    "hedef_merkez_X": 300,
    "hedef_merkez_Y": 230,
    "hedef_genislik": 30,
    "hedef_yukseklik": 43,
    "gps_saati": {
        "saat": 11,
        "dakika": 38,
        "saniye": 37,
        "milisaniye": 654
    }
}
```

**NOT:** `gps_saati` alanında `gun` yok!

### Kamikaze Bilgisi (POST /api/kamikaze_bilgisi)

```json
{
    "kamikazeBaslangicZamani": {
        "saat": 11,
        "dakika": 44,
        "saniye": 13,
        "milisaniye": 361
    },
    "kamikazeBitisZamani": {
        "saat": 11,
        "dakika": 44,
        "saniye": 27,
        "milisaniye": 874
    },
    "qrMetni": "teknofest2025"
}
```

**NOT:** Kamikaze zamanlarında da `gun` yok!

## Modül Sorumlulukları

| Modül | Sorumluluğu | Yapmadığı |
|-------|-------------|-----------|
| `detection.py` | Tespit, bbox, merkez | Karar verme |
| `guidance.py` | Yönlendirme hesabı | Görüntü işleme |
| `comms.py` | Sunucu haberleşmesi | Tespit/Yönlendirme |
| `qr_read.py` | QR decode | Tespit (YOLO) |

## Bağımlılıklar

```
opencv-python
numpy
requests
pyzbar
ultralytics  # YOLO için
```

## Lisans

Teknofest 2026 - Savaşan İHA Yarışması
