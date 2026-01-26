# Kamikaze - Teknofest Savasan IHA 2026

Kamikaze gorev modulu - SIHA monorepo'nun bir parcasi.

## Monorepo Yapisi

```
kamikaze/
├── goruntu_isleme/       # Tespit modulu
│   ├── detection.py      # YOLOv8 nesne tespiti
│   ├── qr_read.py        # QR kod okuma
│   └── README.md
├── otonom/               # Otonom ucus ve karar
│   ├── guidance.py       # Yonlendirme hesaplari
│   ├── kamikaze/         # Kamikaze gorev pipeline
│   │   └── main.py
│   └── README.md
├── yer_istasyonu/        # Sunucu haberlesmesi
│   ├── comms.py          # API istemcisi
│   └── README.md
├── shared/               # Paylasilan kod
│   ├── utils.py          # Timer, logging, zaman
│   ├── protocol/         # JSON Schema tanimlari
│   │   ├── telemetri_v1.json
│   │   └── kamikaze_bilgisi_v1.json
│   └── README.md
├── tool/                 # Eski kod (legacy)
├── data_gen/             # Egitim verisi ureteci
├── training/             # Model egitim
└── jetson/               # Jetson deploy
```

## Modul Sorumluluklari

| Modul | Sorumluluk | YAPMADIĞI |
|-------|------------|-----------|
| `goruntu_isleme` | Tespit, bbox, QR okuma | Karar vermez |
| `otonom` | Kacinma, kilitlenme, kamikaze | Goruntu islemez |
| `yer_istasyonu` | Sunucu haberlesmesi | Tespit/karar vermez |
| `shared` | Ortak kod, protokoller | - |

## Hizli Baslangiç

### Gereksinimler

```bash
pip install opencv-python numpy requests pyzbar ultralytics
```

### Calistirma

```bash
# Mock mod (sunucu baglantisi olmadan)
python -m otonom.kamikaze.main --mock

# Kamera ile
python -m otonom.kamikaze.main --camera 0 --model model.pt

# Video ile
python -m otonom.kamikaze.main --video test.mp4
```

## API Formatlari

### Telemetri (1 Hz)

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

> ⚠️ `gps_saati` icinde `gun` alani **YOKTUR**!

### Kamikaze Bilgisi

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

## Kontrat Uyumu

Bu repo asagidaki dokumanlara uygundur:

- ✅ Gemini Project Standards (Vibe Coding Contract)
- ✅ SIHA Haberlesme Dokumani 2025
- ✅ Savasan IHA Yarisma Sartnamesi 2026

## Gelistirme

### Isimlendirme Kurallari

| Oge | Format | Ornek |
|-----|--------|-------|
| Degisken | lowerCamelCase | `hedefMerkez` |
| Fonksiyon | lowerCamelCase | `hesaplaKonum()` |
| Sinif | PascalCase | `TelemetriPaketi` |
| Sabit | UPPER_SNAKE_CASE | `MAX_HIZ` |
| Dosya | snake_case | `qr_read.py` |

### Turkce Karakter

Kod, dosya, degisken, fonksiyon veya sinif isimlerinde **YASAKTIR**.

## Lisans

Teknofest 2026 - Savasan IHA Yarismasi