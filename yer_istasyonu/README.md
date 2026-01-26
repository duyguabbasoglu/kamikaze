# Yer Istasyonu Modulu

Sunucu haberlesmesi, telemetri gonderimi ve log yonetimi.

## Sorumluluklar

- Sunucu ile API haberlesmesi
- Telemetri paketi gonderimi (1 Hz)
- Kamikaze/kilitlenme bilgisi gonderimi
- Log kaydi ve yonetimi

## YAPMADIĞI İşler

- **Tespit yapmaz** (goruntu isleme)
- **Karar vermez** (otonom kararlar)
- **Ucus kontrolu yapmaz**

## API Endpoints

| Endpoint | Method | Aciklama |
|----------|--------|----------|
| `/api/giris` | POST | Oturum acma |
| `/api/sunucusaati` | GET | Sunucu saati |
| `/api/telemetri_gonder` | POST | Telemetri gonderimi |
| `/api/kamikaze_bilgisi` | POST | Kamikaze sonucu |
| `/api/kilitlenme_bilgisi` | POST | Kilitlenme bilgisi |
| `/api/qr_koordinati` | GET | QR hedef koordinati |
| `/api/hss_koordinatlari` | GET | HSS bolgesi koordinatlari |

## Dosyalar

| Dosya | Aciklama |
|-------|----------|
| `comms.py` | Sunucu istemcisi ve API cagrilari |

## Kullanim

```python
from yer_istasyonu.comms import CommsClient

client = CommsClient("http://127.0.0.25:5000")
success, error = client.login("takim_kadi", "sifre")
coord, error = client.get_qr_coordinate()
```

## Onemli Notlar

> **TELEMETRI HIZI:** 1-2 Hz arasi. 2 Hz ustu Error 3 dondurur!

> **ZAMAN FORMATI:** `gps_saati` ve kamikaze zamanlarinda `gun` alani YOK!

## Bagimliliklar

- `requests`
- `shared/utils.py` (zaman fonksiyonlari)
