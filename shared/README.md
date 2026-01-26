# Shared - Paylasilan Kod

Tum moduller tarafindan kullanilan ortak kod ve protokoller.

## Icerik

| Klasor/Dosya | Aciklama |
|--------------|----------|
| `protocol/` | JSON Schema veya Protobuf tanimlari |
| `utils.py` | Yardimci fonksiyonlar (Timer, logging, zaman) |

## Utils Fonksiyonlari

### Zaman Fonksiyonlari

| Fonksiyon | Kullanim | `gun` Alani |
|-----------|----------|-------------|
| `get_gps_time()` | Telemetri paketi | ❌ YOK |
| `get_kamikaze_time()` | Kamikaze zamanlari | ❌ YOK |
| `parse_server_time()` | Sunucu cevabi | ✅ VAR |
| `format_time()` | String formatlama | Otomatik |

### Timer Sinifi

```python
from shared.utils import Timer

timer = Timer(deadline_seconds=2.0)
timer.start()

if timer.is_expired():
    print("Deadline missed!")
```

### FrameRateLimiter Sinifi

```python
from shared.utils import FrameRateLimiter

limiter = FrameRateLimiter(fps=1.0)  # 1 Hz

if limiter.should_send():
    send_telemetry()
```

## Protokol Versiyonlama

- `v1`: Ilk versiyon
- `v2`: Geri uyumlu guncellemeler

Yeni protokol eklenirken eski versiyonlar korunur.
