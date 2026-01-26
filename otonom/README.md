# Otonom Modulu

Kacinma, kilitlenme ve kamikaze state yonetimi.

## Sorumluluklar

- Kamikaze gorev state machine
- HSS kacinma kararlari
- Gudum (guidance) hesaplamalari
- Kilitlenme durumu yonetimi

## YAPMADIĞI İşler

- **Goruntu islemez** (detection, QR okuma)
- **Sunucu ile dogrudan haberlesme yapmaz**

## Alt Moduller

| Klasor | Aciklama |
|--------|----------|
| `kamikaze/` | Kamikaze gorev pipeline |
| `guidance.py` | Yonlendirme hesaplamalari |

## Dosyalar

| Dosya | Aciklama |
|-------|----------|
| `guidance.py` | Roll/pitch komut hesabi, mesafe tahmini |
| `kamikaze/main.py` | Ana kamikaze pipeline |

## State Machine

```
IDLE -> APPROACH -> DIVE -> QR_READ -> COMPLETE
          |                    |
          v                    v
       ABORT              SEND_INFO
```

## Kullanim

```python
from otonom.guidance import GuidanceCalculator

calc = GuidanceCalculator(frame_width=640, frame_height=480)
cmd = calc.compute_guidance_command(target_center, bbox_size)
```

## Bagimliliklar

- `numpy`
- Goruntu isleme modulu (detection sonuclari)
- Yer istasyonu modulu (sunucu haberlesmesi)
