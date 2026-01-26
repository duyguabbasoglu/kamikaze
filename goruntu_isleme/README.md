# Goruntu Isleme Modulu

Rakip IHA tespiti ve QR kod okuma modulu.

## Sorumluluklar

- Rakip IHA tespiti (YOLO)
- Bounding box ve merkez hesaplama
- QR kod okuma ve decode

## YAPMADIĞI İşler

- **Karar vermez** (hangi manevraya girilecegi)
- **Manevra yapmaz** (ucus kontrolu)
- **Sunucu haberlesmesi yapmaz**

## Dosyalar

| Dosya | Aciklama |
|-------|----------|
| `detection.py` | YOLOv8 nesne tespiti |
| `qr_read.py` | QR kod okuma ve decode |

## Giris/Cikis

### Giris
- Video frame (BGR numpy array)

### Cikis
- Detection listesi (class_id, confidence, bbox, center)
- QR decode sonucu (text)

## Kullanim

```python
from goruntu_isleme.detection import YOLODetector, Detection

detector = YOLODetector("model.pt")
detections = detector.detect(frame)

from goruntu_isleme.qr_read import read_qr_from_frame
result = read_qr_from_frame(frame, bbox=qr_bbox)
```

## Bagimliliklar

- `opencv-python`
- `numpy`
- `ultralytics`
- `pyzbar`
