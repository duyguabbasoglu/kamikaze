# Teknofest SIHA - QR Reading Module
# QR okuma ve perspektif düzeltme modülü

import cv2
import numpy as np
import logging
from typing import Optional, Tuple, List
from dataclasses import dataclass

# pyzbar import - QR decoding
try:
    from pyzbar.pyzbar import decode as pyzbar_decode
    from pyzbar.pyzbar import ZBarSymbol
    PYZBAR_AVAILABLE = True
except ImportError:
    PYZBAR_AVAILABLE = False
    print("WARNING: pyzbar not installed. QR decoding will not work.")
    print("Install with: pip install pyzbar")

logger = logging.getLogger('siha.qr_read')

# qrdet import
try:
    from qrdet import QRDetector
    QRDET_AVAILABLE = True
except ImportError:
    QRDET_AVAILABLE = False
    logger.warning("qrdet not installed. Robust QR detection will not work.")



@dataclass
class QRResult:
    """QR okuma sonucu."""
    text: str                    # Decode edilen metin
    confidence: float            # Güvenilirlik skoru (0-1)
    bbox: Tuple[int, int, int, int]  # (x, y, w, h) orijinal bbox
    corners: Optional[np.ndarray] = None  # 4 köşe koordinatları


class RobustQRDetector:
    """
    qrdet kütüphanesi wrapper'ı.
    YOLOv8 tabanlı hassas QR tespiti sağlar.
    """
    
    def __init__(self, model_size: str = 'n'):
        """
        Args:
            model_size: Model boyutu ('n', 's', 'm', 'l', 'x'). Default 'n' (nano) for speed.
        """
        self.detector = None
        self.is_loaded = False
        
        if QRDET_AVAILABLE:
            try:
                self.detector = QRDetector(model_size=model_size)
                self.is_loaded = True
                logger.info(f"RobustQRDetector loaded ({model_size})")
            except Exception as e:
                logger.error(f"Failed to load QRDetector: {e}")
    
    def detect(self, frame: np.ndarray) -> List[dict]:
        """
        QR tespiti yap.
        
        Returns:
            List[dict]: qrdet çıktıları (bbox_xyxy, confidence, polygon_xy, vb.)
        """
        if not self.is_loaded:
            return []
            
        try:
            # qrdet detect returns list of dicts
            detections = self.detector.detect(image=frame, is_bgr=True)
            return detections
        except Exception as e:
            logger.error(f"Robust QR detection failed: {e}")
            return []



def extract_qr_region(frame: np.ndarray, 
                      bbox: Tuple[int, int, int, int],
                      padding: int = 10) -> np.ndarray:
    """
    Bbox koordinatlarından QR bölgesini kırp.
    
    Args:
        frame: Orijinal frame
        bbox: (x, y, w, h) format bounding box
        padding: Kenarlardan eklenecek padding (piksel)
        
    Returns:
        np.ndarray: Kırpılmış QR bölgesi
    """
    x, y, w, h = bbox
    height, width = frame.shape[:2]
    
    # Padding ekle ama frame sınırlarını aşma
    x1 = max(0, x - padding)
    y1 = max(0, y - padding)
    x2 = min(width, x + w + padding)
    y2 = min(height, y + h + padding)
    
    cropped = frame[y1:y2, x1:x2]
    logger.debug(f"Extracted QR region: {cropped.shape}")
    
    return cropped


def extract_qr_region_from_corners(frame: np.ndarray,
                                    corners: np.ndarray,
                                    output_size: int = 300) -> np.ndarray:
    """
    4 köşe koordinatından QR bölgesini perspektif düzelterek çıkar.
    
    Args:
        frame: Orijinal frame
        corners: 4x2 numpy array, köşe koordinatları (saat yönünde: sol-üst, sağ-üst, sağ-alt, sol-alt)
        output_size: Çıktı görüntü boyutu (kare)
        
    Returns:
        np.ndarray: Perspektif düzeltilmiş QR görüntüsü
    """
    # Hedef koordinatlar (kare çıktı)
    dst_corners = np.array([
        [0, 0],
        [output_size - 1, 0],
        [output_size - 1, output_size - 1],
        [0, output_size - 1]
    ], dtype=np.float32)
    
    # Perspektif dönüşüm matrisi
    src_corners = corners.astype(np.float32)
    M = cv2.getPerspectiveTransform(src_corners, dst_corners)
    
    # Warp uygula
    warped = cv2.warpPerspective(frame, M, (output_size, output_size))
    logger.debug(f"Perspective warped to {output_size}x{output_size}")
    
    return warped


def preprocess_qr(image: np.ndarray) -> np.ndarray:
    """
    QR okuma için görüntü önişleme.
    
    Args:
        image: Girdi görüntüsü (BGR veya grayscale)
        
    Returns:
        np.ndarray: Önişlenmiş görüntü
    """
    # Grayscale'e çevir
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    # Contrast artırma (CLAHE)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    
    # Adaptive threshold
    binary = cv2.adaptiveThreshold(
        enhanced, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=11,
        C=2
    )
    
    logger.debug("QR image preprocessed")
    return binary


def decode_qr(image: np.ndarray) -> Optional[str]:
    """
    pyzbar ile QR kodu decode et.
    
    Args:
        image: QR görüntüsü (grayscale veya BGR)
        
    Returns:
        Optional[str]: Decode edilen metin veya None
    """
    if not PYZBAR_AVAILABLE:
        logger.error("pyzbar not available!")
        return None
    
    # Grayscale'e çevir
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    
    # pyzbar ile decode
    decoded_objects = pyzbar_decode(gray, symbols=[ZBarSymbol.QRCODE])
    
    if decoded_objects:
        text = decoded_objects[0].data.decode('utf-8')
        logger.info(f"QR decoded: {text}")
        return text
    
    return None


def decode_qr_with_preprocessing(image: np.ndarray) -> Optional[str]:
    """
    Farklı önişleme metodlarıyla QR decode dene.
    
    Args:
        image: QR görüntüsü
        
    Returns:
        Optional[str]: Decode edilen metin veya None
    """
    # 1. Direkt deneme
    result = decode_qr(image)
    if result:
        return result
    
    # 2. Grayscale + threshold
    preprocessed = preprocess_qr(image)
    result = decode_qr(preprocessed)
    if result:
        return result
    
    # 3. İnvert dene
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    inverted = cv2.bitwise_not(gray)
    result = decode_qr(inverted)
    if result:
        return result
    
    # 4. Blur + threshold
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    result = decode_qr(binary)
    if result:
        return result
    
    logger.warning("Failed to decode QR with all preprocessing methods")
    return None


def read_qr_from_frame(frame: np.ndarray,
                       bbox: Optional[Tuple[int, int, int, int]] = None,
                       corners: Optional[np.ndarray] = None) -> Optional[QRResult]:
    """
    Frame'den QR oku - tam pipeline.
    
    İşlem sırası:
    1. Bbox/corners ile QR bölgesini kırp
    2. Perspektif düzelt (corners varsa)
    3. Önişleme uygula
    4. pyzbar ile decode
    
    Args:
        frame: Orijinal frame
        bbox: (x, y, w, h) format bounding box (opsiyonel)
        corners: 4x2 köşe koordinatları (opsiyonel, tercih edilir)
        
    Returns:
        Optional[QRResult]: Decode sonucu veya None
    """
    if frame is None:
        logger.error("Frame is None!")
        return None
    
    # QR bölgesini çıkar
    if corners is not None:
        # OBB/4 köşe varsa perspektif düzelt
        qr_region = extract_qr_region_from_corners(frame, corners)
        used_bbox = tuple(cv2.boundingRect(corners.astype(np.int32)))
    elif bbox is not None:
        # Sadece bbox varsa direkt kırp
        qr_region = extract_qr_region(frame, bbox)
        used_bbox = bbox
    else:
        # Tüm frame'i dene
        qr_region = frame
        used_bbox = (0, 0, frame.shape[1], frame.shape[0])
    
    # QR decode dene
    text = decode_qr_with_preprocessing(qr_region)
    
    if text:
        return QRResult(
            text=text,
            confidence=1.0,  # pyzbar binary sonuç veriyor
            bbox=used_bbox,
            corners=corners
        )
    
    return None


def find_and_read_qr(frame: np.ndarray) -> Optional[QRResult]:
    """
    Frame'de QR ara ve oku (tespit modeli olmadan).
    Fallback metodu olarak kullanılabilir.
    
    Args:
        frame: Girdi frame
        
    Returns:
        Optional[QRResult]: QR sonucu veya None
    """
    if not PYZBAR_AVAILABLE:
        return None
    
    # Grayscale çevir
    if len(frame.shape) == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame
    
    # pyzbar direkt tüm frame'i tarar
    decoded_objects = pyzbar_decode(gray, symbols=[ZBarSymbol.QRCODE])
    
    if decoded_objects:
        obj = decoded_objects[0]
        text = obj.data.decode('utf-8')
        
        # Polygon koordinatlarını al
        points = np.array(obj.polygon, dtype=np.int32)
        x, y, w, h = cv2.boundingRect(points)
        
        return QRResult(
            text=text,
            confidence=1.0,
            bbox=(x, y, w, h),
            corners=points.reshape(-1, 2) if len(points) == 4 else None
        )
    
    return None

def find_and_read_qr_robust(frame: np.ndarray, 
                            detector: RobustQRDetector) -> Optional[QRResult]:
    """
    RobustQRDetector kullanarak QR ara ve oku.
    
    Args:
        frame: Girdi frame
        detector: Yüklü RobustQRDetector örneği
        
    Returns:
        Optional[QRResult]: QR sonucu veya None
    """
    if not detector.is_loaded:
        return None
        
    detections = detector.detect(frame)
    if not detections:
        return None
        
    # En yüksek güvenilirlikli tespiti al
    # qrdet confidence score'a göre sıralı dönmeyebilir, emin olalım
    best_det = max(detections, key=lambda x: x['confidence'])
    
    # Köşe noktaları (quad_xy veya polygon_xy)
    # quad_xy her zaman 4 nokta verir (numpy array)
    corners = best_det.get('quad_xy')
    
    if corners is None:
        return None
        
    # Perspektif düzeltme ile kırp
    qr_region = extract_qr_region_from_corners(frame, corners)
    
    # Decode dene
    text = decode_qr_with_preprocessing(qr_region)
    
    if text:
        # Bbox hesapla (x1, y1, x2, y2) -> (x, y, w, h)
        x1, y1, x2, y2 = map(int, best_det['bbox_xyxy'])
        bbox = (x1, y1, x2 - x1, y2 - y1)
        
        return QRResult(
            text=text,
            confidence=float(best_det['confidence']),
            bbox=bbox,
            corners=corners
        )
        
    return None


if __name__ == "__main__":
    # Test kodu
    print(f"pyzbar available: {PYZBAR_AVAILABLE}")
    print(f"qrdet available: {QRDET_AVAILABLE}")
    
    # Test görüntüsü oluştur (basit bir pattern)
    test_img = np.ones((300, 300, 3), dtype=np.uint8) * 255
    cv2.rectangle(test_img, (50, 50), (250, 250), (0, 0, 0), -1)
    cv2.rectangle(test_img, (60, 60), (240, 240), (255, 255, 255), -1)
    
    # Preprocessing test
    preprocessed = preprocess_qr(test_img)
    print(f"Preprocessed shape: {preprocessed.shape}")
    
    # Decode test
    result = decode_qr(test_img)
    print(f"Decode result (expected None): {result}")
    
    if QRDET_AVAILABLE:
        print("Testing RobustQRDetector...")
        det = RobustQRDetector(model_size='n')
        # İlk çalıştırma model download edebilir
        res = find_and_read_qr_robust(test_img, det)
        print(f"Robust result: {res}")
    
    print("QR module loaded successfully!")
