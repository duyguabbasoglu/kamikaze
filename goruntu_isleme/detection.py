# Teknofest SIHA Kamikaze - Detection Module
# YOLOv8 tespit modülü

import cv2
import numpy as np
import logging
from typing import Optional, List, Tuple
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger('kamikaze.detection')

# Class tanımları
CLASS_STATION = 0   # Kutu/plaka dış yapısı (uzak tespit)
CLASS_QR_CODE = 1   # İç QR (yakın/okuma)

CLASS_NAMES = {
    CLASS_STATION: "Station",
    CLASS_QR_CODE: "QR_Code"
}


@dataclass
class Detection:
    """Tespit sonucu."""
    class_id: int           # Sınıf ID (0: Station, 1: QR_Code)
    class_name: str         # Sınıf adı
    confidence: float       # Güvenilirlik (0-1)
    bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    center: Tuple[int, int]  # (cx, cy) merkez koordinatları
    corners: Optional[np.ndarray] = None  # OBB için 4 köşe


class YOLODetector:
    """
    YOLOv8 tabanlı nesne tespiti.
    
    Sınıflar:
        - Class 0: Station (kutu/plaka dış yapısı → uzak tespit)
        - Class 1: QR_Code (iç QR → yakın/okuma)
    """
    
    def __init__(self, 
                 model_path: Optional[str] = None,
                 conf_threshold: float = 0.5,
                 iou_threshold: float = 0.45,
                 input_size: int = 640):
        """
        YOLODetector başlat.
        
        Args:
            model_path: Model dosyası yolu (.pt)
            conf_threshold: Güvenilirlik eşiği
            iou_threshold: NMS IoU eşiği
            input_size: Model input boyutu
        """
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.input_size = input_size
        self.model = None
        self.is_loaded = False
        
        if model_path:
            self.load_model(model_path)
    
    def load_model(self, model_path: str) -> bool:
        """
        YOLOv8 modelini yükle.
        
        Args:
            model_path: Model dosyası yolu
            
        Returns:
            bool: Başarı durumu
        """
        try:
            from ultralytics import YOLO
            
            path = Path(model_path)
            if not path.exists():
                logger.error(f"Model file not found: {model_path}")
                return False
            
            self.model = YOLO(model_path)
            self.is_loaded = True
            logger.info(f"Model loaded: {model_path}")
            return True
            
        except ImportError:
            logger.error("ultralytics not installed. Install with: pip install ultralytics")
            return False
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            return False
    
    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Frame'de nesne tespiti yap.
        
        Args:
            frame: Girdi frame (BGR)
            
        Returns:
            List[Detection]: Tespit edilen nesneler
        """
        if not self.is_loaded or self.model is None:
            logger.warning("Model not loaded!")
            return []
        
        detections = []
        
        try:
            # YOLOv8 inference
            results = self.model(
                frame,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                imgsz=self.input_size,
                verbose=False
            )
            
            # Sonuçları işle
            for result in results:
                boxes = result.boxes
                
                if boxes is None:
                    continue
                
                for i in range(len(boxes)):
                    # Bbox koordinatları
                    xyxy = boxes.xyxy[i].cpu().numpy()
                    x1, y1, x2, y2 = map(int, xyxy)
                    w, h = x2 - x1, y2 - y1
                    cx, cy = x1 + w // 2, y1 + h // 2
                    
                    # Sınıf ve güvenilirlik
                    cls_id = int(boxes.cls[i].cpu().numpy())
                    conf = float(boxes.conf[i].cpu().numpy())
                    cls_name = CLASS_NAMES.get(cls_id, f"class_{cls_id}")
                    
                    detection = Detection(
                        class_id=cls_id,
                        class_name=cls_name,
                        confidence=conf,
                        bbox=(x1, y1, w, h),
                        center=(cx, cy)
                    )
                    detections.append(detection)
            
            logger.debug(f"Detected {len(detections)} objects")
            
        except Exception as e:
            logger.error(f"Detection failed: {e}")
        
        return detections
    
    def get_best_detection(self, 
                           detections: List[Detection],
                           class_id: Optional[int] = None) -> Optional[Detection]:
        """
        En iyi (en yüksek güvenilirlikli) tespiti döndür.
        
        Args:
            detections: Tespit listesi
            class_id: Filtrelenecek sınıf ID (None ise tümü)
            
        Returns:
            Optional[Detection]: En iyi tespit veya None
        """
        if not detections:
            return None
        
        # Sınıf filtrele
        if class_id is not None:
            detections = [d for d in detections if d.class_id == class_id]
        
        if not detections:
            return None
        
        # En yüksek güvenilirliğe göre sırala
        return max(detections, key=lambda d: d.confidence)
    
    def get_station_detection(self, detections: List[Detection]) -> Optional[Detection]:
        """Station (hedef kutu) tespitini döndür."""
        return self.get_best_detection(detections, CLASS_STATION)
    
    def get_qr_detection(self, detections: List[Detection]) -> Optional[Detection]:
        """QR Code tespitini döndür."""
        return self.get_best_detection(detections, CLASS_QR_CODE)


class MockDetector:
    """
    Test için mock detector.
    Gerçek model olmadan pipeline'ı test etmek için kullanılır.
    """
    
    def __init__(self):
        self.is_loaded = True
        self._frame_count = 0
        logger.info("MockDetector initialized")
    
    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Mock tespit sonuçları üret.
        Frame'in ortasına yakın bir Station ve QR tespit et.
        """
        self._frame_count += 1
        
        height, width = frame.shape[:2]
        
        detections = []
        
        # Her zaman Station tespit et
        station = Detection(
            class_id=CLASS_STATION,
            class_name="Station",
            confidence=0.85,
            bbox=(width//4, height//4, width//2, height//2),
            center=(width//2, height//2)
        )
        detections.append(station)
        
        # Her 3 frame'de bir QR tespit et
        if self._frame_count % 3 == 0:
            qr = Detection(
                class_id=CLASS_QR_CODE,
                class_name="QR_Code",
                confidence=0.78,
                bbox=(width//3, height//3, width//3, height//3),
                center=(width//2, height//2)
            )
            detections.append(qr)
        
        logger.debug(f"[MOCK] Detected {len(detections)} objects")
        return detections
    
    def get_best_detection(self, 
                           detections: List[Detection],
                           class_id: Optional[int] = None) -> Optional[Detection]:
        if not detections:
            return None
        if class_id is not None:
            detections = [d for d in detections if d.class_id == class_id]
        if not detections:
            return None
        return max(detections, key=lambda d: d.confidence)
    
    def get_station_detection(self, detections: List[Detection]) -> Optional[Detection]:
        return self.get_best_detection(detections, CLASS_STATION)
    
    def get_qr_detection(self, detections: List[Detection]) -> Optional[Detection]:
        return self.get_best_detection(detections, CLASS_QR_CODE)


def draw_detections(frame: np.ndarray, 
                    detections: List[Detection],
                    colors: Optional[dict] = None) -> np.ndarray:
    """
    Frame üzerine tespit sonuçlarını çiz.
    
    Args:
        frame: Girdi frame
        detections: Tespit listesi
        colors: Sınıf renkleri dict'i
        
    Returns:
        np.ndarray: Çizim yapılmış frame
    """
    if colors is None:
        colors = {
            CLASS_STATION: (0, 255, 0),   # Yeşil
            CLASS_QR_CODE: (0, 0, 255)    # Kırmızı
        }
    
    result = frame.copy()
    
    for det in detections:
        x, y, w, h = det.bbox
        color = colors.get(det.class_id, (255, 255, 255))
        
        # Bbox çiz
        cv2.rectangle(result, (x, y), (x + w, y + h), color, 2)
        
        # Label çiz
        label = f"{det.class_name}: {det.confidence:.2f}"
        cv2.putText(result, label, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Merkez çiz
        cx, cy = det.center
        cv2.circle(result, (cx, cy), 5, color, -1)
    
    return result


if __name__ == "__main__":
    # Test kodu
    print("Testing MockDetector...")
    
    # Mock detector oluştur
    detector = MockDetector()
    
    # Test frame oluştur
    test_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    
    # Tespit yap
    for i in range(5):
        detections = detector.detect(test_frame)
        print(f"Frame {i+1}: {len(detections)} detections")
        
        station = detector.get_station_detection(detections)
        qr = detector.get_qr_detection(detections)
        
        if station:
            print(f"  Station: conf={station.confidence:.2f}, center={station.center}")
        if qr:
            print(f"  QR Code: conf={qr.confidence:.2f}, center={qr.center}")
    
    # Visualization test
    detections = detector.detect(test_frame)
    result = draw_detections(test_frame, detections)
    print(f"Visualization result shape: {result.shape}")
    
    print("Detection module loaded successfully!")
