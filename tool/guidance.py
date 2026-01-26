# Teknofest SIHA Kamikaze - Guidance Module
# Drone yönlendirme modülü

import numpy as np
import logging
from typing import Tuple, Optional
from dataclasses import dataclass

logger = logging.getLogger('kamikaze.guidance')


@dataclass
class GuidanceCommand:
    """Yönlendirme komutu."""
    error_x: float      # Normalize error X (-1 to 1)
    error_y: float      # Normalize error Y (-1 to 1)
    roll_cmd: float     # Roll komutu (stub)
    pitch_cmd: float    # Pitch komutu (stub)
    is_centered: bool   # Hedef merkezde mi?
    distance_estimate: float  # Tahmini mesafe (bbox boyutundan)
    pixel_x: int = 0    # Hedef merkez X piksel (telemetri için)
    pixel_y: int = 0    # Hedef merkez Y piksel (telemetri için)


class GuidanceCalculator:
    """
    Drone yönlendirme hesaplayıcı.
    
    Station/QR bbox center → frame center farkından
    roll/pitch komutları hesaplar.
    
    NOT: Pixhawk entegrasyonu için stub fonksiyonlar.
    Gerçek uçuş kontrolü için MAVLink/DroneKit kullanılacak.
    """
    
    def __init__(self,
                 frame_width: int = 640,
                 frame_height: int = 480,
                 center_tolerance: float = 0.1,
                 gain_x: float = 1.0,
                 gain_y: float = 1.0):
        """
        GuidanceCalculator başlat.
        
        Args:
            frame_width: Frame genişliği
            frame_height: Frame yüksekliği
            center_tolerance: Merkez toleransı (0-1, normalize)
            gain_x: X ekseni kazancı
            gain_y: Y ekseni kazancı
        """
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.frame_center = (frame_width // 2, frame_height // 2)
        self.center_tolerance = center_tolerance
        self.gain_x = gain_x
        self.gain_y = gain_y
        
        # Referans bbox boyutu (mesafe tahmini için)
        # Yarışma: 2.5m x 2.5m hedef
        self.ref_bbox_size = 200  # Yaklaşık piksel cinsinden referans
        self.ref_distance = 10.0  # Referans mesafe (metre)
    
    def calculate_error(self, 
                        target_center: Tuple[int, int]) -> Tuple[float, float]:
        """
        Hedef merkezi ile frame merkezi arasındaki hatayı hesapla.
        
        Args:
            target_center: (x, y) hedef merkez koordinatı
            
        Returns:
            Tuple[float, float]: (error_x, error_y) piksel cinsinden
        """
        tx, ty = target_center
        fx, fy = self.frame_center
        
        error_x = tx - fx  # Pozitif = hedef sağda
        error_y = ty - fy  # Pozitif = hedef aşağıda
        
        return error_x, error_y
    
    def normalize_error(self,
                        error_x: float,
                        error_y: float) -> Tuple[float, float]:
        """
        Hata değerlerini -1,1 aralığına normalize et.
        
        Args:
            error_x: X hatası (piksel)
            error_y: Y hatası (piksel)
            
        Returns:
            Tuple[float, float]: (norm_x, norm_y) normalize edilmiş hatalar
        """
        # Frame boyutunun yarısına göre normalize
        norm_x = error_x / (self.frame_width / 2)
        norm_y = error_y / (self.frame_height / 2)
        
        # -1 ile 1 arasında sınırla
        norm_x = np.clip(norm_x, -1.0, 1.0)
        norm_y = np.clip(norm_y, -1.0, 1.0)
        
        return float(norm_x), float(norm_y)
    
    def estimate_distance(self, bbox_size: Tuple[int, int]) -> float:
        """
        Bbox boyutundan mesafe tahmini yap.
        
        Basit bir ters orantı modeli kullanılır:
        distance = ref_distance * (ref_bbox_size / current_bbox_size)
        
        Args:
            bbox_size: (width, height) bbox boyutu
            
        Returns:
            float: Tahmini mesafe (metre)
        """
        w, h = bbox_size
        avg_size = (w + h) / 2
        
        if avg_size <= 0:
            return float('inf')
        
        distance = self.ref_distance * (self.ref_bbox_size / avg_size)
        return distance
    
    def compute_guidance_command(self,
                                  target_center: Tuple[int, int],
                                  bbox_size: Optional[Tuple[int, int]] = None) -> GuidanceCommand:
        """
        Error'dan roll/pitch komutuna çevir.
        
        Args:
            target_center: Hedef merkez koordinatları
            bbox_size: Bbox boyutu (mesafe tahmini için)
            
        Returns:
            GuidanceCommand: Yönlendirme komutu
        """
        # Hata hesapla
        error_x, error_y = self.calculate_error(target_center)
        norm_x, norm_y = self.normalize_error(error_x, error_y)
        
        # Merkezde mi?
        is_centered = (abs(norm_x) < self.center_tolerance and 
                       abs(norm_y) < self.center_tolerance)
        
        # Roll/Pitch komutu (stub - basit oransal kontrol)
        # Gerçek implementasyonda PID kontrolör kullanılacak
        roll_cmd = norm_x * self.gain_x
        pitch_cmd = -norm_y * self.gain_y  # Pitch yönü ters
        
        # Mesafe tahmini
        if bbox_size:
            distance = self.estimate_distance(bbox_size)
        else:
            distance = float('inf')
        
        command = GuidanceCommand(
            error_x=norm_x,
            error_y=norm_y,
            roll_cmd=roll_cmd,
            pitch_cmd=pitch_cmd,
            is_centered=is_centered,
            distance_estimate=distance,
            pixel_x=target_center[0],
            pixel_y=target_center[1]
        )
        
        logger.debug(f"Guidance: error=({norm_x:.2f}, {norm_y:.2f}), "
                     f"centered={is_centered}, dist={distance:.1f}m")
        
        return command
    
    def compute_dive_trajectory(self,
                                current_altitude: float,
                                target_distance: float) -> dict:
        """
        Dalış trajektorisi hesapla (stub).
        
        Args:
            current_altitude: Mevcut irtifa (metre)
            target_distance: Hedef mesafe (metre)
            
        Returns:
            dict: Trajektori parametreleri
        """
        # Bu fonksiyon gerçek implementasyonda MAVLink ile
        # koordine edilecek - şimdilik stub
        
        # Basit bir dalış açısı hesabı
        if target_distance > 0:
            dive_angle = np.degrees(np.arctan(current_altitude / target_distance))
        else:
            dive_angle = 90.0
        
        return {
            'dive_angle': dive_angle,
            'estimated_time': current_altitude / 10.0,  # 10 m/s varsayım
            'status': 'calculated'
        }
    
    def set_frame_size(self, width: int, height: int) -> None:
        """Frame boyutunu güncelle."""
        self.frame_width = width
        self.frame_height = height
        self.frame_center = (width // 2, height // 2)
        logger.info(f"Frame size updated: {width}x{height}")


class MockGuidanceController:
    """
    Test için mock yönlendirme kontrolcüsü.
    Komutları loglar ama uçuşa müdahale etmez.
    """
    
    def __init__(self):
        self.command_history = []
        logger.info("MockGuidanceController initialized")
    
    def send_command(self, command: GuidanceCommand) -> bool:
        """
        Komutu 'gönder' (sadece logla).
        
        Returns:
            bool: Her zaman True
        """
        self.command_history.append(command)
        logger.info(f"[MOCK] Command sent: roll={command.roll_cmd:.2f}, "
                    f"pitch={command.pitch_cmd:.2f}")
        return True
    
    def arm(self) -> bool:
        """Mock arm."""
        logger.info("[MOCK] Vehicle armed")
        return True
    
    def disarm(self) -> bool:
        """Mock disarm."""
        logger.info("[MOCK] Vehicle disarmed")
        return True
    
    def start_dive(self) -> bool:
        """Mock dalış başlat."""
        logger.info("[MOCK] Dive started")
        return True
    
    def abort_dive(self) -> bool:
        """Mock dalışı iptal et."""
        logger.info("[MOCK] Dive aborted")
        return True


if __name__ == "__main__":
    # Test kodu
    print("Testing GuidanceCalculator...")
    
    # Calculator oluştur
    calc = GuidanceCalculator(frame_width=640, frame_height=480)
    
    # Test senaryoları
    test_cases = [
        ((320, 240), (100, 100)),   # Merkez
        ((500, 240), (150, 150)),   # Sağda
        ((140, 240), (80, 80)),     # Solda
        ((320, 400), (200, 200)),   # Aşağıda
        ((320, 80), (50, 50)),      # Yukarıda, uzak
    ]
    
    print("\nGuidance Test Results:")
    print("-" * 60)
    
    for center, size in test_cases:
        cmd = calc.compute_guidance_command(center, size)
        print(f"Center: {center}, Size: {size}")
        print(f"  Error: ({cmd.error_x:.2f}, {cmd.error_y:.2f})")
        print(f"  Roll/Pitch: ({cmd.roll_cmd:.2f}, {cmd.pitch_cmd:.2f})")
        print(f"  Centered: {cmd.is_centered}, Distance: {cmd.distance_estimate:.1f}m")
        print()
    
    # Mock controller test
    controller = MockGuidanceController()
    controller.arm()
    controller.send_command(GuidanceCommand(0.1, -0.2, 0.1, 0.2, False, 5.0))
    controller.start_dive()
    
    print("Guidance module loaded successfully!")
