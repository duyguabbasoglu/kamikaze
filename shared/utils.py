# Teknofest SIHA - Utils Module
# Yardımcı fonksiyonlar

import logging
from datetime import datetime
from typing import Optional
import time

# Logging setup
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger('siha')


def get_gps_time() -> dict:
    """
    GPS saati formatı - telemetri için.
    NOT: Telemetri gps_saati alanında 'gun' YOK!
    
    Returns:
        dict: GPS saati (saat, dakika, saniye, milisaniye)
    """
    now = datetime.now()
    return {
        "saat": now.hour,
        "dakika": now.minute,
        "saniye": now.second,
        "milisaniye": int(now.microsecond / 1000)
    }


def get_kamikaze_time() -> dict:
    """
    Kamikaze zamanları için saat formatı.
    NOT: Kamikaze zamanlarında 'gun' YOK!
    
    Returns:
        dict: Zaman (saat, dakika, saniye, milisaniye)
    """
    now = datetime.now()
    return {
        "saat": now.hour,
        "dakika": now.minute,
        "saniye": now.second,
        "milisaniye": int(now.microsecond / 1000)
    }


def parse_server_time(response_data: dict) -> dict:
    """
    Sunucu cevabından zaman bilgisini parse et.
    Sunucu cevabında 'gun' alanı VAR.
    
    Args:
        response_data: Sunucu cevabı
        
    Returns:
        dict: Sunucu saati (gun, saat, dakika, saniye, milisaniye)
    """
    return {
        "gun": response_data.get('gun', 0),
        "saat": response_data.get('saat', 0),
        "dakika": response_data.get('dakika', 0),
        "saniye": response_data.get('saniye', 0),
        "milisaniye": response_data.get('milisaniye', 0)
    }


def format_time(time_dict: dict) -> str:
    """
    Zaman dict'ini string formatına çevir.
    
    Args:
        time_dict: Zaman formatında dict
        
    Returns:
        str: "HH:MM:SS.mmm" veya "DD/HH:MM:SS.mmm" formatında string
    """
    if 'gun' in time_dict:
        return f"{time_dict['gun']:02d}/{time_dict['saat']:02d}:{time_dict['dakika']:02d}:{time_dict['saniye']:02d}.{time_dict['milisaniye']:03d}"
    else:
        return f"{time_dict['saat']:02d}:{time_dict['dakika']:02d}:{time_dict['saniye']:02d}.{time_dict['milisaniye']:03d}"


class Timer:
    """
    2 saniyelik deadline takibi içinTimer sınıfı.
    QR metni dalış bitiminden en geç 2 saniye sonra gönderilmeli.
    """
    
    def __init__(self, deadline_seconds: float = 2.0):
        """
        Timer'ı başlat.
        
        Args:
            deadline_seconds: Deadline süresi (varsayılan 2 saniye)
        """
        self.deadline_seconds = deadline_seconds
        self.start_time: Optional[float] = None
        self.is_running = False
    
    def start(self) -> None:
        """Timer'ı başlat."""
        self.start_time = time.time()
        self.is_running = True
        logger.info(f"Timer started with {self.deadline_seconds}s deadline")
    
    def stop(self) -> float:
        """
        Timer'ı durdur ve geçen süreyi döndür.
        
        Returns:
            float: Geçen süre (saniye)
        """
        if not self.is_running:
            return 0.0
        
        elapsed = time.time() - self.start_time
        self.is_running = False
        logger.info(f"Timer stopped. Elapsed: {elapsed:.3f}s")
        return elapsed
    
    def elapsed(self) -> float:
        """
        Şu ana kadar geçen süreyi döndür.
        
        Returns:
            float: Geçen süre (saniye)
        """
        if not self.is_running or self.start_time is None:
            return 0.0
        return time.time() - self.start_time
    
    def remaining(self) -> float:
        """
        Deadline'a kalan süreyi döndür.
        
        Returns:
            float: Kalan süre (saniye), negatif olabilir
        """
        return self.deadline_seconds - self.elapsed()
    
    def is_expired(self) -> bool:
        """
        Deadline geçti mi kontrol et.
        
        Returns:
            bool: True ise deadline geçmiş
        """
        return self.elapsed() >= self.deadline_seconds
    
    def check_deadline(self) -> bool:
        """
        Deadline kontrolü yap ve uyarı logla.
        
        Returns:
            bool: True ise hala zaman var
        """
        remaining = self.remaining()
        if remaining <= 0:
            logger.warning(f"DEADLINE EXPIRED! Over by {-remaining:.3f}s")
            return False
        elif remaining < 0.5:
            logger.warning(f"CRITICAL: Only {remaining:.3f}s remaining!")
        return True


class FrameRateLimiter:
    """
    Telemetri gönderim hızını kontrol etmek için rate limiter.
    Şartname: min 1 Hz - max 5 Hz, 2 Hz üstü 400 hatası
    Güvenli değer: 1 Hz
    """
    
    def __init__(self, fps: float = 1.0):
        """
        Rate limiter'ı başlat.
        
        Args:
            fps: Saniyede gönderilecek frame sayısı (varsayılan 1 Hz)
        """
        self.interval = 1.0 / fps
        self.last_time: Optional[float] = None
    
    def should_send(self) -> bool:
        """
        Telemetri gönderilmeli mi kontrol et.
        
        Returns:
            bool: True ise gönderilmeli
        """
        now = time.time()
        
        if self.last_time is None:
            self.last_time = now
            return True
        
        if now - self.last_time >= self.interval:
            self.last_time = now
            return True
        
        return False
    
    def reset(self) -> None:
        """Rate limiter'ı sıfırla."""
        self.last_time = None


class FPSTracker:
    """
    FPS ölçümü için moving average tracker.
    
    Kullanım:
        fps_tracker = FPSTracker(window_size=30)
        while True:
            # frame işle
            current_fps = fps_tracker.tick()
            print(f"FPS: {current_fps:.1f}")
    """
    
    def __init__(self, window_size: int = 30):
        """
        FPSTracker başlat.
        
        Args:
            window_size: Moving average pencere boyutu
        """
        self.window_size = window_size
        self.timestamps: list = []
        self.frame_times: list = []
        self._last_tick: Optional[float] = None
    
    def tick(self) -> float:
        """
        Yeni frame işaretleyip anlık FPS döndür.
        
        Returns:
            float: Anlık FPS değeri
        """
        now = time.time()
        
        if self._last_tick is not None:
            frame_time = now - self._last_tick
            self.frame_times.append(frame_time)
            
            # Pencere boyutunu aş
            if len(self.frame_times) > self.window_size:
                self.frame_times.pop(0)
        
        self._last_tick = now
        self.timestamps.append(now)
        
        # Eski timestamp'ları temizle
        if len(self.timestamps) > self.window_size:
            self.timestamps.pop(0)
        
        return self.get_current_fps()
    
    def get_current_fps(self) -> float:
        """Anlık FPS (son frame'e göre)."""
        if len(self.frame_times) < 1:
            return 0.0
        
        return 1.0 / self.frame_times[-1] if self.frame_times[-1] > 0 else 0.0
    
    def get_avg_fps(self) -> float:
        """Moving average FPS."""
        if len(self.frame_times) < 1:
            return 0.0
        
        avg_frame_time = sum(self.frame_times) / len(self.frame_times)
        return 1.0 / avg_frame_time if avg_frame_time > 0 else 0.0
    
    def get_stats(self) -> dict:
        """
        FPS istatistikleri.
        
        Returns:
            dict: {
                'current': float,
                'avg': float,
                'min': float,
                'max': float,
                'frame_count': int
            }
        """
        if len(self.frame_times) < 1:
            return {
                'current': 0.0,
                'avg': 0.0,
                'min': 0.0,
                'max': 0.0,
                'frame_count': 0
            }
        
        fps_values = [1.0 / ft if ft > 0 else 0.0 for ft in self.frame_times]
        
        return {
            'current': self.get_current_fps(),
            'avg': self.get_avg_fps(),
            'min': min(fps_values),
            'max': max(fps_values),
            'frame_count': len(self.timestamps)
        }
    
    def reset(self) -> None:
        """Tracker'ı sıfırla."""
        self.timestamps = []
        self.frame_times = []
        self._last_tick = None
    
    def log_stats(self) -> None:
        """FPS istatistiklerini logla."""
        stats = self.get_stats()
        logger.info(f"FPS Stats - Avg: {stats['avg']:.1f}, "
                   f"Min: {stats['min']:.1f}, Max: {stats['max']:.1f}, "
                   f"Frames: {stats['frame_count']}")
