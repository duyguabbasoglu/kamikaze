# Teknofest SIHA Kamikaze - Communications Module
# Sunucu haberleşme modülü

import requests
import logging
from typing import Optional, Tuple, Dict, Any
from dataclasses import dataclass
from datetime import datetime

logger = logging.getLogger('kamikaze.comms')

# Varsayılan sunucu adresi (yarışmada değişecek)
DEFAULT_SERVER_URL = "http://127.0.0.25:5000"


@dataclass
class KamikazeInfo:
    """Kamikaze bilgisi veri yapısı."""
    kamikazeBaslangicZamani: dict  # Sunucu saati formatında
    kamikazeBitisZamani: dict      # Sunucu saati formatında
    qrMetni: str                   # QR içeriği


@dataclass
class QRCoordinate:
    """QR koordinat bilgisi."""
    latitude: float
    longitude: float
    altitude: float


class CommsClient:
    """
    Yarışma sunucusuyla haberleşme istemcisi.
    
    Endpoints:
        - POST /api/giris : Sisteme giriş (kadi/sifre)
        - GET /api/qr_koordinati : QR hedef koordinatlarını al
        - POST /api/kamikaze_bilgisi : Kamikaze sonucunu gönder
        - POST /api/telemetri_gonder : Telemetri gönder
        - GET /api/sunucusaati : Sunucu saatini al
    """
    
    def __init__(self, server_url: str = DEFAULT_SERVER_URL, timeout: float = 5.0):
        """
        CommsClient'ı başlat.
        
        Args:
            server_url: Sunucu adresi
            timeout: HTTP istek timeout süresi (saniye)
        """
        self.server_url = server_url.rstrip('/')
        self.timeout = timeout
        self.session = requests.Session()
        self.is_logged_in = False
        self._team_id: Optional[str] = None
        self._server_time_offset: float = 0.0  # Sunucu-lokal saat farkı
        
        logger.info(f"CommsClient initialized with server: {self.server_url}")
    
    def login(self, kadi: str, sifre: str) -> Tuple[bool, Optional[str]]:
        """
        Sisteme giriş yap.
        
        Args:
            kadi: Kullanıcı adı
            sifre: Şifre
            
        Returns:
            Tuple[bool, Optional[str]]: (başarı durumu, hata mesajı)
        """
        try:
            url = f"{self.server_url}/api/giris"
            payload = {
                "kadi": kadi,
                "sifre": sifre
            }
            
            logger.info(f"Attempting login with kadi: {kadi}")
            response = self.session.post(url, json=payload, timeout=self.timeout)
            
            if response.status_code == 200:
                self.is_logged_in = True
                self._team_id = kadi
                logger.info("Login successful")
                return True, None
            else:
                error_msg = f"Login failed with status {response.status_code}: {response.text}"
                logger.error(error_msg)
                return False, error_msg
                
        except requests.exceptions.RequestException as e:
            error_msg = f"Login request failed: {str(e)}"
            logger.error(error_msg)
            return False, error_msg
    
    def get_server_time(self) -> Tuple[Optional[dict], Optional[str]]:
        """
        Sunucu saatini al.
        
        Sunucu formatı: gun/saat/dakika/saniye/milisaniye
        
        Returns:
            Tuple[Optional[dict], Optional[str]]: (sunucu saati, hata mesajı)
        """
        try:
            url = f"{self.server_url}/api/sunucusaati"
            
            logger.info("Fetching server time")
            response = self.session.get(url, timeout=self.timeout)
            
            if response.status_code == 200:
                data = response.json()
                server_time = {
                    "gun": data.get('gun', 0),
                    "saat": data.get('saat', 0),
                    "dakika": data.get('dakika', 0),
                    "saniye": data.get('saniye', 0),
                    "milisaniye": data.get('milisaniye', 0)
                }
                logger.info(f"Server time received: {server_time}")
                return server_time, None
            else:
                error_msg = f"Failed to get server time: {response.status_code}"
                logger.error(error_msg)
                return None, error_msg
                
        except requests.exceptions.RequestException as e:
            error_msg = f"Server time request failed: {str(e)}"
            logger.error(error_msg)
            return None, error_msg
    
    def get_local_server_time(self) -> dict:
        """
        Kamikaze zamanları için lokal saat döndür.
        NOT: Telemetri gps_saati ve kamikaze zamanlarında 'gun' alanı YOK!
        
        Returns:
            dict: Zaman bilgisi (saat, dakika, saniye, milisaniye)
        """
        now = datetime.now()
        return {
            "saat": now.hour,
            "dakika": now.minute,
            "saniye": now.second,
            "milisaniye": int(now.microsecond / 1000)
        }
    
    def get_gps_time(self) -> dict:
        """
        Telemetri paketi için GPS saati döndür.
        Dokümana göre: saat, dakika, saniye, milisaniye (gun YOK!)
        
        Returns:
            dict: GPS saati formatında zaman
        """
        now = datetime.now()
        return {
            "saat": now.hour,
            "dakika": now.minute,
            "saniye": now.second,
            "milisaniye": int(now.microsecond / 1000)
        }
    
    def get_qr_coordinate(self) -> Tuple[Optional[QRCoordinate], Optional[str]]:
        """
        QR hedef koordinatlarını al.
        
        Returns:
            Tuple[Optional[QRCoordinate], Optional[str]]: (koordinat, hata mesajı)
        """
        try:
            url = f"{self.server_url}/api/qr_koordinati"
            
            logger.info("Fetching QR coordinates")
            response = self.session.get(url, timeout=self.timeout)
            
            if response.status_code == 200:
                data = response.json()
                coord = QRCoordinate(
                    latitude=data.get('qrEnlem', 0.0),
                    longitude=data.get('qrBoylam', 0.0),
                    altitude=0.0  # Dokümanda irtifa yok
                )
                logger.info(f"QR coordinate received: lat={coord.latitude}, lon={coord.longitude}, alt={coord.altitude}")
                return coord, None
            else:
                error_msg = f"Failed to get QR coordinates: {response.status_code}"
                logger.error(error_msg)
                return None, error_msg
                
        except requests.exceptions.RequestException as e:
            error_msg = f"QR coordinate request failed: {str(e)}"
            logger.error(error_msg)
            return None, error_msg
    
    def post_kamikaze_info(self, info: KamikazeInfo) -> Tuple[bool, Optional[str]]:
        """
        Kamikaze bilgisini sunucuya gönder.
        
        KRITIK: Bu çağrı dalış bitiminden en geç 2 saniye sonra yapılmalı!
        
        Args:
            info: Kamikaze bilgisi
            
        Returns:
            Tuple[bool, Optional[str]]: (başarı durumu, hata mesajı)
        """
        try:
            url = f"{self.server_url}/api/kamikaze_bilgisi"
            
            payload = {
                "kamikazeBaslangicZamani": info.kamikazeBaslangicZamani,
                "kamikazeBitisZamani": info.kamikazeBitisZamani,
                "qrMetni": info.qrMetni
            }
            
            logger.info(f"Posting kamikaze info, QR text: {info.qrMetni}")
            response = self.session.post(url, json=payload, timeout=self.timeout)
            
            if response.status_code == 200:
                logger.info("Kamikaze info posted successfully")
                return True, None
            else:
                error_msg = f"Failed to post kamikaze info: {response.status_code} - {response.text}"
                logger.error(error_msg)
                return False, error_msg
                
        except requests.exceptions.RequestException as e:
            error_msg = f"Kamikaze info post failed: {str(e)}"
            logger.error(error_msg)
            return False, error_msg
    
    def send_telemetry(self, data: Dict[str, Any]) -> bool:
        """
        Telemetri verisi gönder.
        
        NOT: 1 Hz'de gönderilmeli (2 Hz üstü 400 hatası döndürüyor)
        
        Args:
            data: Telemetri verisi
            
        Returns:
            bool: Başarı durumu
        """
        try:
            url = f"{self.server_url}/api/telemetri_gonder"
            
            response = self.session.post(url, json=data, timeout=self.timeout)
            
            if response.status_code == 200:
                return True
            elif response.status_code == 400:
                logger.warning("Telemetry rate too high! Reduce to 1 Hz")
                return False
            else:
                logger.warning(f"Telemetry failed: {response.status_code}")
                return False
                
        except requests.exceptions.RequestException as e:
            logger.warning(f"Telemetry request failed: {str(e)}")
            return False
    
    def close(self) -> None:
        """Session'ı kapat."""
        self.session.close()
        logger.info("CommsClient closed")


def format_server_time(time_dict: dict) -> str:
    """
    Sunucu saati dict'ini string formatına çevir.
    
    Args:
        time_dict: Sunucu saati formatında dict
        
    Returns:
        str: "HH:MM:SS.mmm" veya "DD/HH:MM:SS.mmm" formatında string
    """
    if 'gun' in time_dict:
        return f"{time_dict['gun']:02d}/{time_dict['saat']:02d}:{time_dict['dakika']:02d}:{time_dict['saniye']:02d}.{time_dict['milisaniye']:03d}"
    else:
        return f"{time_dict['saat']:02d}:{time_dict['dakika']:02d}:{time_dict['saniye']:02d}.{time_dict['milisaniye']:03d}"


# Mock client for testing
class MockCommsClient(CommsClient):
    """Test için mock haberleşme istemcisi."""
    
    def __init__(self):
        self.server_url = "http://mock-server"
        self.timeout = 1.0
        self.is_logged_in = False
        self._team_id = None
        self._mock_qr_coord = QRCoordinate(
            latitude=39.925533,
            longitude=32.866287,
            altitude=0.0
        )
        self._mock_server_time = None
        logger.info("MockCommsClient initialized")
    
    def login(self, kadi: str, sifre: str) -> Tuple[bool, Optional[str]]:
        self.is_logged_in = True
        self._team_id = kadi
        logger.info(f"[MOCK] Login successful for kadi: {kadi}")
        return True, None
    
    def get_server_time(self) -> Tuple[Optional[dict], Optional[str]]:
        """Mock sunucu saati döndür (gun dahil - sunucu cevabı)."""
        now = datetime.now()
        server_time = {
            "gun": now.day,
            "saat": now.hour,
            "dakika": now.minute,
            "saniye": now.second,
            "milisaniye": int(now.microsecond / 1000)
        }
        logger.info(f"[MOCK] Returning server time: {server_time}")
        return server_time, None
    
    def get_local_server_time(self) -> dict:
        """Kamikaze zamanları için lokal saat (gun YOK)."""
        now = datetime.now()
        return {
            "saat": now.hour,
            "dakika": now.minute,
            "saniye": now.second,
            "milisaniye": int(now.microsecond / 1000)
        }
    
    def get_gps_time(self) -> dict:
        """Telemetri için GPS saati (gun YOK)."""
        now = datetime.now()
        return {
            "saat": now.hour,
            "dakika": now.minute,
            "saniye": now.second,
            "milisaniye": int(now.microsecond / 1000)
        }
    
    def get_qr_coordinate(self) -> Tuple[Optional[QRCoordinate], Optional[str]]:
        logger.info(f"[MOCK] Returning QR coordinate: {self._mock_qr_coord}")
        return self._mock_qr_coord, None
    
    def post_kamikaze_info(self, info: KamikazeInfo) -> Tuple[bool, Optional[str]]:
        logger.info(f"[MOCK] Kamikaze info received - QR: {info.qrMetni}")
        logger.info(f"[MOCK] Start time: {format_server_time(info.kamikazeBaslangicZamani)}")
        logger.info(f"[MOCK] End time: {format_server_time(info.kamikazeBitisZamani)}")
        return True, None
    
    def send_telemetry(self, data: Dict[str, Any]) -> bool:
        logger.debug(f"[MOCK] Telemetry sent: {data}")
        return True
    
    def close(self) -> None:
        logger.info("[MOCK] MockCommsClient closed")


if __name__ == "__main__":
    # Test mock client
    client = MockCommsClient()
    
    # Login - artık kadi/sifre ile
    success, error = client.login("test_user", "test_password")
    print(f"Login: {success}")
    
    # Get server time
    server_time, error = client.get_server_time()
    print(f"Server time: {format_server_time(server_time)}")
    
    # Get QR coordinate
    coord, error = client.get_qr_coordinate()
    print(f"QR Coordinate: lat={coord.latitude}, lon={coord.longitude}")
    
    # Post kamikaze info - artık kamikazeBaslangicZamani/kamikazeBitisZamani ile
    info = KamikazeInfo(
        kamikazeBaslangicZamani=client.get_local_server_time(),
        kamikazeBitisZamani=client.get_local_server_time(),
        qrMetni="TEST_QR_CONTENT_123"
    )
    success, error = client.post_kamikaze_info(info)
    print(f"Kamikaze info posted: {success}")
    
    client.close()
