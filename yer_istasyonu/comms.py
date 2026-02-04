#!/usr/bin/env python3
"""
Teknofest SIHA - Communications Module (v2)
Sunucu haberleşme modülü - timeout, retry, pydantic validation.

Özellikler:
- Timeout ayarı (connect, read ayrı)
- Retry/backoff mekanizması
- Pydantic payload validation
- TelemetryProvider interface
"""

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Protocol, Tuple

import requests
from pydantic import BaseModel, Field, ValidationError

logger = logging.getLogger(__name__)

# ============================================
# Pydantic Models (Payload Validation)
# ============================================


class ServerTime(BaseModel):
    """Sunucu saati formatı."""

    gun: int = Field(ge=1, le=31)
    saat: int = Field(ge=0, le=23)
    dakika: int = Field(ge=0, le=59)
    saniye: int = Field(ge=0, le=59)
    milisaniye: int = Field(ge=0, le=999)


class GPSTime(BaseModel):
    """GPS saati formatı (gun YOK!)."""

    saat: int = Field(ge=0, le=23)
    dakika: int = Field(ge=0, le=59)
    saniye: int = Field(ge=0, le=59)
    milisaniye: int = Field(ge=0, le=999)


class TelemetryPayload(BaseModel):
    """Telemetri paketi şeması."""

    takim_numarasi: int
    iha_enlem: float = Field(ge=-90, le=90)
    iha_boylam: float = Field(ge=-180, le=180)
    iha_irtifa: int = Field(ge=0)
    iha_dikilme: int = Field(ge=-90, le=90)
    iha_yonelme: int = Field(ge=0, le=360)
    iha_yatis: int = Field(ge=-90, le=90)
    iha_hiz: int = Field(ge=0)
    iha_batarya: int = Field(ge=0, le=100)
    iha_otonom: int = Field(ge=0, le=1)
    iha_kilitlenme: int = Field(ge=0, le=1)
    hedef_merkez_X: int = Field(ge=0)
    hedef_merkez_Y: int = Field(ge=0)
    hedef_genislik: int = Field(ge=0)
    hedef_yukseklik: int = Field(ge=0)
    gps_saati: GPSTime


class KamikazePayload(BaseModel):
    """Kamikaze bilgisi şeması."""

    kamikazeBaslangicZamani: GPSTime
    kamikazeBitisZamani: GPSTime
    qrMetni: str = Field(min_length=1)


class QRCoordinateResponse(BaseModel):
    """QR koordinat yanıtı."""

    enlem: float = Field(ge=-90, le=90)
    boylam: float = Field(ge=-180, le=180)
    irtifa: float = Field(ge=0)


# ============================================
# Data Classes
# ============================================


@dataclass
class KamikazeInfo:
    """Kamikaze bilgisi veri yapısı."""

    kamikazeBaslangicZamani: dict
    kamikazeBitisZamani: dict
    qrMetni: str


@dataclass
class QRCoordinate:
    """QR koordinat bilgisi."""

    latitude: float
    longitude: float
    altitude: float


# ============================================
# Interfaces
# ============================================


class TelemetryProvider(Protocol):
    """
    Telemetri sağlayıcı interface.
    MAVLink/DroneKit veya simülasyon implementasyonu için.
    """

    def get_position(self) -> Tuple[float, float, float]:
        """(latitude, longitude, altitude) döndür."""
        ...

    def get_attitude(self) -> Tuple[float, float, float]:
        """(pitch, yaw, roll) döndür."""
        ...

    def get_velocity(self) -> float:
        """Yer hızı (m/s) döndür."""
        ...

    def get_battery(self) -> int:
        """Batarya yüzdesi döndür."""
        ...

    def is_autonomous(self) -> bool:
        """Otonom mod mu?"""
        ...


class MockTelemetryProvider:
    """Mock telemetri sağlayıcı (test için)."""

    def get_position(self) -> Tuple[float, float, float]:
        return (39.925533, 32.866287, 100.0)

    def get_attitude(self) -> Tuple[float, float, float]:
        return (0, 0, 0)

    def get_velocity(self) -> float:
        return 10.0

    def get_battery(self) -> int:
        return 100

    def is_autonomous(self) -> bool:
        return True


# ============================================
# HTTP Client with Retry
# ============================================


@dataclass
class RetryConfig:
    """Retry konfigürasyonu."""

    max_attempts: int = 3
    backoff_seconds: List[float] = field(default_factory=lambda: [1.0, 2.0, 4.0])
    retry_on_status: List[int] = field(default_factory=lambda: [500, 502, 503, 504])


class HTTPClient:
    """
    Retry/timeout destekli HTTP client.
    """

    def __init__(
        self,
        base_url: str,
        timeout: Tuple[float, float] = (3.0, 10.0),
        retry_config: Optional[RetryConfig] = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout  # (connect, read)
        self.retry_config = retry_config or RetryConfig()
        self.session = requests.Session()

    def _request_with_retry(
        self,
        method: str,
        endpoint: str,
        **kwargs,
    ) -> requests.Response:
        """HTTP istek with retry."""
        url = f"{self.base_url}{endpoint}"
        kwargs.setdefault("timeout", self.timeout)

        last_error = None
        attempts = self.retry_config.max_attempts

        for attempt in range(attempts):
            try:
                response = self.session.request(method, url, **kwargs)

                # Retry on specific status codes
                if response.status_code in self.retry_config.retry_on_status:
                    if attempt < attempts - 1:
                        wait = self.retry_config.backoff_seconds[
                            min(attempt, len(self.retry_config.backoff_seconds) - 1)
                        ]
                        logger.warning(
                            f"Retry {attempt + 1}/{attempts} after {wait}s "
                            f"(status {response.status_code})"
                        )
                        time.sleep(wait)
                        continue

                return response

            except requests.exceptions.RequestException as e:
                last_error = e
                if attempt < attempts - 1:
                    wait = self.retry_config.backoff_seconds[
                        min(attempt, len(self.retry_config.backoff_seconds) - 1)
                    ]
                    logger.warning(f"Retry {attempt + 1}/{attempts} after {wait}s: {e}")
                    time.sleep(wait)

        raise last_error or requests.exceptions.RequestException("Max retries exceeded")

    def get(self, endpoint: str, **kwargs) -> requests.Response:
        return self._request_with_retry("GET", endpoint, **kwargs)

    def post(self, endpoint: str, **kwargs) -> requests.Response:
        return self._request_with_retry("POST", endpoint, **kwargs)


# ============================================
# CommsClient
# ============================================


class CommsClient:
    """
    Yarışma sunucusuyla haberleşme istemcisi.

    Features:
    - Timeout (connect, read ayrı)
    - Retry/backoff (3 deneme)
    - Pydantic payload validation
    """

    def __init__(
        self,
        server_url: str = "http://127.0.0.25:5000",
        timeout: Tuple[float, float] = (3.0, 10.0),
        max_retries: int = 3,
    ):
        self.http = HTTPClient(
            base_url=server_url,
            timeout=timeout,
            retry_config=RetryConfig(max_attempts=max_retries),
        )
        self.is_logged_in = False
        self._team_id: Optional[int] = None

        logger.info(f"CommsClient initialized: {server_url}, timeout={timeout}")

    def login(self, kadi: str, sifre: str) -> Tuple[bool, Optional[str]]:
        """Sisteme giriş yap."""
        try:
            payload = {"kadi": kadi, "sifre": sifre}
            response = self.http.post("/api/giris", json=payload)

            if response.status_code == 200:
                self.is_logged_in = True
                self._team_id = kadi
                logger.info(f"Login successful: {kadi}")
                return True, None
            else:
                error = f"Login failed: {response.status_code}"
                logger.error(error)
                return False, error

        except requests.exceptions.RequestException as e:
            error = f"Login request failed: {e}"
            logger.error(error)
            return False, error

    def get_server_time(self) -> Tuple[Optional[dict], Optional[str]]:
        """Sunucu saatini al."""
        try:
            response = self.http.get("/api/sunucusaati")

            if response.status_code == 200:
                data = response.json()
                # Validate
                server_time = ServerTime(**data)
                return server_time.model_dump(), None
            else:
                return None, f"Failed: {response.status_code}"

        except ValidationError as e:
            return None, f"Invalid response: {e}"
        except requests.exceptions.RequestException as e:
            return None, str(e)

    def get_gps_time(self) -> dict:
        """GPS saati döndür (lokal)."""
        now = datetime.now()
        return {
            "saat": now.hour,
            "dakika": now.minute,
            "saniye": now.second,
            "milisaniye": int(now.microsecond / 1000),
        }

    def get_local_server_time(self) -> dict:
        """Kamikaze zamanları için lokal saat."""
        return self.get_gps_time()

    def get_qr_coordinate(self) -> Tuple[Optional[QRCoordinate], Optional[str]]:
        """QR hedef koordinatlarını al."""
        try:
            response = self.http.get("/api/qr_koordinati")

            if response.status_code == 200:
                data = response.json()
                coord = QRCoordinate(
                    latitude=data.get("enlem", 0),
                    longitude=data.get("boylam", 0),
                    altitude=data.get("irtifa", 0),
                )
                logger.info(f"QR coordinate: {coord}")
                return coord, None
            else:
                return None, f"Failed: {response.status_code}"

        except requests.exceptions.RequestException as e:
            return None, str(e)

    def send_telemetry(self, data: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
        """
        Telemetri gönder (validated).

        Args:
            data: Telemetri verisi (dict)
        """
        try:
            # Validate before sending
            payload = TelemetryPayload(**data)

            response = self.http.post(
                "/api/telemetri_gonder",
                json=payload.model_dump(),
            )

            if response.status_code == 200:
                return True, None
            else:
                return False, f"Failed: {response.status_code}"

        except ValidationError as e:
            error = f"Invalid telemetry: {e}"
            logger.error(error)
            return False, error
        except requests.exceptions.RequestException as e:
            return False, str(e)

    def send_kamikaze_info(self, info: KamikazeInfo) -> Tuple[bool, Optional[str]]:
        """Kamikaze bilgisi gönder."""
        try:
            # Convert to payload
            payload = KamikazePayload(
                kamikazeBaslangicZamani=GPSTime(**info.kamikazeBaslangicZamani),
                kamikazeBitisZamani=GPSTime(**info.kamikazeBitisZamani),
                qrMetni=info.qrMetni,
            )

            response = self.http.post(
                "/api/kamikaze_bilgisi",
                json=payload.model_dump(),
            )

            if response.status_code == 200:
                logger.info(f"Kamikaze info sent: {info.qrMetni}")
                return True, None
            else:
                return False, f"Failed: {response.status_code}"

        except ValidationError as e:
            error = f"Invalid kamikaze info: {e}"
            logger.error(error)
            return False, error
        except requests.exceptions.RequestException as e:
            return False, str(e)

    def close(self) -> None:
        """Session kapat."""
        self.http.session.close()


# ============================================
# Mock Client
# ============================================


class MockCommsClient:
    """Test için mock client."""

    def __init__(self, *args, **kwargs):
        self.is_logged_in = False
        self._team_id: Optional[int] = None
        logger.info("MockCommsClient initialized")

    def login(self, kadi: str, sifre: str) -> Tuple[bool, Optional[str]]:
        self.is_logged_in = True
        self._team_id = kadi
        logger.info(f"[MOCK] Login: {kadi}")
        return True, None

    def get_server_time(self) -> Tuple[Optional[dict], Optional[str]]:
        now = datetime.now()
        return {
            "gun": now.day,
            "saat": now.hour,
            "dakika": now.minute,
            "saniye": now.second,
            "milisaniye": int(now.microsecond / 1000),
        }, None

    def get_gps_time(self) -> dict:
        now = datetime.now()
        return {
            "saat": now.hour,
            "dakika": now.minute,
            "saniye": now.second,
            "milisaniye": int(now.microsecond / 1000),
        }

    def get_local_server_time(self) -> dict:
        return self.get_gps_time()

    def get_qr_coordinate(self) -> Tuple[Optional[QRCoordinate], Optional[str]]:
        return QRCoordinate(39.925533, 32.866287, 0.0), None

    def send_telemetry(self, data: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
        logger.debug("[MOCK] Telemetry sent")
        return True, None

    def send_kamikaze_info(self, info: KamikazeInfo) -> Tuple[bool, Optional[str]]:
        logger.info(f"[MOCK] Kamikaze info: {info.qrMetni}")
        return True, None

    def close(self) -> None:
        pass


if __name__ == "__main__":
    # Test
    logging.basicConfig(level=logging.DEBUG)

    client = MockCommsClient()
    print(client.login("TEST", "test"))
    print(client.get_server_time())
    print(client.get_qr_coordinate())
