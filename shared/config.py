#!/usr/bin/env python3
"""
Teknofest SIHA - Configuration Management
pydantic-settings ile ortam değişkenleri yönetimi.

Kullanım:
    from shared.config import get_settings
    settings = get_settings()
    print(settings.server_url)

.env dosyası örneği:
    SERVER_URL=http://127.0.0.25:5000
    TEAM_USERNAME=TAKIM_001
    TEAM_PASSWORD=password123
    MODEL_PATH=models/best.pt
    DEBUG=true
"""

import logging
from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)


class Settings(BaseSettings):
    """
    Uygulama ayarları.
    
    Değerler şu sırayla okunur:
    1. Ortam değişkenleri
    2. .env dosyası
    3. Default değerler
    """
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )
    
    # Server
    server_url: str = Field(
        default="http://127.0.0.25:5000",
        description="Yarışma sunucu URL'i"
    )
    
    # Authentication
    team_username: str = Field(
        default="TAKIM_001",
        description="Takım kullanıcı adı"
    )
    team_password: str = Field(
        default="password",
        description="Takım şifresi"
    )
    
    # Timeouts (seconds)
    connect_timeout: float = Field(
        default=3.0,
        description="HTTP bağlantı timeout"
    )
    read_timeout: float = Field(
        default=10.0,
        description="HTTP okuma timeout"
    )
    retry_attempts: int = Field(
        default=3,
        description="HTTP retry sayısı"
    )
    
    # Model
    model_path: Optional[str] = Field(
        default=None,
        description="YOLO model dosyası yolu"
    )
    
    # Detection
    min_lock_area_ratio: float = Field(
        default=0.05,
        description="Minimum kilitlenme alanı oranı (%5)"
    )
    max_decode_attempts: int = Field(
        default=3,
        description="QR decode maksimum deneme"
    )
    decode_timeout_ms: int = Field(
        default=500,
        description="Tek decode denemesi timeout (ms)"
    )
    
    # FSM
    station_lost_timeout: float = Field(
        default=3.0,
        description="Station kaybolunca bekleme süresi"
    )
    qr_decode_deadline: float = Field(
        default=2.0,
        description="QR decode deadline (şartname: 2 saniye)"
    )
    qr_search_timeout: float = Field(
        default=5.0,
        description="QR arama timeout"
    )
    
    # Paths
    debug_dir: str = Field(
        default="runs",
        description="Debug çıktı klasörü"
    )
    backgrounds_dir: str = Field(
        default="data_raw/backgrounds",
        description="Background görselleri klasörü"
    )
    qr_sources_dir: str = Field(
        default="data_raw/qr_sources",
        description="QR kaynak görselleri klasörü"
    )
    
    # Debug
    debug: bool = Field(
        default=False,
        description="Debug modu"
    )
    log_level: str = Field(
        default="INFO",
        description="Log seviyesi"
    )
    
    @property
    def http_timeout(self) -> tuple:
        """Requests timeout tuple."""
        return (self.connect_timeout, self.read_timeout)
    
    @property
    def retry_backoff(self) -> list:
        """Retry backoff süreleri."""
        return [1, 2, 4][:self.retry_attempts]


@lru_cache()
def get_settings() -> Settings:
    """
    Cached settings instance.
    
    Returns:
        Settings: Uygulama ayarları
    """
    settings = Settings()
    logger.debug(f"Settings loaded: server_url={settings.server_url}")
    return settings


def setup_logging(
    level: int = logging.INFO,
    log_file: Optional[Path] = None,
    format_str: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
) -> None:
    """
    Logging yapılandırması.
    
    Args:
        level: Log seviyesi
        log_file: Opsiyonel log dosyası
        format_str: Log formatı
    """
    handlers = [logging.StreamHandler()]
    
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=level,
        format=format_str,
        handlers=handlers,
        force=True,
    )
    
    # Reduce noise from third-party
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("ultralytics").setLevel(logging.WARNING)


if __name__ == "__main__":
    # Test
    settings = get_settings()
    print(f"Server URL: {settings.server_url}")
    print(f"Team: {settings.team_username}")
    print(f"Timeout: {settings.http_timeout}")
    print(f"Lock area ratio: {settings.min_lock_area_ratio}")
