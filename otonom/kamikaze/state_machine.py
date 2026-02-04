#!/usr/bin/env python3
"""
Teknofest SIHA - Kamikaze State Machine
Otonom dalış karar mekanizması (FSM).

State'ler:
    IDLE -> SEARCH_STATION -> TRACK_STATION -> SEARCH_QR -> TRACK_QR -> DIVE -> SUCCESS/PASS

Geçiş koşulları şartnameden türetilmiştir.
"""

import time
import logging
from enum import Enum, auto
from dataclasses import dataclass
from typing import Optional, Tuple

logger = logging.getLogger('siha.fsm')


class KamikazeState(Enum):
    """Kamikaze görevi durum makinesi state'leri."""
    
    IDLE = auto()            # Başlangıç / beklemede
    SEARCH_STATION = auto()  # İntikal - Station ara
    TRACK_STATION = auto()   # Station bulundu, takip et
    SEARCH_QR = auto()       # Station içinde QR ara
    TRACK_QR = auto()        # QR bulundu, decode dene
    DIVE = auto()            # Dalış modunda
    REPORT_SUCCESS = auto()  # Başarılı tamamlama
    PASS = auto()            # Pas geçme (timeout/fail)


@dataclass
class FSMConfig:
    """
    FSM konfigürasyonu.
    
    Deadline Tanımları:
    - station_lost_timeout: Station kaybolunca yeniden aramaya geçmeden önce bekleme
    - qr_search_timeout: Lock valid olduktan sonra QR arama max süresi
    - qr_decode_deadline: DIVE state'te QR decode için şartname deadline (2 saniye)
    """
    # Timeouts
    station_lost_timeout: float = 3.0    # Station kaybedilirse N saniye bekle
    qr_search_timeout: float = 5.0       # QR arama timeout (lock valid -> QR found)
    qr_decode_deadline: float = 2.0      # Şartname: QR decode max 2 saniye
    mission_timeout: float = 60.0        # Toplam görev timeout (opsiyonel)
    
    # Frame thresholds
    min_lock_frames: int = 5             # Kilitlenme için minimum ardışık frame
    
    # Area rules
    min_area_ratio: float = 0.05         # %5 minimum alan kuralı
    
    # Retry limits
    max_decode_attempts: int = 3         # Maximum decode deneme sayısı


@dataclass
class FSMContext:
    """FSM bağlam verileri."""
    station_detected: bool = False
    station_lock_valid: bool = False
    qr_detected: bool = False
    qr_decoded: bool = False
    qr_text: Optional[str] = None
    
    # Counters
    consecutive_station_frames: int = 0
    consecutive_no_station_frames: int = 0
    consecutive_qr_frames: int = 0
    decode_attempts: int = 0
    
    # Timers
    station_lost_time: Optional[float] = None
    qr_search_start_time: Optional[float] = None
    dive_start_time: Optional[float] = None
    mission_start_time: Optional[float] = None


@dataclass
class FSMEffect:
    """
    State transition'dan dönen yan etkiler.
    
    Bu pattern sayesinde:
    - FSM sadece state değiştirir
    - Yan etkiler (comms, guidance) caller tarafından uygulanır
    - Test edilmesi kolay
    - Tek tetik garantisi
    """
    # Telemetry
    send_telemetry: bool = False
    
    # Kamikaze
    send_kamikaze_info: bool = False
    kamikaze_start_time: Optional[dict] = None
    kamikaze_end_time: Optional[dict] = None
    qr_text: Optional[str] = None
    
    # Guidance
    start_dive: bool = False
    abort_dive: bool = False
    
    # Logging
    log_message: Optional[str] = None
    log_level: str = "INFO"


class KamikazeFSM:
    """
    Kamikaze görevi için Finite State Machine.
    
    Flowchart:
    
    IDLE
      │
      └─(start)─> SEARCH_STATION
                      │
                      └─(station found)─> TRACK_STATION
                                              │
                      ┌─(station lost N sec)──┘
                      │                       │
                      v                       └─(lock valid)─> SEARCH_QR
                 SEARCH_STATION                                    │
                                                                   │
                                              ┌─(qr timeout)───────┘
                                              │                    │
                                              v                    └─(qr found)─> TRACK_QR
                                             PASS                                    │
                                                                                     │
                                                              ┌─(decode fail)────────┘
                                                              │                      │
                                                              v                      └─(decoded)─> DIVE
                                                             PASS                                    │
                                                                                                     │
                                                                                    ┌─(timeout)──────┘
                                                                                    │                │
                                                                                    v                └─> REPORT_SUCCESS
                                                                                   PASS
    """
    
    def __init__(self, config: Optional[FSMConfig] = None):
        self.config = config or FSMConfig()
        self.state = KamikazeState.IDLE
        self.context = FSMContext()
        self.transition_reason: Optional[str] = None
        self._state_enter_time = time.time()
        
        logger.info("KamikazeFSM initialized")
    
    def reset(self) -> None:
        """FSM'i sıfırla."""
        self.state = KamikazeState.IDLE
        self.context = FSMContext()
        self.transition_reason = None
        self._state_enter_time = time.time()
        logger.info("FSM reset")
    
    def start(self) -> None:
        """Görevi başlat."""
        if self.state == KamikazeState.IDLE:
            self._transition_to(KamikazeState.SEARCH_STATION, "Mission started")
    
    def _transition_to(self, new_state: KamikazeState, reason: str) -> None:
        """State geçişi yap."""
        old_state = self.state
        self.state = new_state
        self.transition_reason = reason
        self._state_enter_time = time.time()
        
        logger.info(f"FSM Transition: {old_state.name} -> {new_state.name} ({reason})")
    
    def get_state_duration(self) -> float:
        """Mevcut state'te geçen süre."""
        return time.time() - self._state_enter_time
    
    def update(self, 
               station_detected: bool = False,
               station_lock_valid: bool = False,
               qr_detected: bool = False,
               qr_decoded: bool = False,
               qr_text: Optional[str] = None) -> KamikazeState:
        """
        FSM'i güncel tespit sonuçlarıyla güncelle.
        
        Args:
            station_detected: Station görünüyor mu
            station_lock_valid: Kilitlenme %5 kuralına uygun mu
            qr_detected: QR tespit edildi mi
            qr_decoded: QR decode edildi mi
            qr_text: Decode edilen QR metni
            
        Returns:
            KamikazeState: Güncel state
        """
        ctx = self.context
        now = time.time()
        
        # Context güncelle
        ctx.station_detected = station_detected
        ctx.station_lock_valid = station_lock_valid
        ctx.qr_detected = qr_detected
        ctx.qr_decoded = qr_decoded
        ctx.qr_text = qr_text
        
        # Station counter güncelle
        if station_detected:
            ctx.consecutive_station_frames += 1
            ctx.consecutive_no_station_frames = 0
            ctx.station_lost_time = None
        else:
            ctx.consecutive_no_station_frames += 1
            ctx.consecutive_station_frames = 0
            if ctx.station_lost_time is None:
                ctx.station_lost_time = now
        
        # QR counter güncelle
        if qr_detected:
            ctx.consecutive_qr_frames += 1
        else:
            ctx.consecutive_qr_frames = 0
        
        # State transitions
        self._process_state(now)
        
        return self.state
    
    def _process_state(self, now: float) -> None:
        """State'e göre geçiş mantığı işle."""
        ctx = self.context
        cfg = self.config
        
        if self.state == KamikazeState.IDLE:
            # IDLE'da kalır, start() çağrılana kadar
            pass
        
        elif self.state == KamikazeState.SEARCH_STATION:
            # Station arıyor
            if ctx.station_detected and ctx.consecutive_station_frames >= cfg.min_lock_frames:
                self._transition_to(KamikazeState.TRACK_STATION, "Station found, tracking")
        
        elif self.state == KamikazeState.TRACK_STATION:
            # Station takip
            if not ctx.station_detected:
                # Station kayboldu
                if ctx.station_lost_time and (now - ctx.station_lost_time) > cfg.station_lost_timeout:
                    self._transition_to(KamikazeState.SEARCH_STATION, "Station lost, re-searching")
            elif ctx.station_lock_valid:
                # Lock geçerli, QR aramaya geç
                ctx.qr_search_start_time = now
                self._transition_to(KamikazeState.SEARCH_QR, "Lock valid, searching QR")
        
        elif self.state == KamikazeState.SEARCH_QR:
            # QR arıyor
            if not ctx.station_detected:
                # Station kayboldu
                self._transition_to(KamikazeState.SEARCH_STATION, "Station lost during QR search")
            elif ctx.qr_detected:
                self._transition_to(KamikazeState.TRACK_QR, "QR detected")
            elif ctx.qr_search_start_time and (now - ctx.qr_search_start_time) > cfg.qr_search_timeout:
                self._transition_to(KamikazeState.PASS, "QR search timeout")
        
        elif self.state == KamikazeState.TRACK_QR:
            # QR takip ve decode dene
            if ctx.qr_decoded:
                ctx.dive_start_time = now
                self._transition_to(KamikazeState.DIVE, "QR decoded, initiating dive")
            elif not ctx.qr_detected:
                # QR kayboldu
                self._transition_to(KamikazeState.SEARCH_QR, "QR lost, re-searching")
            elif not ctx.station_detected:
                self._transition_to(KamikazeState.SEARCH_STATION, "Station lost during QR tracking")
        
        elif self.state == KamikazeState.DIVE:
            # Dalış modunda
            dive_duration = now - (ctx.dive_start_time or now)
            
            if dive_duration > cfg.qr_decode_deadline:
                # 2 saniye deadline
                self._transition_to(KamikazeState.PASS, "Dive timeout (2s deadline)")
            elif ctx.qr_decoded and ctx.qr_text:
                self._transition_to(KamikazeState.REPORT_SUCCESS, "Mission complete")
        
        elif self.state == KamikazeState.REPORT_SUCCESS:
            # Başarılı - terminal state
            pass
        
        elif self.state == KamikazeState.PASS:
            # Pas geçme - terminal state  
            pass
    
    def should_send_kamikaze_info(self) -> bool:
        """Kamikaze bilgisi gönderilmeli mi?"""
        return self.state == KamikazeState.REPORT_SUCCESS
    
    def is_terminal_state(self) -> bool:
        """Terminal state'te mi?"""
        return self.state in (KamikazeState.REPORT_SUCCESS, KamikazeState.PASS)
    
    def get_status_text(self) -> str:
        """UI için durum metni."""
        state_texts = {
            KamikazeState.IDLE: "Hazır",
            KamikazeState.SEARCH_STATION: "Station Aranıyor...",
            KamikazeState.TRACK_STATION: "Station Takip",
            KamikazeState.SEARCH_QR: "QR Aranıyor...",
            KamikazeState.TRACK_QR: "QR Takip / Decode",
            KamikazeState.DIVE: "DALIŞ",
            KamikazeState.REPORT_SUCCESS: "GÖREV TAMAMLANDI ✓",
            KamikazeState.PASS: "PAS GEÇİLDİ ✗"
        }
        return state_texts.get(self.state, self.state.name)
    
    def get_integration_output(self) -> dict:
        """
        Entegrasyon çıktısı (Güdüm + Haberleşme için).
        
        Returns:
            dict: {
                'state': str,
                'state_duration': float,
                'station_locked': bool,
                'lock_valid': bool,
                'qr_decoded': bool,
                'qr_text': Optional[str],
                'is_diving': bool,
                'transition_reason': Optional[str]
            }
        """
        return {
            'state': self.state.name,
            'state_duration': self.get_state_duration(),
            'station_locked': self.context.station_detected,
            'lock_valid': self.context.station_lock_valid,
            'qr_decoded': self.context.qr_decoded,
            'qr_text': self.context.qr_text,
            'is_diving': self.state == KamikazeState.DIVE,
            'is_complete': self.is_terminal_state(),
            'transition_reason': self.transition_reason
        }


if __name__ == "__main__":
    # Test kodu
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    print("Testing KamikazeFSM...")
    
    fsm = KamikazeFSM()
    print(f"Initial state: {fsm.state.name}")
    
    # Start
    fsm.start()
    print(f"After start: {fsm.state.name}")
    
    # Simulate station detection
    for i in range(6):
        fsm.update(station_detected=True, station_lock_valid=False)
    print(f"After 6 frames with station: {fsm.state.name}")
    
    # Lock becomes valid
    fsm.update(station_detected=True, station_lock_valid=True)
    print(f"After lock valid: {fsm.state.name}")
    
    # QR detected
    fsm.update(station_detected=True, station_lock_valid=True, qr_detected=True)
    print(f"After QR detected: {fsm.state.name}")
    
    # QR decoded
    fsm.update(station_detected=True, station_lock_valid=True, 
               qr_detected=True, qr_decoded=True, qr_text="TEST_QR_123")
    print(f"After QR decoded: {fsm.state.name}")
    
    # Mission complete
    fsm.update(station_detected=True, station_lock_valid=True,
               qr_detected=True, qr_decoded=True, qr_text="TEST_QR_123")
    print(f"Final state: {fsm.state.name}")
    print(f"Status: {fsm.get_status_text()}")
    print(f"Integration output: {fsm.get_integration_output()}")
    
    print("\nState Machine module loaded successfully!")
