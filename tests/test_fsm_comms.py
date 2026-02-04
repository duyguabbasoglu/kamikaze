#!/usr/bin/env python3
"""
Teknofest SIHA - Comprehensive Test Suite
C. FSM (State Machine) Testleri + D. Haberleşme Testleri

Test IDs: TEST-FSM-01 to TEST-FSM-04, TEST-COM-01 to TEST-COM-04
"""

import pytest
import time
import sys
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parents[1]))

from otonom.kamikaze.state_machine import (
    KamikazeState,
    KamikazeFSM,
    FSMConfig,
    FSMContext,
    FSMEffect,
)
from yer_istasyonu.comms import (
    CommsClient,
    MockCommsClient,
    KamikazeInfo,
    QRCoordinate,
    TelemetryPayload,
    KamikazePayload,
    GPSTime,
)


class TestFSM01_NormalFlow:
    """TEST-FSM-01: Normal akış (SEARCH → TRACK → LOCK → DIVE → SUCCESS)."""
    
    def test_full_mission_flow(self):
        """SEARCH → TRACK_STATION → SEARCH_QR → TRACK_QR → DIVE → SUCCESS."""
        config = FSMConfig(min_lock_frames=2, qr_decode_deadline=10.0)
        fsm = KamikazeFSM(config)
        
        # IDLE → SEARCH
        fsm.start()
        assert fsm.state == KamikazeState.SEARCH_STATION
        
        # Station bulundu (2 frame)
        fsm.update(station_detected=True, station_lock_valid=False)
        fsm.update(station_detected=True, station_lock_valid=False)
        assert fsm.state == KamikazeState.TRACK_STATION
        
        # Lock valid
        fsm.update(station_detected=True, station_lock_valid=True)
        assert fsm.state == KamikazeState.SEARCH_QR
        
        # QR bulundu
        fsm.update(station_detected=True, station_lock_valid=True, qr_detected=True)
        assert fsm.state == KamikazeState.TRACK_QR
        
        # QR decode edildi
        fsm.update(
            station_detected=True,
            station_lock_valid=True,
            qr_detected=True,
            qr_decoded=True,
            qr_text="TEST_QR_123"
        )
        assert fsm.state == KamikazeState.DIVE
        
        # Mission complete
        fsm.update(
            station_detected=True,
            station_lock_valid=True,
            qr_detected=True,
            qr_decoded=True,
            qr_text="TEST_QR_123"
        )
        assert fsm.state == KamikazeState.REPORT_SUCCESS
        
        # Terminal state
        assert fsm.is_terminal_state()


class TestFSM02_LockInvalid:
    """TEST-FSM-02: Lock invalid (%5 altı)."""
    
    def test_lock_invalid_stays_in_track(self):
        """Lock invalid olunca QR aramaya geçilmiyor."""
        config = FSMConfig(min_lock_frames=1)
        fsm = KamikazeFSM(config)
        fsm.start()
        
        # Station bulundu ama lock invalid
        fsm.update(station_detected=True, station_lock_valid=False)
        assert fsm.state == KamikazeState.TRACK_STATION
        
        # Hala invalid
        fsm.update(station_detected=True, station_lock_valid=False)
        assert fsm.state == KamikazeState.TRACK_STATION
        
        # QR aramaya geçmemiş olmalı
        assert fsm.state != KamikazeState.SEARCH_QR


class TestFSM03_QRTimeout:
    """TEST-FSM-03: QR timeout."""
    
    def test_qr_search_timeout_to_pass(self):
        """QR okunmazsa sistem takılmıyor, PASS'e düşüyor."""
        config = FSMConfig(
            min_lock_frames=1,
            qr_search_timeout=0.1  # Çok kısa timeout
        )
        fsm = KamikazeFSM(config)
        fsm.start()
        
        # Station + lock valid
        fsm.update(station_detected=True, station_lock_valid=False)
        fsm.update(station_detected=True, station_lock_valid=True)
        assert fsm.state == KamikazeState.SEARCH_QR
        
        # Timeout bekle
        time.sleep(0.15)
        
        # QR bulunamadı
        fsm.update(station_detected=True, station_lock_valid=True, qr_detected=False)
        
        assert fsm.state == KamikazeState.PASS


class TestFSM04_SinglePacket:
    """TEST-FSM-04: Tek kilit = tek paket."""
    
    def test_single_kamikaze_info_trigger(self):
        """Aynı lock için 2 kez paket tetiklenmez."""
        config = FSMConfig(min_lock_frames=1, qr_decode_deadline=10.0)
        fsm = KamikazeFSM(config)
        fsm.start()
        
        # Full flow to SUCCESS
        fsm.update(station_detected=True, station_lock_valid=False)
        fsm.update(station_detected=True, station_lock_valid=True)
        fsm.update(station_detected=True, station_lock_valid=True, qr_detected=True)
        fsm.update(
            station_detected=True,
            station_lock_valid=True,
            qr_detected=True,
            qr_decoded=True,
            qr_text="TEST"
        )
        fsm.update(
            station_detected=True,
            station_lock_valid=True,
            qr_detected=True,
            qr_decoded=True,
            qr_text="TEST"
        )
        
        assert fsm.state == KamikazeState.REPORT_SUCCESS
        
        # Tekrar update çağrılınca state değişmez
        old_state = fsm.state
        fsm.update(
            station_detected=True,
            station_lock_valid=True,
            qr_detected=True,
            qr_decoded=True,
            qr_text="TEST"
        )
        assert fsm.state == old_state  # Terminal state'te kalır
        
        # should_send_kamikaze_info sadece SUCCESS'te true
        assert fsm.should_send_kamikaze_info()


# ============================================
# D. Haberleşme Testleri
# ============================================


class TestCOM01_QRCoordinateFields:
    """TEST-COM-01: QR koordinatı alan uyumu."""
    
    def test_qr_coordinate_fields(self):
        """QRCoordinate doğru alanları içeriyor."""
        coord = QRCoordinate(
            latitude=39.925533,
            longitude=32.866287,
            altitude=100.0
        )
        
        assert hasattr(coord, 'latitude')
        assert hasattr(coord, 'longitude')
        assert hasattr(coord, 'altitude')
        
        assert coord.latitude == 39.925533
        assert coord.longitude == 32.866287
    
    def test_mock_client_returns_coordinate(self):
        """Mock client QR koordinatı döndürüyor."""
        client = MockCommsClient()
        coord, error = client.get_qr_coordinate()
        
        assert coord is not None
        assert error is None
        assert coord.latitude != 0
        assert coord.longitude != 0


class TestCOM02_KilitlenmePaketi:
    """TEST-COM-02: Kilitlenme paketi gönderimi."""
    
    def test_telemetry_payload_valid(self):
        """Telemetri payload şeması doğru."""
        payload = TelemetryPayload(
            takim_numarasi=1,
            iha_enlem=39.925,
            iha_boylam=32.866,
            iha_irtifa=100,
            iha_dikilme=0,
            iha_yonelme=180,
            iha_yatis=0,
            iha_hiz=10,
            iha_batarya=85,
            iha_otonom=1,
            iha_kilitlenme=1,
            hedef_merkez_X=320,
            hedef_merkez_Y=240,
            hedef_genislik=200,
            hedef_yukseklik=200,
            gps_saati=GPSTime(saat=12, dakika=30, saniye=45, milisaniye=123)
        )
        
        assert payload.iha_kilitlenme == 1
        assert payload.takim_numarasi == 1
    
    def test_send_telemetry_mock(self):
        """Mock client telemetri gönderiyor."""
        client = MockCommsClient()
        success, error = client.send_telemetry({
            "takim_numarasi": 1,
            "iha_enlem": 39.9,
            "iha_boylam": 32.8,
        })
        
        assert success is True
        assert error is None


class TestCOM03_KamikazePaketi:
    """TEST-COM-03: Kamikaze paketi exception yok."""
    
    def test_kamikaze_info_no_exception(self):
        """send_kamikaze_info() exception atmıyor."""
        client = MockCommsClient()
        
        info = KamikazeInfo(
            kamikazeBaslangicZamani={"saat": 12, "dakika": 30, "saniye": 0, "milisaniye": 0},
            kamikazeBitisZamani={"saat": 12, "dakika": 30, "saniye": 2, "milisaniye": 0},
            qrMetni="TEST_QR_123"
        )
        
        # Exception atmamalı
        try:
            success, error = client.send_kamikaze_info(info)
            assert success is True
        except Exception as e:
            pytest.fail(f"Exception atıldı: {e}")
    
    def test_kamikaze_payload_valid(self):
        """Kamikaze payload şeması doğru."""
        payload = KamikazePayload(
            kamikazeBaslangicZamani=GPSTime(saat=12, dakika=30, saniye=0, milisaniye=0),
            kamikazeBitisZamani=GPSTime(saat=12, dakika=30, saniye=2, milisaniye=500),
            qrMetni="HEDEF_A1"
        )
        
        assert payload.qrMetni == "HEDEF_A1"


class TestCOM04_TimeFormat:
    """TEST-COM-04: Zaman formatı (UTC/sunucu)."""
    
    def test_gps_time_format(self):
        """GPS saati doğru formatta."""
        client = MockCommsClient()
        gps_time = client.get_gps_time()
        
        assert "saat" in gps_time
        assert "dakika" in gps_time
        assert "saniye" in gps_time
        assert "milisaniye" in gps_time
        
        # gun olmamalı (GPS time)
        assert "gun" not in gps_time
    
    def test_server_time_format(self):
        """Sunucu saati gun içeriyor."""
        client = MockCommsClient()
        server_time, error = client.get_server_time()
        
        assert server_time is not None
        assert "gun" in server_time
        assert "saat" in server_time


class TestFSMEffect:
    """FSMEffect dataclass testi."""
    
    def test_effect_defaults(self):
        """Effect default değerleri doğru."""
        effect = FSMEffect()
        
        assert effect.send_telemetry is False
        assert effect.send_kamikaze_info is False
        assert effect.start_dive is False
        assert effect.log_message is None
    
    def test_effect_with_values(self):
        """Effect değerleri atanabiliyor."""
        effect = FSMEffect(
            send_kamikaze_info=True,
            qr_text="TEST",
            start_dive=True
        )
        
        assert effect.send_kamikaze_info is True
        assert effect.qr_text == "TEST"
        assert effect.start_dive is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
