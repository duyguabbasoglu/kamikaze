#!/usr/bin/env python3
"""
Tests for state machine module.
"""

import pytest
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from otonom.kamikaze.state_machine import (
    KamikazeState, KamikazeFSM, FSMConfig, FSMContext
)


class TestKamikazeState:
    """KamikazeState enum testleri."""
    
    def test_all_states_defined(self):
        """Tüm state'ler tanımlı olmalı."""
        expected_states = [
            'IDLE', 'SEARCH_STATION', 'TRACK_STATION', 
            'SEARCH_QR', 'TRACK_QR', 'DIVE',
            'REPORT_SUCCESS', 'PASS'
        ]
        
        for state_name in expected_states:
            assert hasattr(KamikazeState, state_name)


class TestKamikazeFSM:
    """KamikazeFSM testleri."""
    
    def test_initial_state(self):
        """Başlangıç state'i IDLE olmalı."""
        fsm = KamikazeFSM()
        assert fsm.state == KamikazeState.IDLE
    
    def test_start_transitions_to_search(self):
        """start() → SEARCH_STATION."""
        fsm = KamikazeFSM()
        fsm.start()
        assert fsm.state == KamikazeState.SEARCH_STATION
    
    def test_station_detection_flow(self):
        """Station tespit akışı: SEARCH → TRACK."""
        config = FSMConfig(min_lock_frames=3)
        fsm = KamikazeFSM(config)
        fsm.start()
        
        # 3 frame station tespit
        for _ in range(3):
            fsm.update(station_detected=True, station_lock_valid=False)
        
        assert fsm.state == KamikazeState.TRACK_STATION
    
    def test_lock_valid_triggers_qr_search(self):
        """Lock geçerli → SEARCH_QR."""
        config = FSMConfig(min_lock_frames=1)
        fsm = KamikazeFSM(config)
        fsm.start()
        
        # Station tespit (1 frame yeterli)
        fsm.update(station_detected=True, station_lock_valid=False)
        assert fsm.state == KamikazeState.TRACK_STATION
        
        # Lock geçerli
        fsm.update(station_detected=True, station_lock_valid=True)
        assert fsm.state == KamikazeState.SEARCH_QR
    
    def test_qr_detected_triggers_track(self):
        """QR tespit → TRACK_QR."""
        config = FSMConfig(min_lock_frames=1)
        fsm = KamikazeFSM(config)
        fsm.start()
        
        # Station → Lock → QR Search
        fsm.update(station_detected=True, station_lock_valid=False)
        fsm.update(station_detected=True, station_lock_valid=True)
        
        # QR tespit
        fsm.update(station_detected=True, station_lock_valid=True, qr_detected=True)
        assert fsm.state == KamikazeState.TRACK_QR
    
    def test_qr_decoded_triggers_dive(self):
        """QR decode → DIVE."""
        config = FSMConfig(min_lock_frames=1)
        fsm = KamikazeFSM(config)
        fsm.start()
        
        # Full flow to TRACK_QR
        fsm.update(station_detected=True, station_lock_valid=False)
        fsm.update(station_detected=True, station_lock_valid=True)
        fsm.update(station_detected=True, station_lock_valid=True, qr_detected=True)
        
        # QR decode
        fsm.update(
            station_detected=True, 
            station_lock_valid=True, 
            qr_detected=True,
            qr_decoded=True,
            qr_text="TEST_QR"
        )
        assert fsm.state == KamikazeState.DIVE
    
    def test_dive_to_success(self):
        """DIVE → REPORT_SUCCESS."""
        config = FSMConfig(min_lock_frames=1)
        fsm = KamikazeFSM(config)
        fsm.start()
        
        # Full flow to DIVE
        fsm.update(station_detected=True, station_lock_valid=False)
        fsm.update(station_detected=True, station_lock_valid=True)
        fsm.update(station_detected=True, station_lock_valid=True, qr_detected=True)
        fsm.update(
            station_detected=True, 
            station_lock_valid=True, 
            qr_detected=True,
            qr_decoded=True,
            qr_text="TEST_QR"
        )
        assert fsm.state == KamikazeState.DIVE
        
        # Success
        fsm.update(
            station_detected=True, 
            station_lock_valid=True, 
            qr_detected=True,
            qr_decoded=True,
            qr_text="TEST_QR"
        )
        assert fsm.state == KamikazeState.REPORT_SUCCESS
    
    def test_station_lost_returns_to_search(self):
        """Station kaybolursa SEARCH'e dön."""
        config = FSMConfig(min_lock_frames=1, station_lost_timeout=0.1)
        fsm = KamikazeFSM(config)
        fsm.start()
        
        # Station tespit
        fsm.update(station_detected=True, station_lock_valid=False)
        assert fsm.state == KamikazeState.TRACK_STATION
        
        # Station kaybol
        fsm.update(station_detected=False)
        time.sleep(0.2)  # Timeout'u bekle
        fsm.update(station_detected=False)
        
        assert fsm.state == KamikazeState.SEARCH_STATION
    
    def test_is_terminal_state(self):
        """Terminal state kontrolü."""
        fsm = KamikazeFSM()
        
        fsm.state = KamikazeState.IDLE
        assert fsm.is_terminal_state() is False
        
        fsm.state = KamikazeState.REPORT_SUCCESS
        assert fsm.is_terminal_state() is True
        
        fsm.state = KamikazeState.PASS
        assert fsm.is_terminal_state() is True
    
    def test_get_integration_output(self):
        """Integration output formatı."""
        fsm = KamikazeFSM()
        fsm.start()
        
        output = fsm.get_integration_output()
        
        assert 'state' in output
        assert 'station_locked' in output
        assert 'lock_valid' in output
        assert 'qr_decoded' in output
        assert 'qr_text' in output
        assert 'is_diving' in output
        assert 'is_complete' in output
    
    def test_reset(self):
        """FSM reset."""
        fsm = KamikazeFSM()
        fsm.start()
        fsm.update(station_detected=True)
        
        fsm.reset()
        
        assert fsm.state == KamikazeState.IDLE
        assert fsm.context.station_detected is False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
