#!/usr/bin/env python3
"""
Tests for detection module.
"""

import pytest
import numpy as np
import sys
from pathlib import Path

# Add project root
sys.path.insert(0, str(Path(__file__).parents[1]))

from goruntu_isleme.detection import (
    Detection, is_lock_valid, get_lock_area_ratio,
    CLASS_STATION, CLASS_QR_CODE, MIN_LOCK_AREA_RATIO
)


class TestIsLockValid:
    """is_lock_valid fonksiyonu testleri."""
    
    def test_valid_lock_large_bbox(self):
        """Büyük bbox: frame'in %5'inden büyük olmalı."""
        # Frame: 640x480 = 307200 px
        # %5 = 15360 px
        # bbox: 200x100 = 20000 px > 15360 → valid
        bbox = (100, 100, 200, 100)  # x, y, w, h
        frame_shape = (480, 640, 3)  # h, w, c
        
        assert is_lock_valid(bbox, frame_shape) is True
    
    def test_invalid_lock_small_bbox(self):
        """Küçük bbox: frame'in %5'inden küçük → geçersiz."""
        # bbox: 50x50 = 2500 px < 15360 → invalid
        bbox = (100, 100, 50, 50)
        frame_shape = (480, 640, 3)
        
        assert is_lock_valid(bbox, frame_shape) is False
    
    def test_exact_5_percent_boundary(self):
        """Tam %5 sınırı."""
        import math
        
        # Frame: 640x480 = 307200
        # %5 = 15360
        frame_shape = (480, 640, 3)
        frame_area = 640 * 480
        
        # Tam %5 bbox - ceil kullanarak tam sınırda veya üstünde kalmasını sağla
        target_area = frame_area * 0.05
        side = int(math.ceil(target_area ** 0.5))  # ~124 (ceil garantisi)
        
        bbox = (100, 100, side, side)
        assert is_lock_valid(bbox, frame_shape) is True
        
        # %5'in kesin altı (alan %5'e eşit değil, küçük)
        small_side = int((target_area * 0.9) ** 0.5)  # %4.5 civarı
        bbox_small = (100, 100, small_side, small_side)
        assert is_lock_valid(bbox_small, frame_shape) is False
    
    def test_zero_frame_area(self):
        """Sıfır alanlı frame → False."""
        bbox = (0, 0, 100, 100)
        frame_shape = (0, 0, 3)
        
        assert is_lock_valid(bbox, frame_shape) is False


class TestGetLockAreaRatio:
    """get_lock_area_ratio fonksiyonu testleri."""
    
    def test_ratio_calculation(self):
        """Oran hesabı doğru olmalı."""
        bbox = (0, 0, 64, 48)  # 3072 px
        frame_shape = (480, 640, 3)  # 307200 px
        
        ratio = get_lock_area_ratio(bbox, frame_shape)
        expected = 3072 / 307200  # 0.01
        
        assert abs(ratio - expected) < 0.0001
    
    def test_full_frame_bbox(self):
        """Tüm frame'i kaplayan bbox → 1.0."""
        bbox = (0, 0, 640, 480)
        frame_shape = (480, 640, 3)
        
        ratio = get_lock_area_ratio(bbox, frame_shape)
        assert abs(ratio - 1.0) < 0.0001


class TestDetectionDataclass:
    """Detection dataclass testleri."""
    
    def test_detection_creation(self):
        """Detection oluşturma."""
        det = Detection(
            class_id=CLASS_STATION,
            class_name="Station",
            confidence=0.85,
            bbox=(100, 100, 200, 200),
            center=(200, 200)
        )
        
        assert det.class_id == CLASS_STATION
        assert det.class_name == "Station"
        assert det.confidence == 0.85
        assert det.bbox == (100, 100, 200, 200)
        assert det.center == (200, 200)
        assert det.corners is None
    
    def test_detection_with_corners(self):
        """Corners ile Detection."""
        corners = np.array([[100, 100], [300, 100], [300, 300], [100, 300]])
        det = Detection(
            class_id=CLASS_QR_CODE,
            class_name="QR_Code",
            confidence=0.92,
            bbox=(100, 100, 200, 200),
            center=(200, 200),
            corners=corners
        )
        
        assert det.corners is not None
        assert det.corners.shape == (4, 2)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
