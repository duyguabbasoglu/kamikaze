#!/usr/bin/env python3
"""
Tests for scanner module.
"""

import pytest
import numpy as np
import cv2
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from goruntu_isleme.scanner import (
    order_corners, find_quad_contours, warp_perspective,
    sharpen_image, add_quiet_zone_padding, WARP_OUTPUT_SIZE
)


class TestOrderCorners:
    """order_corners fonksiyonu testleri."""
    
    def test_already_ordered(self):
        """Zaten sıralı köşeler."""
        corners = np.array([
            [0, 0],      # TL
            [100, 0],    # TR
            [100, 100],  # BR
            [0, 100]     # BL
        ])
        
        ordered = order_corners(corners)
        
        assert ordered[0].tolist() == [0, 0]     # TL
        assert ordered[1].tolist() == [100, 0]   # TR
        assert ordered[2].tolist() == [100, 100] # BR
        assert ordered[3].tolist() == [0, 100]   # BL
    
    def test_shuffled_corners(self):
        """Karışık sıralı köşeler."""
        # Karışık sıra: BR, TL, BL, TR
        corners = np.array([
            [100, 100],  # BR
            [0, 0],      # TL
            [0, 100],    # BL
            [100, 0]     # TR
        ])
        
        ordered = order_corners(corners)
        
        # Sonuç: TL, TR, BR, BL
        assert ordered[0].tolist() == [0, 0]     # TL
        assert ordered[1].tolist() == [100, 0]   # TR
        assert ordered[2].tolist() == [100, 100] # BR
        assert ordered[3].tolist() == [0, 100]   # BL
    
    def test_perspective_corners(self):
        """Perspektif bozulmuş köşeler."""
        # Trapezoid şekil
        corners = np.array([
            [30, 20],    # TL (içe kaymış)
            [170, 20],   # TR (içe kaymış)
            [200, 200],  # BR
            [0, 200]     # BL
        ])
        
        ordered = order_corners(corners)
        
        # TL: en küçük x+y toplamı
        # TR: en büyük x-y farkı
        # BR: en büyük x+y toplamı
        # BL: en küçük x-y farkı
        assert ordered[0].tolist() == [30, 20]    # TL
        assert ordered[1].tolist() == [170, 20]   # TR
        assert ordered[2].tolist() == [200, 200]  # BR
        assert ordered[3].tolist() == [0, 200]    # BL


class TestWarpPerspective:
    """warp_perspective fonksiyonu testleri."""
    
    def test_output_size(self):
        """Çıktı boyutu doğru olmalı."""
        image = np.zeros((300, 300, 3), dtype=np.uint8)
        corners = np.array([
            [50, 50],
            [250, 50],
            [250, 250],
            [50, 250]
        ], dtype=np.float32)
        
        warped = warp_perspective(image, corners)
        
        assert warped.shape[0] == WARP_OUTPUT_SIZE
        assert warped.shape[1] == WARP_OUTPUT_SIZE
    
    def test_custom_output_size(self):
        """Custom çıktı boyutu."""
        image = np.zeros((300, 300, 3), dtype=np.uint8)
        corners = np.array([
            [50, 50],
            [250, 50],
            [250, 250],
            [50, 250]
        ], dtype=np.float32)
        
        warped = warp_perspective(image, corners, output_size=200)
        
        assert warped.shape[0] == 200
        assert warped.shape[1] == 200


class TestSharpenImage:
    """sharpen_image fonksiyonu testleri."""
    
    def test_output_shape(self):
        """Çıktı boyutu aynı olmalı."""
        image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        sharpened = sharpen_image(image)
        
        assert sharpened.shape == image.shape
    
    def test_grayscale_input(self):
        """Grayscale girdi."""
        gray = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
        sharpened = sharpen_image(gray)
        
        assert sharpened.shape == gray.shape


class TestAddQuietZonePadding:
    """add_quiet_zone_padding fonksiyonu testleri."""
    
    def test_padding_size(self):
        """Padding boyutu doğru olmalı."""
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        padding = 10
        
        padded = add_quiet_zone_padding(image, padding)
        
        expected_h = 100 + 2 * padding
        expected_w = 100 + 2 * padding
        
        assert padded.shape[0] == expected_h
        assert padded.shape[1] == expected_w
    
    def test_padding_color_bgr(self):
        """Padding rengi beyaz olmalı (BGR)."""
        image = np.zeros((50, 50, 3), dtype=np.uint8)
        padded = add_quiet_zone_padding(image, padding=5)
        
        # Köşe pikseli (padding bölgesi) beyaz olmalı
        corner = padded[0, 0]
        assert corner.tolist() == [255, 255, 255]
    
    def test_padding_color_grayscale(self):
        """Padding rengi beyaz olmalı (grayscale)."""
        image = np.zeros((50, 50), dtype=np.uint8)
        padded = add_quiet_zone_padding(image, padding=5)
        
        # Köşe pikseli beyaz (255) olmalı
        assert padded[0, 0] == 255


class TestFindQuadContours:
    """find_quad_contours fonksiyonu testleri."""
    
    def test_find_single_quad(self):
        """Tek dörtgen bulma."""
        # Beyaz arka plan, siyah kare
        image = np.ones((300, 300, 3), dtype=np.uint8) * 255
        cv2.rectangle(image, (50, 50), (250, 250), (0, 0, 0), -1)
        
        quads = find_quad_contours(image, min_area=100)
        
        # En az 1 quad bulunmalı
        assert len(quads) >= 1
        
        # En büyük quad yaklaşık doğru boyutta olmalı
        largest = quads[0]  # Alan sıralı
        assert largest.corners.shape == (4, 2)
    
    def test_no_quad_found(self):
        """Dörtgen yokken boş liste."""
        # Tamamen beyaz görüntü
        image = np.ones((300, 300, 3), dtype=np.uint8) * 255
        
        quads = find_quad_contours(image, min_area=100)
        
        # Quad bulunamaz
        assert len(quads) == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
