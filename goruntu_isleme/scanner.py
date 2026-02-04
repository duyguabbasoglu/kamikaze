#!/usr/bin/env python3
"""
Teknofest SIHA - Scanner Module
Kontur tabanlı QR tarama ve perspektif düzeltme.

Bu modül YOLO ROI'si içinden QR kodunu bulmak için:
1. findContours ile kontur tespiti
2. approxPolyDP ile 4-köşeli yapı (quad) bulma
3. Köşe sıralama (TL, TR, BR, BL)
4. Perspektif düzeltme (warp)
5. QR decode

Kullanım:
    from scanner import scan_qr_with_contours
    result = scan_qr_with_contours(frame, bbox)
"""

import cv2
import numpy as np
import logging
from typing import Optional, List, Tuple
from dataclasses import dataclass

logger = logging.getLogger('siha.scanner')

# Constants
WARP_OUTPUT_SIZE = 300  # Şartname: 300x300 piksel
MIN_CONTOUR_AREA = 500
MAX_CONTOUR_AREA_RATIO = 0.9  # Frame alanının maksimum %90'ı
APPROX_POLY_EPSILON = 0.02   # Contour approximation factor


@dataclass
class QuadResult:
    """Dörtgen bulma sonucu."""
    corners: np.ndarray  # 4x2 array, sıralı köşeler (TL, TR, BR, BL)
    area: float
    confidence: float


def sharpen_image(image: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """
    cv2.filter2D ile keskinleştirme uygula.
    
    Args:
        image: Girdi görüntüsü
        strength: Keskinlik gücü (0-2, default 1.0)
        
    Returns:
        np.ndarray: Keskinleştirilmiş görüntü
    """
    # Unsharp mask kerneli
    kernel = np.array([
        [-1, -1, -1],
        [-1,  9, -1],
        [-1, -1, -1]
    ]) * strength
    
    # Kernel normalize
    kernel = kernel / kernel.sum() if kernel.sum() != 0 else kernel
    
    # Alternatif: Laplacian sharpen
    # kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    
    sharpened = cv2.filter2D(image, -1, kernel)
    
    return sharpened


def order_corners(corners: np.ndarray) -> np.ndarray:
    """
    Köşeleri TL, TR, BR, BL sırasına koy.
    
    Args:
        corners: 4x2 numpy array, sırasız köşeler
        
    Returns:
        np.ndarray: 4x2 array, sıralı (top-left, top-right, bottom-right, bottom-left)
    """
    corners = corners.reshape(4, 2).astype(np.float32)
    
    # x+y toplamına göre sırala
    # TL en küçük toplam, BR en büyük toplam
    s = corners[:, 0] + corners[:, 1]  # x + y
    tl_idx = np.argmin(s)
    br_idx = np.argmax(s)
    
    # x-y farkına göre sırala
    # TR en büyük fark (x büyük, y küçük), BL en küçük fark
    d = corners[:, 0] - corners[:, 1]  # x - y
    tr_idx = np.argmax(d)
    bl_idx = np.argmin(d)
    
    ordered = np.array([
        corners[tl_idx],
        corners[tr_idx],
        corners[br_idx],
        corners[bl_idx]
    ], dtype=np.float32)
    
    return ordered


def find_quad_contours(image: np.ndarray, 
                       min_area: int = MIN_CONTOUR_AREA) -> List[QuadResult]:
    """
    Görüntüde 4 köşeli konturları bul.
    
    Args:
        image: Girdi görüntüsü (BGR veya grayscale)
        min_area: Minimum kontur alanı
        
    Returns:
        List[QuadResult]: Bulunan dörtgenler, alana göre sıralı
    """
    # Grayscale'e çevir
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    # Preprocessing
    # 1. Blur (gürültü azaltma)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # 2. Adaptive threshold
    binary = cv2.adaptiveThreshold(
        blurred, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=11,
        C=2
    )
    
    # 3. Morphology (küçük boşlukları kapat)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    
    # Contour bul
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Frame alanı
    frame_area = image.shape[0] * image.shape[1]
    max_area = frame_area * MAX_CONTOUR_AREA_RATIO
    
    quads = []
    
    for contour in contours:
        area = cv2.contourArea(contour)
        
        # Alan filtresi
        if area < min_area or area > max_area:
            continue
        
        # Polygon approximation
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, APPROX_POLY_EPSILON * peri, True)
        
        # 4 köşeli mi?
        if len(approx) == 4:
            # Convexity check
            if cv2.isContourConvex(approx):
                corners = order_corners(approx.reshape(4, 2))
                
                # Confidence: alan ve şekil kalitesine göre
                # Daha kareye yakın = daha yüksek confidence
                rect = cv2.minAreaRect(approx)
                w, h = rect[1]
                if w > 0 and h > 0:
                    aspect_ratio = min(w, h) / max(w, h)
                else:
                    aspect_ratio = 0
                
                confidence = aspect_ratio * (area / frame_area) * 10
                confidence = min(confidence, 1.0)
                
                quads.append(QuadResult(
                    corners=corners,
                    area=area,
                    confidence=confidence
                ))
    
    # Alana göre sırala (büyükten küçüğe)
    quads.sort(key=lambda x: x.area, reverse=True)
    
    logger.debug(f"Found {len(quads)} quad contours")
    
    return quads


def warp_perspective(image: np.ndarray,
                     corners: np.ndarray,
                     output_size: int = WARP_OUTPUT_SIZE) -> np.ndarray:
    """
    4 köşe koordinatından perspektif düzeltme.
    
    Args:
        image: Girdi görüntüsü
        corners: 4x2 array, sıralı köşeler (TL, TR, BR, BL)
        output_size: Çıktı kare boyutu (default 300)
        
    Returns:
        np.ndarray: Düzeltilmiş görüntü
    """
    # Hedef köşeler (kare)
    dst = np.array([
        [0, 0],
        [output_size - 1, 0],
        [output_size - 1, output_size - 1],
        [0, output_size - 1]
    ], dtype=np.float32)
    
    # Perspektif matrisi
    src = corners.astype(np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    
    # Warp
    warped = cv2.warpPerspective(image, M, (output_size, output_size))
    
    return warped


def add_quiet_zone_padding(image: np.ndarray, padding: int = 10) -> np.ndarray:
    """
    QR çevresine beyaz padding ekle (quiet zone).
    
    pyzbar bazı QR'ları kenardan kesik olduğunda okuyamıyor.
    Bu fonksiyon quiet zone ekleyerek decode başarısını artırır.
    
    Args:
        image: QR görüntüsü
        padding: Eklenecek padding (piksel)
        
    Returns:
        np.ndarray: Padding eklenmiş görüntü
    """
    # Padding rengi: beyaz
    if len(image.shape) == 3:
        color = (255, 255, 255)
    else:
        color = 255
    
    padded = cv2.copyMakeBorder(
        image,
        padding, padding, padding, padding,
        cv2.BORDER_CONSTANT,
        value=color
    )
    
    return padded


def preprocess_for_decode(image: np.ndarray) -> List[np.ndarray]:
    """
    QR decode için çeşitli preprocessing varyantları üret.
    
    Returns:
        List[np.ndarray]: Farklı preprocessing uygulanmış görüntüler
    """
    variants = []
    
    # Orijinal
    variants.append(image)
    
    # Grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    variants.append(gray)
    
    # CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    variants.append(enhanced)
    
    # Otsu threshold
    _, otsu = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variants.append(otsu)
    
    # Inverted
    inverted = cv2.bitwise_not(otsu)
    variants.append(inverted)
    
    # Sharpened
    sharpened = sharpen_image(gray)
    variants.append(sharpened)
    
    return variants


def scan_qr_with_contours(frame: np.ndarray,
                          bbox: Optional[Tuple[int, int, int, int]] = None) -> Optional[dict]:
    """
    Kontur tabanlı QR tarama pipeline.
    
    Pipeline:
    1. ROI crop (bbox varsa)
    2. Sharpen
    3. Contour ile quad bul
    4. Warp (300x300)
    5. Quiet zone ekle
    6. Decode dene
    
    Args:
        frame: Girdi frame
        bbox: Opsiyonel ROI (x, y, w, h)
        
    Returns:
        Optional[dict]: {
            'text': str,
            'corners': np.ndarray,
            'confidence': float,
            'bbox': tuple
        } veya None
    """
    # pyzbar import (lazy)
    try:
        from pyzbar.pyzbar import decode as pyzbar_decode
        from pyzbar.pyzbar import ZBarSymbol
    except ImportError:
        logger.error("pyzbar not available!")
        return None
    
    # ROI crop
    if bbox is not None:
        x, y, w, h = bbox
        # Bounds check
        x = max(0, x)
        y = max(0, y)
        w = min(w, frame.shape[1] - x)
        h = min(h, frame.shape[0] - y)
        roi = frame[y:y+h, x:x+w]
        roi_offset = (x, y)
    else:
        roi = frame
        roi_offset = (0, 0)
    
    # Sharpen
    sharpened = sharpen_image(roi, strength=1.2)
    
    # Quad bul
    quads = find_quad_contours(sharpened)
    
    for quad in quads:
        # Warp
        warped = warp_perspective(roi, quad.corners, WARP_OUTPUT_SIZE)
        
        # Quiet zone ekle
        padded = add_quiet_zone_padding(warped)
        
        # Preprocessing varyantları
        variants = preprocess_for_decode(padded)
        
        for variant in variants:
            # Decode dene
            decoded = pyzbar_decode(variant, symbols=[ZBarSymbol.QRCODE])
            
            if decoded:
                text = decoded[0].data.decode('utf-8')
                
                # Köşeleri global koordinatlara çevir
                global_corners = quad.corners + np.array(roi_offset)
                
                # Bbox hesapla
                x_min = int(global_corners[:, 0].min())
                y_min = int(global_corners[:, 1].min())
                x_max = int(global_corners[:, 0].max())
                y_max = int(global_corners[:, 1].max())
                result_bbox = (x_min, y_min, x_max - x_min, y_max - y_min)
                
                logger.info(f"QR decoded via contour: {text}")
                
                return {
                    'text': text,
                    'corners': global_corners,
                    'confidence': quad.confidence,
                    'bbox': result_bbox
                }
    
    logger.debug("No QR decoded via contour method")
    return None


def find_qr_in_frame(frame: np.ndarray) -> Optional[dict]:
    """
    Tüm frame'de QR ara (ROI olmadan).
    
    Fallback olarak veya Station tespiti olmadığında kullanılabilir.
    
    Args:
        frame: Girdi frame
        
    Returns:
        Optional[dict]: scan_qr_with_contours ile aynı format
    """
    return scan_qr_with_contours(frame, bbox=None)


if __name__ == "__main__":
    # Test kodu
    import sys
    
    logging.basicConfig(
        level=logging.DEBUG,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    print("Testing Scanner Module...")
    print(f"WARP_OUTPUT_SIZE: {WARP_OUTPUT_SIZE}")
    
    # Test image
    test_img = np.ones((300, 300, 3), dtype=np.uint8) * 255
    
    # Fake quad çiz
    pts = np.array([[50, 50], [250, 60], [240, 240], [60, 250]], dtype=np.int32)
    cv2.polylines(test_img, [pts], True, (0, 0, 0), 2)
    
    # Sharpen test
    sharpened = sharpen_image(test_img)
    print(f"Sharpened shape: {sharpened.shape}")
    
    # Corner ordering test
    unordered = np.array([[250, 60], [50, 50], [60, 250], [240, 240]])
    ordered = order_corners(unordered)
    print(f"Ordered corners: TL={ordered[0]}, TR={ordered[1]}, BR={ordered[2]}, BL={ordered[3]}")
    
    # Quad finding test
    quads = find_quad_contours(test_img)
    print(f"Found {len(quads)} quads")
    
    if quads:
        # Warp test
        warped = warp_perspective(test_img, quads[0].corners)
        print(f"Warped shape: {warped.shape}")
        
        # Padding test
        padded = add_quiet_zone_padding(warped)
        print(f"Padded shape: {padded.shape}")
    
    print("\nScanner module loaded successfully!")
