#!/usr/bin/env python3
"""
Teknofest SIHA - Sentetik Veri Üretici
Kamikaze görevi için yapay eğitim verisi üretimi.

Özellikler:
- Perspektif warp (30°-70° dalış açısı)
- Motion blur simülasyonu
- Güneş parlaması (glare)
- Pervane gölgesi overlay
- YOLO format label çıktısı

Kullanım:
    python data_generator.py --num-samples 100 --seed 42
    python data_generator.py --config config.json
"""

import cv2
import numpy as np
import logging
import json
import argparse
import random
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import List, Tuple, Optional

# QR kod üretimi
try:
    import qrcode
    QRCODE_AVAILABLE = True
except ImportError:
    QRCODE_AVAILABLE = False
    print("WARNING: qrcode not installed. QR generation disabled.")

logger = logging.getLogger('siha.data_gen')


@dataclass
class DataGeneratorConfig:
    """Veri üretim konfigürasyonu."""
    seed: int = 42
    num_samples: int = 100
    output_size: Tuple[int, int] = (1280, 720)
    qr_size_range: Tuple[int, int] = (150, 400)  # QR boyut aralığı (piksel)
    perspective_range: Tuple[float, float] = (30.0, 70.0)  # Derece
    
    # Efekt olasılıkları
    motion_blur_prob: float = 0.3
    glare_prob: float = 0.2
    shadow_prob: float = 0.25
    noise_prob: float = 0.4
    
    # Yeni kamera efektleri (samplee.png benzeri)
    jpeg_artifact_prob: float = 0.5       # JPEG sıkıştırma artefaktı
    vignette_prob: float = 0.4            # Kenar kararması
    color_cast_prob: float = 0.3          # Renk kayması (WB)
    downscale_upscale_prob: float = 0.3   # Kalite düşüşü simülasyonu
    gamma_drift_prob: float = 0.25        # Parlaklık gradienti
    
    # Efekt parametreleri
    motion_blur_kernel_range: Tuple[int, int] = (5, 15)
    glare_intensity_range: Tuple[float, float] = (0.3, 0.7)
    noise_std_range: Tuple[float, float] = (5.0, 25.0)
    
    # Yeni efekt parametreleri
    jpeg_quality_range: Tuple[int, int] = (50, 85)        # JPEG kalite
    vignette_strength_range: Tuple[float, float] = (0.2, 0.5)
    color_cast_strength_range: Tuple[float, float] = (0.05, 0.15)
    downscale_factor_range: Tuple[float, float] = (0.3, 0.6)
    gamma_range: Tuple[float, float] = (0.8, 1.2)
    
    # Negatif örnek oranı
    negative_sample_ratio: float = 0.1  # %10 negatif örnek
    partial_qr_ratio: float = 0.05      # %5 kısmen görünen QR
    
    # Debug
    save_label_overlay: bool = False    # Label debug görselleştirmesi
    
    # Paths
    backgrounds_dir: str = "data_raw/backgrounds"
    qr_sources_dir: str = "data_raw/qr_sources"
    output_images_dir: str = "data_gen/synth_images"
    output_labels_dir: str = "data_gen/labels_yolo"
    
    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)
    
    @classmethod
    def from_json(cls, json_str: str) -> 'DataGeneratorConfig':
        data = json.loads(json_str)
        # Tuple'ları dönüştür
        tuple_keys = [
            'output_size', 'qr_size_range', 'perspective_range',
            'motion_blur_kernel_range', 'glare_intensity_range', 'noise_std_range',
            'jpeg_quality_range', 'vignette_strength_range', 'color_cast_strength_range',
            'downscale_factor_range', 'gamma_range'
        ]
        for key in tuple_keys:
            if key in data:
                data[key] = tuple(data[key])
        return cls(**data)


class SyntheticDataGenerator:
    """
    Sentetik eğitim verisi üretici.
    
    Dalış perspektifli QR kodları üretir:
    - Background üzerine QR yerleştirme
    - Perspektif dönüşüm (dalış açısı simülasyonu)
    - Çeşitli bozucu efektler
    """
    
    # YOLO class IDs
    CLASS_STATION = 0
    CLASS_QR = 1
    
    def __init__(self, config: DataGeneratorConfig):
        self.config = config
        self.rng = np.random.default_rng(config.seed)
        random.seed(config.seed)
        
        # Asset'leri yükle
        self.backgrounds = self._load_backgrounds()
        self.qr_images = self._load_or_generate_qrs()
        
        # Çıktı klasörlerini oluştur
        Path(config.output_images_dir).mkdir(parents=True, exist_ok=True)
        Path(config.output_labels_dir).mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Generator initialized: {len(self.backgrounds)} backgrounds, "
                    f"{len(self.qr_images)} QR codes")
    
    def _load_backgrounds(self) -> List[np.ndarray]:
        """Background görsellerini yükle."""
        bg_dir = Path(self.config.backgrounds_dir)
        backgrounds = []
        
        if bg_dir.exists():
            for ext in ['*.jpg', '*.jpeg', '*.png']:
                for path in bg_dir.glob(ext):
                    img = cv2.imread(str(path))
                    if img is not None:
                        backgrounds.append(img)
        
        # Yeterli background yoksa placeholder üret
        while len(backgrounds) < 50:
            color = self.rng.integers(50, 200, size=3).tolist()
            bg = np.full((720, 1280, 3), color, dtype=np.uint8)
            # Texture ekle
            noise = self.rng.integers(0, 30, size=(720, 1280, 3), dtype=np.uint8)
            bg = cv2.add(bg, noise)
            backgrounds.append(bg)
        
        return backgrounds
    
    def _load_or_generate_qrs(self) -> List[Tuple[np.ndarray, str]]:
        """QR görsellerini yükle veya üret."""
        qr_dir = Path(self.config.qr_sources_dir)
        qr_images = []
        
        # Mevcut QR'ları yükle
        if qr_dir.exists():
            for path in qr_dir.glob('*.png'):
                img = cv2.imread(str(path))
                if img is not None:
                    text = path.stem  # Dosya adını QR içeriği olarak kullan
                    qr_images.append((img, text))
        
        # QR üret (en az 20 tane)
        if QRCODE_AVAILABLE:
            while len(qr_images) < 20:
                idx = len(qr_images)
                text = f"TEKNOFEST_2026_QR_{idx:03d}"
                qr_img = self._generate_qr(text)
                qr_images.append((qr_img, text))
        
        return qr_images
    
    def _generate_qr(self, text: str, size: int = 400) -> np.ndarray:
        """QR kod üret."""
        if not QRCODE_AVAILABLE:
            # Placeholder kare
            img = np.ones((size, size, 3), dtype=np.uint8) * 255
            cv2.rectangle(img, (10, 10), (size-10, size-10), (0, 0, 0), 2)
            return img
        
        qr = qrcode.QRCode(
            version=1,
            error_correction=qrcode.constants.ERROR_CORRECT_H,
            box_size=10,
            border=4,
        )
        qr.add_data(text)
        qr.make(fit=True)
        
        img = qr.make_image(fill_color="black", back_color="white")
        img = np.array(img.convert('RGB'))
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        
        # Boyut ayarla
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
        
        return img
    
    def apply_perspective_warp(self, 
                               image: np.ndarray,
                               angle_deg: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Perspektif dönüşümü uygula.
        
        Args:
            image: Girdi görüntüsü
            angle_deg: Dalış açısı (derece, 30-70)
            
        Returns:
            Tuple[np.ndarray, np.ndarray]: (warped image, corner points)
        """
        h, w = image.shape[:2]
        
        # Açıyı radyana çevir
        angle_rad = np.radians(angle_deg)
        
        # Perspektif bozulma hesapla
        # Dalış açısına göre üst kenar daralır
        shrink = np.cos(angle_rad) * 0.3 + 0.1
        offset_x = int(w * shrink / 2)
        offset_y = int(h * 0.1)
        
        # Kaynak köşeler
        src = np.array([
            [0, 0],
            [w, 0],
            [w, h],
            [0, h]
        ], dtype=np.float32)
        
        # Hedef köşeler (perspektif bozulmuş)
        dst = np.array([
            [offset_x, offset_y],
            [w - offset_x, offset_y],
            [w - offset_x//2, h - offset_y//2],
            [offset_x//2, h - offset_y//2]
        ], dtype=np.float32)
        
        # Random rotation ekle
        rotation = self.rng.uniform(-15, 15)
        center = (w // 2, h // 2)
        rot_matrix = cv2.getRotationMatrix2D(center, rotation, 1.0)
        dst = cv2.transform(dst.reshape(1, -1, 2), rot_matrix).reshape(-1, 2)
        
        # Perspektif matrisi
        M = cv2.getPerspectiveTransform(src, dst)
        
        # Warp uygula
        warped = cv2.warpPerspective(image, M, (w, h), 
                                      borderMode=cv2.BORDER_CONSTANT,
                                      borderValue=(0, 0, 0))
        
        return warped, dst
    
    def add_motion_blur(self, 
                        image: np.ndarray,
                        kernel_size: Optional[int] = None,
                        angle: Optional[float] = None) -> np.ndarray:
        """Motion blur efekti uygula."""
        if kernel_size is None:
            kernel_size = self.rng.integers(*self.config.motion_blur_kernel_range)
        if angle is None:
            angle = self.rng.uniform(0, 180)
        
        # Kernel oluştur
        kernel = np.zeros((kernel_size, kernel_size))
        kernel[kernel_size // 2, :] = 1.0 / kernel_size
        
        # Döndür
        center = (kernel_size // 2, kernel_size // 2)
        rot_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        kernel = cv2.warpAffine(kernel, rot_matrix, (kernel_size, kernel_size))
        kernel = kernel / kernel.sum()
        
        return cv2.filter2D(image, -1, kernel)
    
    def add_glare(self, 
                  image: np.ndarray,
                  intensity: Optional[float] = None,
                  position: Optional[Tuple[int, int]] = None) -> np.ndarray:
        """Güneş parlaması efekti ekle."""
        if intensity is None:
            intensity = self.rng.uniform(*self.config.glare_intensity_range)
        
        h, w = image.shape[:2]
        
        if position is None:
            position = (self.rng.integers(w//4, 3*w//4),
                       self.rng.integers(h//4, 3*h//4))
        
        # Gradient mask oluştur
        y, x = np.ogrid[:h, :w]
        dist = np.sqrt((x - position[0])**2 + (y - position[1])**2)
        radius = min(h, w) * self.rng.uniform(0.2, 0.5)
        mask = np.clip(1 - dist / radius, 0, 1)
        mask = (mask ** 2 * intensity * 255).astype(np.uint8)
        
        # 3 kanala genişlet
        mask = np.stack([mask] * 3, axis=-1)
        
        # Uygula
        result = cv2.add(image, mask)
        
        return result
    
    def add_propeller_shadow(self, image: np.ndarray) -> np.ndarray:
        """Pervane gölgesi overlay ekle."""
        h, w = image.shape[:2]
        
        # Yarı-saydam overlay
        overlay = image.copy()
        
        # Pervane kanat gölgeleri (radyal çizgiler)
        center = (w // 2 + self.rng.integers(-100, 100),
                 h // 4 + self.rng.integers(-50, 50))
        
        num_blades = self.rng.integers(2, 5)
        blade_angle = self.rng.uniform(0, 360)
        
        for i in range(num_blades):
            angle = blade_angle + (360 / num_blades) * i
            angle_rad = np.radians(angle)
            
            length = min(h, w) * self.rng.uniform(0.3, 0.6)
            end_x = int(center[0] + length * np.cos(angle_rad))
            end_y = int(center[1] + length * np.sin(angle_rad))
            
            cv2.line(overlay, center, (end_x, end_y), 
                    (0, 0, 0), thickness=self.rng.integers(10, 30))
        
        # Blend
        alpha = self.rng.uniform(0.1, 0.3)
        result = cv2.addWeighted(image, 1 - alpha, overlay, alpha, 0)
        
        return result
    
    def add_noise(self, image: np.ndarray) -> np.ndarray:
        """Gaussian gürültü ekle."""
        std = self.rng.uniform(*self.config.noise_std_range)
        noise = self.rng.normal(0, std, image.shape).astype(np.int16)
        noisy = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        return noisy
    
    # ============================================
    # Yeni Kamera Artifact Efektleri
    # ============================================
    
    def add_jpeg_artifact(self, image: np.ndarray) -> np.ndarray:
        """
        JPEG sıkıştırma artefaktı ekle.
        encode -> decode ile gerçek JPEG bozulması simüle edilir.
        """
        quality = self.rng.integers(*self.config.jpeg_quality_range)
        encode_params = [cv2.IMWRITE_JPEG_QUALITY, quality]
        _, encoded = cv2.imencode('.jpg', image, encode_params)
        decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        return decoded
    
    def add_vignette(self, image: np.ndarray) -> np.ndarray:
        """
        Vignette efekti ekle (kenarlarda kararma).
        Dronelar ve geniş açı kameralarda sık görülür.
        """
        h, w = image.shape[:2]
        strength = self.rng.uniform(*self.config.vignette_strength_range)
        
        # Gaussian mask oluştur
        X = np.arange(0, w)
        Y = np.arange(0, h)
        X, Y = np.meshgrid(X, Y)
        
        cx, cy = w // 2, h // 2
        sigma_x = w * 0.5
        sigma_y = h * 0.5
        
        # Gaussian dağılım
        mask = np.exp(-((X - cx)**2 / (2 * sigma_x**2) + (Y - cy)**2 / (2 * sigma_y**2)))
        
        # Strength ayarla (1 = kararmama, 0 = tam siyah kenar)
        mask = mask * strength + (1 - strength)
        mask = np.clip(mask, 0, 1)
        
        # 3 kanala genişlet
        mask = np.stack([mask] * 3, axis=-1)
        
        # Uygula
        result = (image.astype(np.float32) * mask).astype(np.uint8)
        return result
    
    def add_color_cast(self, image: np.ndarray) -> np.ndarray:
        """
        Renk kayması (White Balance hatası) ekle.
        Yeşil ağırlık veya mavi/sarı kayma simüle edilir.
        """
        strength = self.rng.uniform(*self.config.color_cast_strength_range)
        
        # HSV'ye çevir
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
        
        # Hue shift (renk kayması)
        hue_shift = self.rng.uniform(-20, 20)
        hsv[:, :, 0] = (hsv[:, :, 0] + hue_shift) % 180
        
        # Saturation adjustment
        sat_factor = self.rng.uniform(0.9, 1.1)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * sat_factor, 0, 255)
        
        # Value (brightness) slight drift
        val_shift = self.rng.uniform(-10, 10)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] + val_shift, 0, 255)
        
        result = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        return result
    
    def add_downscale_upscale(self, image: np.ndarray) -> np.ndarray:
        """
        Downscale sonra upscale ile kalite düşüşü simüle et.
        Telemetri videosu veya düşük bant genişliği simülasyonu.
        """
        h, w = image.shape[:2]
        factor = self.rng.uniform(*self.config.downscale_factor_range)
        
        # Küçült
        small_h = int(h * factor)
        small_w = int(w * factor)
        small = cv2.resize(image, (small_w, small_h), interpolation=cv2.INTER_AREA)
        
        # Tekrar büyüt (kalite kaybı)
        result = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        return result
    
    def add_gamma_drift(self, image: np.ndarray) -> np.ndarray:
        """
        Gamma/exposure drift ekle.
        Güneş açısına göre parlaklık değişimi simüle edilir.
        """
        gamma = self.rng.uniform(*self.config.gamma_range)
        
        # Gamma düzeltme
        inv_gamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255 
                          for i in np.arange(0, 256)]).astype(np.uint8)
        
        result = cv2.LUT(image, table)
        return result
    
    def add_sensor_noise(self, image: np.ndarray) -> np.ndarray:
        """
        Sensör noise (Poisson + Gaussian kombinasyonu).
        Daha gerçekçi ISO noise simülasyonu.
        """
        # Poisson noise (shot noise)
        vals = len(np.unique(image))
        vals = 2 ** np.ceil(np.log2(vals))
        noisy = np.random.poisson(image * vals) / float(vals)
        noisy = np.clip(noisy, 0, 255).astype(np.uint8)
        
        # Hafif Gaussian üzerine ekle
        std = self.rng.uniform(2, 8)
        gaussian = self.rng.normal(0, std, image.shape)
        result = np.clip(noisy.astype(np.float32) + gaussian, 0, 255).astype(np.uint8)
        
        return result
    
    def generate_sample(self, 
                        background: np.ndarray,
                        qr_data: Tuple[np.ndarray, str],
                        angle_deg: float) -> Tuple[np.ndarray, dict]:
        """
        Tek bir sentetik örnek üret.
        
        Returns:
            Tuple[np.ndarray, dict]: (image, label_data)
        """
        qr_img, qr_text = qr_data
        out_h, out_w = self.config.output_size[::-1]  # (width, height) -> (height, width)
        
        # Background'u yeniden boyutlandır
        bg = cv2.resize(background, (out_w, out_h))
        
        # QR boyutu
        qr_size = self.rng.integers(*self.config.qr_size_range)
        qr_resized = cv2.resize(qr_img, (qr_size, qr_size))
        
        # Perspektif uygula
        qr_warped, corners = self.apply_perspective_warp(qr_resized, angle_deg)
        
        # QR'ı background üzerine yerleştir
        margin = 100
        x_offset = self.rng.integers(margin, out_w - qr_size - margin)
        y_offset = self.rng.integers(margin, out_h - qr_size - margin)
        
        # Alpha blending için mask
        gray = cv2.cvtColor(qr_warped, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
        
        # ROI
        roi = bg[y_offset:y_offset+qr_size, x_offset:x_offset+qr_size]
        
        # QR'ı yerleştir
        qr_fg = cv2.bitwise_and(qr_warped, qr_warped, mask=mask)
        bg_part = cv2.bitwise_and(roi, roi, mask=cv2.bitwise_not(mask))
        combined = cv2.add(qr_fg, bg_part)
        bg[y_offset:y_offset+qr_size, x_offset:x_offset+qr_size] = combined
        
        # Efektler uygula
        result = bg.copy()
        
        # Eski efektler
        if self.rng.random() < self.config.motion_blur_prob:
            result = self.add_motion_blur(result)
        
        if self.rng.random() < self.config.glare_prob:
            result = self.add_glare(result)
        
        if self.rng.random() < self.config.shadow_prob:
            result = self.add_propeller_shadow(result)
        
        if self.rng.random() < self.config.noise_prob:
            result = self.add_noise(result)
        
        # Yeni kamera artifact efektleri (samplee.png benzeri)
        if self.rng.random() < self.config.vignette_prob:
            result = self.add_vignette(result)
        
        if self.rng.random() < self.config.color_cast_prob:
            result = self.add_color_cast(result)
        
        if self.rng.random() < self.config.gamma_drift_prob:
            result = self.add_gamma_drift(result)
        
        if self.rng.random() < self.config.downscale_upscale_prob:
            result = self.add_downscale_upscale(result)
        
        # JPEG artifact en son (diğer efektler üzerine eklenir)
        if self.rng.random() < self.config.jpeg_artifact_prob:
            result = self.add_jpeg_artifact(result)
        
        # Adjusted corners for final position
        adjusted_corners = corners + np.array([x_offset, y_offset])
        
        # YOLO format bbox (normalized)
        x_min = adjusted_corners[:, 0].min()
        x_max = adjusted_corners[:, 0].max()
        y_min = adjusted_corners[:, 1].min()
        y_max = adjusted_corners[:, 1].max()
        
        cx = (x_min + x_max) / 2 / out_w
        cy = (y_min + y_max) / 2 / out_h
        bw = (x_max - x_min) / out_w
        bh = (y_max - y_min) / out_h
        
        label_data = {
            'class_id': self.CLASS_QR,
            'cx': cx,
            'cy': cy,
            'width': bw,
            'height': bh,
            'qr_text': qr_text,
            'angle_deg': angle_deg,
            'corners': adjusted_corners.tolist()
        }
        
        return result, label_data
    
    def generate_dataset(self) -> dict:
        """
        Tam veri seti üret.
        
        Returns:
            dict: Üretim istatistikleri
        """
        stats = {
            'total_samples': 0,
            'success': 0,
            'failed': 0,
            'qr_texts': []
        }
        
        logger.info(f"Generating {self.config.num_samples} samples...")
        
        for i in range(self.config.num_samples):
            try:
                # Random seçimler
                bg = self.backgrounds[self.rng.integers(len(self.backgrounds))]
                qr_data = self.qr_images[self.rng.integers(len(self.qr_images))]
                angle = self.rng.uniform(*self.config.perspective_range)
                
                # Üret
                image, label = self.generate_sample(bg, qr_data, angle)
                
                # Kaydet
                img_path = Path(self.config.output_images_dir) / f"synth_{i:05d}.jpg"
                label_path = Path(self.config.output_labels_dir) / f"synth_{i:05d}.txt"
                
                cv2.imwrite(str(img_path), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
                
                # YOLO format label
                with open(label_path, 'w') as f:
                    f.write(f"{label['class_id']} {label['cx']:.6f} {label['cy']:.6f} "
                           f"{label['width']:.6f} {label['height']:.6f}\n")
                
                stats['success'] += 1
                stats['qr_texts'].append(label['qr_text'])
                
                if (i + 1) % 10 == 0:
                    logger.info(f"Progress: {i + 1}/{self.config.num_samples}")
                    
            except Exception as e:
                logger.error(f"Failed to generate sample {i}: {e}")
                stats['failed'] += 1
        
        stats['total_samples'] = self.config.num_samples
        stats['unique_qr_texts'] = len(set(stats['qr_texts']))
        
        # Config kaydet
        config_path = Path(self.config.output_images_dir).parent / "generator_config.json"
        with open(config_path, 'w') as f:
            f.write(self.config.to_json())
        
        logger.info(f"Dataset generation complete: {stats['success']}/{stats['total_samples']} successful")
        
        return stats


def main():
    parser = argparse.ArgumentParser(description="Synthetic Data Generator for Kamikaze QR Detection")
    
    parser.add_argument("--num-samples", type=int, default=100,
                        help="Number of samples to generate")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")
    parser.add_argument("--config", type=str, default=None,
                        help="Path to config JSON file")
    parser.add_argument("--output-dir", type=str, default="data_gen",
                        help="Base output directory")
    
    args = parser.parse_args()
    
    # Logging setup
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Config
    if args.config:
        with open(args.config) as f:
            config = DataGeneratorConfig.from_json(f.read())
    else:
        config = DataGeneratorConfig(
            seed=args.seed,
            num_samples=args.num_samples,
            output_images_dir=f"{args.output_dir}/synth_images",
            output_labels_dir=f"{args.output_dir}/labels_yolo"
        )
    
    # Generate
    generator = SyntheticDataGenerator(config)
    stats = generator.generate_dataset()
    
    print("\n" + "=" * 50)
    print("GENERATION COMPLETE")
    print("=" * 50)
    print(f"Total samples: {stats['total_samples']}")
    print(f"Successful: {stats['success']}")
    print(f"Failed: {stats['failed']}")
    print(f"Unique QR texts: {stats['unique_qr_texts']}")
    print("=" * 50)


if __name__ == "__main__":
    main()
