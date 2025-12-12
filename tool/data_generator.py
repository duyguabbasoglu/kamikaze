# Teknofest SIHA Kamikaze - Synthetic Data Generator
# Augmentasyon ve veri üretimi

import cv2
import numpy as np
import os
import logging
import random
from pathlib import Path
from typing import Tuple, List, Optional
from dataclasses import dataclass
import json

logger = logging.getLogger('kamikaze.data_gen')


@dataclass
class BBoxLabel:
    """YOLO format bbox etiketi."""
    class_id: int
    x_center: float  # Normalize (0-1)
    y_center: float  # Normalize (0-1)
    width: float     # Normalize (0-1)
    height: float    # Normalize (0-1)
    
    def to_yolo_line(self) -> str:
        """YOLO format satırına çevir."""
        return f"{self.class_id} {self.x_center:.6f} {self.y_center:.6f} {self.width:.6f} {self.height:.6f}"


class SyntheticDataGenerator:
    """
    Sentetik veri üretici.
    
    QR görüntülerini background'lara yapıştırarak
    augmente edilmiş eğitim verisi üretir.
    
    Augmentasyonlar:
        - Random scale
        - Random rotation
        - Random perspective warp (45° açı simülasyonu)
        - Gaussian/motion blur
        - Brightness/contrast
    """
    
    def __init__(self,
                 backgrounds_dir: str,
                 qr_sources_dir: str,
                 output_dir: str,
                 labels_dir: str):
        """
        Generator'ı başlat.
        
        Args:
            backgrounds_dir: Background görüntüleri klasörü
            qr_sources_dir: QR kaynak görüntüleri klasörü
            output_dir: Çıktı görüntüleri klasörü
            labels_dir: YOLO etiket dosyaları klasörü
        """
        self.backgrounds_dir = Path(backgrounds_dir)
        self.qr_sources_dir = Path(qr_sources_dir)
        self.output_dir = Path(output_dir)
        self.labels_dir = Path(labels_dir)
        
        # Klasörleri oluştur
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.labels_dir.mkdir(parents=True, exist_ok=True)
        
        # Dosyaları yükle
        self.backgrounds = self._load_images(self.backgrounds_dir)
        self.qr_sources = self._load_images(self.qr_sources_dir)
        
        logger.info(f"Loaded {len(self.backgrounds)} backgrounds, {len(self.qr_sources)} QR sources")
    
    def _load_images(self, directory: Path) -> List[Path]:
        """Klasördeki tüm görüntü dosyalarını listele."""
        extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
        images = []
        
        if directory.exists():
            for ext in extensions:
                images.extend(directory.glob(f'*{ext}'))
                images.extend(directory.glob(f'*{ext.upper()}'))
        
        return images
    
    def random_perspective_warp(self, 
                                image: np.ndarray,
                                max_warp: float = 0.3) -> Tuple[np.ndarray, np.ndarray]:
        """
        Random perspektif warp uygula (45° açı simülasyonu).
        
        Args:
            image: Girdi görüntüsü
            max_warp: Maksimum warp miktarı (0-1)
            
        Returns:
            Tuple[np.ndarray, np.ndarray]: (warped image, 4 köşe koordinatları)
        """
        h, w = image.shape[:2]
        
        # Orijinal köşeler
        src_pts = np.float32([
            [0, 0],
            [w, 0],
            [w, h],
            [0, h]
        ])
        
        # Random warp için offset
        def rand_offset():
            return random.uniform(-max_warp, max_warp)
        
        dst_pts = np.float32([
            [w * rand_offset(), h * rand_offset()],
            [w * (1 + rand_offset()), h * rand_offset()],
            [w * (1 + rand_offset()), h * (1 + rand_offset())],
            [w * rand_offset(), h * (1 + rand_offset())]
        ])
        
        # Perspektif matrisi
        M = cv2.getPerspectiveTransform(src_pts, dst_pts)
        
        # Warp uygula
        warped = cv2.warpPerspective(image, M, (w, h), 
                                      borderMode=cv2.BORDER_CONSTANT,
                                      borderValue=(0, 0, 0, 0))
        
        return warped, dst_pts
    
    def apply_blur(self, 
                   image: np.ndarray,
                   blur_type: str = 'random') -> np.ndarray:
        """
        Blur uygula.
        
        Args:
            image: Girdi görüntüsü
            blur_type: 'gaussian', 'motion', veya 'random'
            
        Returns:
            np.ndarray: Blurlanmış görüntü
        """
        if blur_type == 'random':
            blur_type = random.choice(['gaussian', 'motion', 'none'])
        
        if blur_type == 'gaussian':
            kernel_size = random.choice([3, 5, 7])
            return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
        
        elif blur_type == 'motion':
            # Motion blur kernel
            kernel_size = random.randint(5, 15)
            kernel = np.zeros((kernel_size, kernel_size))
            kernel[kernel_size // 2, :] = np.ones(kernel_size)
            kernel /= kernel_size
            
            # Random açıda döndür
            angle = random.uniform(0, 360)
            M = cv2.getRotationMatrix2D((kernel_size / 2, kernel_size / 2), angle, 1)
            kernel = cv2.warpAffine(kernel, M, (kernel_size, kernel_size))
            kernel /= kernel.sum()
            
            return cv2.filter2D(image, -1, kernel)
        
        return image
    
    def apply_brightness_contrast(self,
                                    image: np.ndarray,
                                    alpha_range: Tuple[float, float] = (0.7, 1.3),
                                    beta_range: Tuple[int, int] = (-30, 30)) -> np.ndarray:
        """
        Brightness ve contrast değiştir.
        
        Args:
            image: Girdi görüntüsü
            alpha_range: Contrast range
            beta_range: Brightness range
            
        Returns:
            np.ndarray: Düzenlenmiş görüntü
        """
        alpha = random.uniform(*alpha_range)
        beta = random.randint(*beta_range)
        
        adjusted = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
        return adjusted
    
    def composite_qr_on_background(self,
                                    background: np.ndarray,
                                    qr_image: np.ndarray,
                                    scale_range: Tuple[float, float] = (0.1, 0.4),
                                    apply_augment: bool = True) -> Tuple[np.ndarray, BBoxLabel]:
        """
        QR'ı background üzerine yapıştır.
        
        Args:
            background: Background görüntüsü
            qr_image: QR görüntüsü
            scale_range: QR boyut oranı (background'a göre)
            apply_augment: Augmentasyon uygula
            
        Returns:
            Tuple[np.ndarray, BBoxLabel]: (final görüntü, bbox etiketi)
        """
        bg_h, bg_w = background.shape[:2]
        qr_h, qr_w = qr_image.shape[:2]
        
        # Random scale
        scale = random.uniform(*scale_range)
        target_size = int(min(bg_w, bg_h) * scale)
        
        # QR'ı yeniden boyutlandır
        qr_resized = cv2.resize(qr_image, (target_size, target_size))
        
        # Random rotation
        if apply_augment:
            angle = random.uniform(-15, 15)
            M = cv2.getRotationMatrix2D((target_size / 2, target_size / 2), angle, 1)
            qr_resized = cv2.warpAffine(qr_resized, M, (target_size, target_size),
                                        borderMode=cv2.BORDER_CONSTANT,
                                        borderValue=(255, 255, 255))
        
        # Perspective warp
        if apply_augment and random.random() > 0.3:
            qr_resized, _ = self.random_perspective_warp(qr_resized, max_warp=0.2)
        
        # Random pozisyon
        max_x = bg_w - target_size
        max_y = bg_h - target_size
        
        if max_x <= 0 or max_y <= 0:
            # QR çok büyük, ortaya yerleştir
            x = max(0, (bg_w - target_size) // 2)
            y = max(0, (bg_h - target_size) // 2)
        else:
            x = random.randint(0, max_x)
            y = random.randint(0, max_y)
        
        # Yapıştır
        result = background.copy()
        
        # QR bölgesini al (türe göre)
        if len(qr_resized.shape) == 2:
            # Grayscale
            qr_rgb = cv2.cvtColor(qr_resized, cv2.COLOR_GRAY2BGR)
        else:
            qr_rgb = qr_resized
        
        # Boyut düzeltme
        paste_h = min(target_size, bg_h - y)
        paste_w = min(target_size, bg_w - x)
        
        result[y:y+paste_h, x:x+paste_w] = qr_rgb[:paste_h, :paste_w]
        
        # Blur uygula
        if apply_augment and random.random() > 0.5:
            result = self.apply_blur(result)
        
        # Brightness/contrast
        if apply_augment and random.random() > 0.5:
            result = self.apply_brightness_contrast(result)
        
        # YOLO format bbox
        x_center = (x + target_size / 2) / bg_w
        y_center = (y + target_size / 2) / bg_h
        width = target_size / bg_w
        height = target_size / bg_h
        
        label = BBoxLabel(
            class_id=1,  # QR_Code class
            x_center=x_center,
            y_center=y_center,
            width=width,
            height=height
        )
        
        return result, label
    
    def generate_samples(self,
                         num_samples: int,
                         output_size: Tuple[int, int] = (640, 640),
                         prefix: str = "synth") -> int:
        """
        Sentetik örnek üret.
        
        Args:
            num_samples: Üretilecek örnek sayısı
            output_size: Çıktı boyutu
            prefix: Dosya adı öneki
            
        Returns:
            int: Başarıyla üretilen örnek sayısı
        """
        if not self.backgrounds or not self.qr_sources:
            logger.error("No backgrounds or QR sources found!")
            return 0
        
        generated = 0
        
        for i in range(num_samples):
            try:
                # Random background ve QR seç
                bg_path = random.choice(self.backgrounds)
                qr_path = random.choice(self.qr_sources)
                
                # Görüntüleri yükle
                background = cv2.imread(str(bg_path))
                qr_image = cv2.imread(str(qr_path))
                
                if background is None or qr_image is None:
                    continue
                
                # Background'u resize
                background = cv2.resize(background, output_size)
                
                # Composite
                result, label = self.composite_qr_on_background(
                    background, qr_image
                )
                
                # Dosya adı
                filename = f"{prefix}_{i:05d}"
                
                # Görüntüyü kaydet
                img_path = self.output_dir / f"{filename}.jpg"
                cv2.imwrite(str(img_path), result)
                
                # Etiketi kaydet
                label_path = self.labels_dir / f"{filename}.txt"
                with open(label_path, 'w') as f:
                    f.write(label.to_yolo_line())
                
                generated += 1
                
                if (i + 1) % 100 == 0:
                    logger.info(f"Generated {i + 1}/{num_samples} samples")
                    
            except Exception as e:
                logger.warning(f"Failed to generate sample {i}: {e}")
                continue
        
        logger.info(f"Generated {generated}/{num_samples} samples successfully")
        return generated
    
    def generate_from_video(self,
                            video_path: str,
                            output_prefix: str = "video",
                            frame_skip: int = 5,
                            max_frames: int = 500) -> int:
        """
        Video'dan frame çıkar (maket videolarından veri üretmek için).
        
        Args:
            video_path: Video dosyası yolu
            output_prefix: Dosya adı öneki
            frame_skip: Kaç frame'de bir al
            max_frames: Maksimum frame sayısı
            
        Returns:
            int: Çıkarılan frame sayısı
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            logger.error(f"Cannot open video: {video_path}")
            return 0
        
        frame_count = 0
        saved_count = 0
        
        while saved_count < max_frames:
            ret, frame = cap.read()
            
            if not ret:
                break
            
            if frame_count % frame_skip == 0:
                filename = f"{output_prefix}_{saved_count:05d}.jpg"
                output_path = self.output_dir / filename
                cv2.imwrite(str(output_path), frame)
                saved_count += 1
            
            frame_count += 1
        
        cap.release()
        
        logger.info(f"Extracted {saved_count} frames from video")
        return saved_count


def create_sample_qr(output_path: str, content: str = "TEST_QR_CODE") -> bool:
    """
    Test için örnek QR oluştur.
    
    Args:
        output_path: Çıktı dosya yolu
        content: QR içeriği
        
    Returns:
        bool: Başarı durumu
    """
    try:
        import qrcode
        
        qr = qrcode.QRCode(version=1, box_size=10, border=5)
        qr.add_data(content)
        qr.make(fit=True)
        
        img = qr.make_image(fill_color="black", back_color="white")
        img.save(output_path)
        
        logger.info(f"Created sample QR: {output_path}")
        return True
        
    except ImportError:
        logger.warning("qrcode library not installed. Creating placeholder.")
        
        # Placeholder QR benzeri görüntü oluştur
        img = np.ones((300, 300), dtype=np.uint8) * 255
        
        # Basit pattern
        for i in range(0, 300, 30):
            cv2.rectangle(img, (i, 0), (i+15, 300), 0, -1)
        for i in range(0, 300, 30):
            cv2.rectangle(img, (0, i), (300, i+15), 0, -1)
        
        cv2.imwrite(output_path, img)
        return True


def create_sample_background(output_path: str, 
                              color: str = "grass") -> bool:
    """
    Test için örnek background oluştur.
    
    Args:
        output_path: Çıktı dosya yolu
        color: Renk tipi ('grass', 'dirt', 'asphalt')
        
    Returns:
        bool: Başarı durumu
    """
    colors = {
        'grass': (34, 139, 34),   # Yeşil
        'dirt': (101, 67, 33),    # Kahverengi
        'asphalt': (70, 70, 70),  # Gri
    }
    
    base_color = colors.get(color, (100, 100, 100))
    
    # Noise ile texture oluştur
    img = np.zeros((640, 640, 3), dtype=np.uint8)
    img[:] = base_color
    
    # Random noise ekle
    noise = np.random.randint(-20, 20, (640, 640, 3), dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    
    cv2.imwrite(output_path, img)
    logger.info(f"Created sample background: {output_path}")
    return True


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Synthetic Data Generator")
    parser.add_argument("--num_images", type=int, default=100, help="Number of images to generate")
    parser.add_argument("--output_dir", type=str, default="../data_gen/synth_images", help="Output directory")
    parser.add_argument("--labels_dir", type=str, default="../data_gen/labels_yolo", help="Labels directory")
    parser.add_argument("--backgrounds_dir", type=str, default="../data_raw/backgrounds", help="Backgrounds directory")
    parser.add_argument("--qr_sources_dir", type=str, default="../data_raw/qr_sources", help="QR sources directory")
    parser.add_argument("--create_samples", action="store_true", help="Create sample backgrounds and QRs for testing")
    
    args = parser.parse_args()
    
    # Klasörleri oluştur
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    Path(args.labels_dir).mkdir(parents=True, exist_ok=True)
    Path(args.backgrounds_dir).mkdir(parents=True, exist_ok=True)
    Path(args.qr_sources_dir).mkdir(parents=True, exist_ok=True)
    
    # Test örnekleri oluştur
    if args.create_samples:
        print("Creating sample backgrounds and QR codes...")
        create_sample_background(f"{args.backgrounds_dir}/grass_sample.jpg", "grass")
        create_sample_background(f"{args.backgrounds_dir}/dirt_sample.jpg", "dirt")
        create_sample_background(f"{args.backgrounds_dir}/asphalt_sample.jpg", "asphalt")
        create_sample_qr(f"{args.qr_sources_dir}/test_qr.png")
    
    # Generator oluştur
    generator = SyntheticDataGenerator(
        backgrounds_dir=args.backgrounds_dir,
        qr_sources_dir=args.qr_sources_dir,
        output_dir=args.output_dir,
        labels_dir=args.labels_dir
    )
    
    # Örnekleri üret
    if generator.backgrounds and generator.qr_sources:
        generated = generator.generate_samples(args.num_images)
        print(f"Generated {generated} synthetic images")
    else:
        print("No source images found. Run with --create_samples first.")
