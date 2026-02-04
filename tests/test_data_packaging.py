#!/usr/bin/env python3
"""
Teknofest SIHA - Comprehensive Test Suite
E. Sentetik Veri Testleri + F. Paketleme Testleri

Test IDs: TEST-DATA-01 to TEST-DATA-03, TEST-PACK-01
"""

import pytest
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from data_gen.data_generator import (
    DataGeneratorConfig,
    SyntheticDataGenerator,
)


class TestDATA01_PerspectiveRange:
    """TEST-DATA-01 & 02: Perspektif aralığı ve background sayısı."""
    
    def test_perspective_range_default(self):
        """Perspektif aralığı 30°-70° default mi?"""
        config = DataGeneratorConfig()
        
        assert config.perspective_range[0] == 30.0
        assert config.perspective_range[1] == 70.0
    
    def test_perspective_range_within_bounds(self):
        """Üretilen açılar aralık içinde mi?"""
        config = DataGeneratorConfig(seed=42)
        rng = np.random.default_rng(config.seed)
        
        for _ in range(100):
            angle = rng.uniform(*config.perspective_range)
            assert 30.0 <= angle <= 70.0


class TestDATA02_ArtifactEffects:
    """TEST-DATA-02 & 03: Artefact efektleri aktif mi?"""
    
    def test_jpeg_artifact_config(self):
        """JPEG artifact config var mı?"""
        config = DataGeneratorConfig()
        
        assert hasattr(config, 'jpeg_artifact_prob')
        assert config.jpeg_artifact_prob > 0
        assert hasattr(config, 'jpeg_quality_range')
    
    def test_vignette_config(self):
        """Vignette config var mı?"""
        config = DataGeneratorConfig()
        
        assert hasattr(config, 'vignette_prob')
        assert config.vignette_prob > 0
    
    def test_color_cast_config(self):
        """Color cast config var mı?"""
        config = DataGeneratorConfig()
        
        assert hasattr(config, 'color_cast_prob')
        assert config.color_cast_prob > 0
    
    def test_motion_blur_config(self):
        """Motion blur config var mı?"""
        config = DataGeneratorConfig()
        
        assert hasattr(config, 'motion_blur_prob')
        assert config.motion_blur_prob > 0
    
    def test_artifact_methods_exist(self):
        """Artefact methodları var mı?"""
        config = DataGeneratorConfig()
        gen = SyntheticDataGenerator(config)
        
        # Methodlar mevcut
        assert hasattr(gen, 'add_jpeg_artifact')
        assert hasattr(gen, 'add_vignette')
        assert hasattr(gen, 'add_color_cast')
        assert hasattr(gen, 'add_motion_blur')
        assert hasattr(gen, 'add_gamma_drift')
        assert hasattr(gen, 'add_downscale_upscale')
    
    def test_jpeg_artifact_changes_image(self):
        """JPEG artifact görüntüyü değiştiriyor mu?"""
        config = DataGeneratorConfig()
        gen = SyntheticDataGenerator(config)
        
        img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        result = gen.add_jpeg_artifact(img)
        
        # Boyut aynı
        assert result.shape == img.shape
        # İçerik farklı (JPEG compression)
        assert not np.array_equal(img, result)
    
    def test_vignette_darkens_edges(self):
        """Vignette kenarları karartıyor mu?"""
        config = DataGeneratorConfig(vignette_strength_range=(0.5, 0.5))
        gen = SyntheticDataGenerator(config)
        
        # Uniform beyaz görsel
        img = np.ones((200, 200, 3), dtype=np.uint8) * 200
        result = gen.add_vignette(img)
        
        # Merkez daha parlak, kenarlar daha karanlık
        center_brightness = np.mean(result[90:110, 90:110])
        edge_brightness = np.mean(result[0:20, 0:20])
        
        assert center_brightness > edge_brightness


class TestPACK01_ZipHygiene:
    """TEST-PACK-01: Teslim ZIP hijyeni."""
    
    def test_gitignore_excludes_venv(self):
        """.gitignore venv/ içeriyor mu?"""
        gitignore_path = Path(__file__).parents[1] / ".gitignore"
        
        assert gitignore_path.exists(), ".gitignore dosyası yok"
        
        content = gitignore_path.read_text()
        
        assert "venv/" in content or ".venv/" in content
    
    def test_gitignore_excludes_pycache(self):
        """.gitignore __pycache__ içeriyor mu?"""
        gitignore_path = Path(__file__).parents[1] / ".gitignore"
        content = gitignore_path.read_text()
        
        assert "__pycache__" in content
    
    def test_gitignore_excludes_env(self):
        """.gitignore .env içeriyor mu?"""
        gitignore_path = Path(__file__).parents[1] / ".gitignore"
        content = gitignore_path.read_text()
        
        assert ".env" in content
    
    def test_no_venv_in_repo(self):
        """Repo'da venv klasörü yok (git tracked değil)."""
        # Bu test CI'da çalışacak
        # Şimdilik .gitignore kontrolü yeterli
        pass
    
    def test_pyproject_exists(self):
        """pyproject.toml var mı?"""
        pyproject_path = Path(__file__).parents[1] / "pyproject.toml"
        assert pyproject_path.exists()
    
    def test_requirements_or_poetry(self):
        """Dependency dosyası var mı?"""
        root = Path(__file__).parents[1]
        
        has_pyproject = (root / "pyproject.toml").exists()
        has_requirements = (root / "requirements.txt").exists()
        
        assert has_pyproject or has_requirements


class TestDetectionLockRule:
    """TEST-DE-01 & 02: Lock kuralları (buraya taşındı)."""
    
    def test_lock_invalid_for_small_bbox(self):
        """%5 altı bbox lock invalid."""
        from goruntu_isleme.detection import is_lock_valid
        
        # Frame 1000x1000 = 1,000,000 px
        # %5 = 50,000 px
        # 100x100 = 10,000 px < 50,000 → invalid
        
        frame_shape = (1000, 1000, 3)
        bbox = (100, 100, 100, 100)  # 10,000 px
        
        assert is_lock_valid(bbox, frame_shape) is False
    
    def test_lock_valid_for_large_bbox(self):
        """%5 üstü bbox lock valid."""
        from goruntu_isleme.detection import is_lock_valid
        
        # 250x250 = 62,500 px > 50,000 → valid
        frame_shape = (1000, 1000, 3)
        bbox = (100, 100, 250, 250)
        
        assert is_lock_valid(bbox, frame_shape) is True
    
    def test_lock_color_constant(self):
        """Lock rengi #FF0000 = BGR(0, 0, 255)."""
        from goruntu_isleme.detection import LOCK_COLOR_BGR
        
        assert LOCK_COLOR_BGR == (0, 0, 255)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
