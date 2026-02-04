#!/usr/bin/env python3
"""
Teknofest SIHA Kamikaze - Ana Pipeline
Yarışma görevi için ana çalıştırma modülü.

Pipeline Akışı:
1. Sunucuya giriş yap
2. QR koordinatını al
3. Video/kamera akışını aç
4. Loop:
   - Frame al
   - Station/QR tespit et
   - FSM state güncellemesi
   - QR görünürse decode dene
   - Guidance hesapla
   - Telemetri gönder (1 Hz)
5. Decode başarılıysa → kamikaze_bilgisi gönder

Kullanım:
    python -m otonom.kamikaze.main                    # Gerçek mod
    python -m otonom.kamikaze.main --mock             # Mock test modu
    python -m otonom.kamikaze.main --video path.mp4  # Video dosyasından
"""

import cv2
import numpy as np
import argparse
import logging
import time
import sys
from pathlib import Path
from typing import Optional

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

# Modülleri import et
from shared.utils import Timer, FrameRateLimiter, FPSTracker, logger
from yer_istasyonu.comms import CommsClient, MockCommsClient, KamikazeInfo
from goruntu_isleme.detection import (
    YOLODetector, MockDetector, draw_detections, 
    CLASS_STATION, CLASS_QR_CODE, is_lock_valid, get_lock_area_ratio
)
from goruntu_isleme.qr_read import read_qr_from_frame, find_and_read_qr
from goruntu_isleme.scanner import scan_qr_with_contours
from otonom.guidance import GuidanceCalculator, MockGuidanceController
from otonom.kamikaze.state_machine import KamikazeFSM, KamikazeState

# Logging ayarları
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)


class KamikazePipeline:
    """
    Ana kamikaze görev pipeline'ı.
    
    2-aşamalı tespit stratejisi:
    1. Station tespiti (uzak): kadrajda "hedef kutu" var mı?
    2. QR tespiti (yakın): Station içinden QR'ı yakala → warp → decode
    """
    
    def __init__(self,
                 model_path: Optional[str] = None,
                 server_url: str = "http://127.0.0.25:5000",
                 mock_mode: bool = False,
                 show_display: bool = True):
        """
        Pipeline'ı başlat.
        
        Args:
            model_path: YOLO model dosyası yolu
            server_url: Sunucu adresi
            mock_mode: Mock test modu
            show_display: Görüntü göster
        """
        self.mock_mode = mock_mode
        self.show_display = show_display
        
        # Modülleri başlat
        if mock_mode:
            logger.info("Starting in MOCK mode")
            self.comms = MockCommsClient()
            self.detector = MockDetector()
            self.controller = MockGuidanceController()
        else:
            self.comms = CommsClient(server_url)
            self.detector = YOLODetector(model_path) if model_path else MockDetector()
            self.controller = MockGuidanceController()  # Gerçek Pixhawk kontrolü için değiştirilecek
        
        self.guidance = GuidanceCalculator()
        self.telemetry_limiter = FrameRateLimiter(fps=1.0)  # 1 Hz
        self.qr_deadline_timer = Timer(deadline_seconds=2.0)
        
        # State Machine (FSM)
        self.fsm = KamikazeFSM()
        
        # FPS Tracking
        self.fps_tracker = FPSTracker(window_size=30)
        
        # Durum değişkenleri
        self.is_running = False
        self.qr_decoded = False
        self.decoded_qr_text: Optional[str] = None
        self.dive_started = False
        self.dive_start_time: Optional[dict] = None
        self.current_lock_valid = False
        
        # İstatistikler
        self.frame_count = 0
        self.detection_count = 0
        self.qr_attempt_count = 0
    
    def initialize(self, kadi: str = "TAKIM_001", sifre: str = "password") -> bool:
        """
        Sistemi başlat: giriş yap ve koordinat al.
        
        Args:
            kadi: Kullanıcı adı
            sifre: Şifre
            
        Returns:
            bool: Başarı durumu
        """
        logger.info("Initializing pipeline...")
        
        # Giriş yap
        success, error = self.comms.login(kadi, sifre)
        if not success:
            logger.error(f"Login failed: {error}")
            return False
        
        # Sunucu saatini al
        server_time, error = self.comms.get_server_time()
        if server_time:
            logger.info(f"Server time synced: {server_time}")
        else:
            logger.warning(f"Could not get server time, using local time: {error}")
        
        # QR koordinatını al
        coord, error = self.comms.get_qr_coordinate()
        if coord:
            logger.info(f"Target coordinates: lat={coord.latitude}, lon={coord.longitude}")
        else:
            logger.warning(f"Could not get QR coordinates: {error}")
            # Mock modda devam et
            if not self.mock_mode:
                return False
        
        logger.info("Pipeline initialized successfully")
        return True
    
    def process_frame(self, frame: np.ndarray) -> dict:
        """
        Tek bir frame'i işle.
        
        Args:
            frame: Girdi frame (BGR)
            
        Returns:
            dict: İşlem sonuçları
        """
        # FPS tracking
        current_fps = self.fps_tracker.tick()
        
        self.frame_count += 1
        result = {
            'frame_id': self.frame_count,
            'station_detected': False,
            'station_lock_valid': False,
            'qr_detected': False,
            'qr_decoded': False,
            'qr_text': None,
            'guidance_cmd': None,
            'detections': [],
            'fsm_state': self.fsm.state.name,
            'fps': current_fps
        }
        
        # Frame boyutunu güncelle
        height, width = frame.shape[:2]
        self.guidance.set_frame_size(width, height)
        
        # Tespit yap
        detections = self.detector.detect(frame)
        result['detections'] = detections
        
        # Station tespiti
        station = self.detector.get_station_detection(detections)
        station_bbox_w, station_bbox_h = 0, 0
        
        if station:
            result['station_detected'] = True
            self.detection_count += 1
            
            # %5 alan kuralı kontrolü
            self.current_lock_valid = is_lock_valid(station.bbox, frame.shape)
            result['station_lock_valid'] = self.current_lock_valid
            
            station_bbox_w = station.bbox[2]
            station_bbox_h = station.bbox[3]
            
            # Guidance hesapla
            cmd = self.guidance.compute_guidance_command(
                station.center,
                bbox_size=(station_bbox_w, station_bbox_h)
            )
            result['guidance_cmd'] = cmd
            
            # Komut gönder
            self.controller.send_command(cmd)
        
        # QR tespiti
        qr = self.detector.get_qr_detection(detections)
        if qr:
            result['qr_detected'] = True
            self.qr_attempt_count += 1
            
            # QR decode dene (YOLO bbox ile)
            qr_result = read_qr_from_frame(frame, bbox=qr.bbox)
            
            if qr_result:
                result['qr_decoded'] = True
                result['qr_text'] = qr_result.text
                self.decoded_qr_text = qr_result.text
                self.qr_decoded = True
                logger.info(f"QR DECODED: {qr_result.text}")
        
        # Fallback 1: Contour tabanlı scanner dene
        if not result['qr_decoded'] and not self.qr_decoded:
            scanner_bbox = station.bbox if station else None
            scanner_result = scan_qr_with_contours(frame, bbox=scanner_bbox)
            if scanner_result:
                result['qr_decoded'] = True
                result['qr_text'] = scanner_result['text']
                self.decoded_qr_text = scanner_result['text']
                self.qr_decoded = True
                logger.info(f"QR DECODED (contour scanner): {scanner_result['text']}")
        
        # Fallback 2: pyzbar tüm frame tarama
        if not result['qr_decoded'] and not self.qr_decoded:
            fallback_result = find_and_read_qr(frame)
            if fallback_result:
                result['qr_decoded'] = True
                result['qr_text'] = fallback_result.text
                self.decoded_qr_text = fallback_result.text
                self.qr_decoded = True
                logger.info(f"QR DECODED (pyzbar fallback): {fallback_result.text}")
        
        # FSM güncelle
        self.fsm.update(
            station_detected=result['station_detected'],
            station_lock_valid=result['station_lock_valid'],
            qr_detected=result['qr_detected'],
            qr_decoded=result['qr_decoded'],
            qr_text=result['qr_text']
        )
        result['fsm_state'] = self.fsm.state.name
        
        # Telemetri gönder (1 Hz)
        if self.telemetry_limiter.should_send():
            # Yarışma dokümanına uygun telemetri alanları
            # %5 alan kuralına göre kilitlenme durumu
            lock_status = 1 if (result['station_detected'] and result['station_lock_valid']) else 0
            
            telemetry_data = {
                'takim_numarasi': self.comms._team_id or 0,
                'iha_enlem': 0.0,           # GPS'ten - ondalık enlem
                'iha_boylam': 0.0,          # GPS'ten - ondalık boylam
                'iha_irtifa': 0,            # Yere göre metre
                'iha_dikilme': 0,           # Pitch açısı (-90 to +90)
                'iha_yonelme': 0,           # Heading (0 to 360)
                'iha_yatis': 0,             # Roll açısı (-90 to +90)
                'iha_hiz': 0,               # Yer hızı m/s
                'iha_batarya': 100,         # Batarya yüzdesi
                'iha_otonom': 1,            # 1=otonom, 0=manuel
                'iha_kilitlenme': lock_status,
                'hedef_merkez_X': result['guidance_cmd'].pixel_x if result['guidance_cmd'] else 0,
                'hedef_merkez_Y': result['guidance_cmd'].pixel_y if result['guidance_cmd'] else 0,
                'hedef_genislik': station_bbox_w,
                'hedef_yukseklik': station_bbox_h,
                'gps_saati': self.comms.get_gps_time()
            }
            self.comms.send_telemetry(telemetry_data)
        
        return result
    
    def start_dive(self) -> None:
        """Dalış başlat ve timer'ı başlat."""
        if not self.dive_started:
            self.dive_started = True
            self.dive_start_time = self.comms.get_local_server_time()
            self.qr_deadline_timer.start()
            self.controller.start_dive()
            logger.info("DIVE STARTED")
    
    def finish_dive(self) -> bool:
        """
        Dalışı bitir ve sonucu gönder.
        
        KRITIK: 2 saniye deadline'ından önce gönder!
        
        Returns:
            bool: Başarı durumu
        """
        if not self.qr_decoded or not self.decoded_qr_text:
            logger.error("Cannot finish dive: QR not decoded")
            return False
        
        # Timer kontrol
        elapsed = self.qr_deadline_timer.elapsed()
        if elapsed > 2.0:
            logger.warning(f"DEADLINE MISSED! Elapsed: {elapsed:.2f}s")
        
        # Kamikaze bilgisi gönder - doküman key'leri ile
        info = KamikazeInfo(
            kamikazeBaslangicZamani=self.dive_start_time or self.comms.get_local_server_time(),
            kamikazeBitisZamani=self.comms.get_local_server_time(),
            qrMetni=self.decoded_qr_text
        )
        
        success, error = self.comms.post_kamikaze_info(info)
        
        if success:
            logger.info(f"Kamikaze info sent successfully in {elapsed:.2f}s")
        else:
            logger.error(f"Failed to send kamikaze info: {error}")
        
        return success
    
    def run_on_video(self, video_path: str) -> None:
        """
        Video dosyasından çalıştır.
        
        Args:
            video_path: Video dosyası yolu
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            logger.error(f"Cannot open video: {video_path}")
            return
        
        self.is_running = True
        logger.info(f"Processing video: {video_path}")
        
        try:
            while self.is_running:
                ret, frame = cap.read()
                
                if not ret:
                    logger.info("Video ended")
                    break
                
                # Frame işle
                result = self.process_frame(frame)
                
                # Station tespit edildiğinde otomatik dalış başlat
                if result['station_detected'] and not self.dive_started:
                    self.start_dive()
                
                # Görüntü göster
                if self.show_display:
                    display = draw_detections(frame, result['detections'])
                    
                    # Durum bilgisi ekle
                    status = f"Frame: {result['frame_id']} | "
                    status += f"Station: {'YES' if result['station_detected'] else 'NO'} | "
                    status += f"QR: {'DECODED' if result['qr_decoded'] else ('FOUND' if result['qr_detected'] else 'NO')}"
                    
                    if result['qr_text']:
                        status += f" | Text: {result['qr_text']}"
                    
                    if self.dive_started:
                        remaining = self.qr_deadline_timer.remaining()
                        status += f" | DIVE: {remaining:.1f}s"
                    
                    cv2.putText(display, status, (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    
                    cv2.imshow("Kamikaze Pipeline", display)
                    
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        break
                    elif key == ord('d'):  # 'd' tuşu ile dalış simüle et
                        self.start_dive()
                    elif key == ord('f'):  # 'f' tuşu ile bitir
                        self.finish_dive()
                
                # QR decode olduysa - GOREV TAMAMLANDI
                if result['qr_decoded']:
                    logger.info("QR DECODED - KAMIKAZE GOREVI TAMAMLANIYOR")
                    if not self.dive_started:
                        # Dalış başlatılmamışsa şimdi başlat
                        self.start_dive()
                    # Hemen gönder ve çık
                    self.finish_dive()
                    logger.info("KAMIKAZE GOREVI TAMAMLANDI!")
                    break
                    
        except KeyboardInterrupt:
            logger.info("Interrupted by user")
        finally:
            cap.release()
            cv2.destroyAllWindows()
            self.is_running = False
    
    def run_on_camera(self, camera_id: int = 0) -> None:
        """
        Kameradan canlı çalıştır.
        
        Args:
            camera_id: Kamera ID'si
        """
        cap = cv2.VideoCapture(camera_id)
        
        if not cap.isOpened():
            logger.error(f"Cannot open camera: {camera_id}")
            return
        
        self.is_running = True
        logger.info(f"Streaming from camera: {camera_id}")
        logger.info("Controls: 'q'=quit, 'd'=start dive, 'f'=finish dive")
        
        try:
            while self.is_running:
                ret, frame = cap.read()
                
                if not ret:
                    logger.warning("Failed to read frame")
                    continue
                
                # Frame işle
                result = self.process_frame(frame)
                
                # Station tespit edildiğinde otomatik dalış başlat
                if result['station_detected'] and not self.dive_started:
                    self.start_dive()
                
                # Görüntü göster
                if self.show_display:
                    display = draw_detections(frame, result['detections'])
                    
                    # Durum bilgisi
                    status = f"Frame: {result['frame_id']} | "
                    status += f"Station: {'YES' if result['station_detected'] else 'NO'} | "
                    status += f"QR: {'DECODED' if result['qr_decoded'] else ('FOUND' if result['qr_detected'] else 'NO')}"
                    
                    if self.dive_started:
                        remaining = self.qr_deadline_timer.remaining()
                        status += f" | DIVE: {remaining:.1f}s"
                    
                    cv2.putText(display, status, (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    
                    cv2.imshow("Kamikaze Pipeline", display)
                    
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        break
                    elif key == ord('d'):
                        self.start_dive()
                    elif key == ord('f'):
                        self.finish_dive()
                
                # QR decode olduysa - GOREV TAMAMLANDI
                if result['qr_decoded']:
                    logger.info("QR DECODED - KAMIKAZE GOREVI TAMAMLANIYOR")
                    if not self.dive_started:
                        self.start_dive()
                    self.finish_dive()
                    logger.info("KAMIKAZE GOREVI TAMAMLANDI!")
                    break
                    
        except KeyboardInterrupt:
            logger.info("Interrupted by user")
        finally:
            cap.release()
            cv2.destroyAllWindows()
            self.is_running = False
    
    def run_mock_test(self) -> None:
        """Mock test modunda çalıştır (görüntü olmadan)."""
        logger.info("Running mock test...")
        
        # Fake frame oluştur
        fake_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Birkaç frame simüle et
        for i in range(10):
            result = self.process_frame(fake_frame)
            
            logger.info(f"Frame {i+1}: station={result['station_detected']}, "
                        f"qr={result['qr_detected']}")
            
            # Frame 5'te dalış başlat
            if i == 5:
                self.start_dive()
            
            time.sleep(0.1)
        
        # Dalışı tamamla
        if self.dive_started:
            # Mock modda QR simüle et
            self.qr_decoded = True
            self.decoded_qr_text = "MOCK_QR_TEST_12345"
            self.finish_dive()
        
        logger.info("Mock test completed")
    
    def print_stats(self) -> None:
        """İstatistikleri yazdır."""
        fps_stats = self.fps_tracker.get_stats()
        
        print("\n" + "=" * 50)
        print("PIPELINE STATISTICS")
        print("=" * 50)
        print(f"Total frames processed: {self.frame_count}")
        print(f"Station detections: {self.detection_count}")
        print(f"QR decode attempts: {self.qr_attempt_count}")
        print(f"QR decoded: {self.qr_decoded}")
        if self.decoded_qr_text:
            print(f"QR text: {self.decoded_qr_text}")
        print("-" * 50)
        print(f"FPS - Avg: {fps_stats['avg']:.1f}, Min: {fps_stats['min']:.1f}, Max: {fps_stats['max']:.1f}")
        print(f"FSM Final State: {self.fsm.state.name}")
        print(f"FSM Status: {self.fsm.get_status_text()}")
        print("=" * 50 + "\n")
    
    def cleanup(self) -> None:
        """Kaynakları temizle."""
        self.comms.close()
        logger.info("Pipeline cleaned up")


def main():
    parser = argparse.ArgumentParser(description="Teknofest SIHA Kamikaze Pipeline")
    
    # Mod seçenekleri
    parser.add_argument("--mock", action="store_true",
                        help="Mock test modunda çalıştır (sunucu bağlantısı olmadan)")
    parser.add_argument("--video", type=str, default=None,
                        help="Video dosyası yolu")
    parser.add_argument("--camera", type=int, default=None,
                        help="Kamera ID'si (varsayılan: None, belirtilirse kamera açılır)")
    
    # Model ve sunucu
    parser.add_argument("--model", type=str, default=None,
                        help="YOLO model dosyası yolu")
    parser.add_argument("--server", type=str, default="http://127.0.0.25:5000",
                        help="Sunucu adresi")
    parser.add_argument("--kadi", type=str, default="TAKIM_001",
                        help="Kullanıcı adı (kadi)")
    parser.add_argument("--sifre", type=str, default="password",
                        help="Şifre")
    
    # Görüntü
    parser.add_argument("--no-display", action="store_true",
                        help="Görüntü gösterme")
    
    args = parser.parse_args()
    
    # Pipeline oluştur
    pipeline = KamikazePipeline(
        model_path=args.model,
        server_url=args.server,
        mock_mode=args.mock,
        show_display=not args.no_display
    )
    
    try:
        # Başlat
        if not pipeline.initialize(args.kadi, args.sifre):
            logger.error("Failed to initialize pipeline")
            sys.exit(1)
        
        # Çalıştır
        if args.video:
            pipeline.run_on_video(args.video)
        elif args.camera is not None:
            pipeline.run_on_camera(args.camera)
        elif args.mock:
            # Sadece --mock verilmişse mock test
            pipeline.run_mock_test()
        else:
            # Default: kamera 0
            pipeline.run_on_camera(0)
        
        # İstatistikler
        pipeline.print_stats()
        
    except Exception as e:
        logger.error(f"Pipeline error: {e}")
        raise
    finally:
        pipeline.cleanup()


if __name__ == "__main__":
    main()
