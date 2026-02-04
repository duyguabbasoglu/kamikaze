#!/usr/bin/env python3
"""
Teknofest SIHA Kamikaze - CLI Entry Point
Poetry ile çalıştırma: poetry run kamikaze-run

Kullanım:
    kamikaze-run --mode video --video path/to/video.mp4
    kamikaze-run --mode cam --camera 0
    kamikaze-run --mock
    kamikaze-run --mode video --video test.mp4 --save-debug --fps-log
"""

import logging
import sys
from pathlib import Path
from typing import Optional
from datetime import datetime

import typer
from typing_extensions import Annotated

# Project imports
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from shared.config import Settings, get_settings
from shared.utils import FPSTracker, setup_logging

app = typer.Typer(
    name="kamikaze-run",
    help="Teknofest SIHA Kamikaze - Otonom Hedef Tespit ve Dalış Sistemi",
    add_completion=False,
)


def create_run_directory(base_dir: Path) -> Path:
    """Debug çıktıları için run dizini oluştur."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = base_dir / f"run_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "frames").mkdir(exist_ok=True)
    (run_dir / "logs").mkdir(exist_ok=True)
    return run_dir


@app.command()
def run(
    # Mode selection
    mode: Annotated[
        str,
        typer.Option("--mode", "-m", help="Input mode: video, cam, or mock")
    ] = "mock",
    
    # Input sources
    video: Annotated[
        Optional[Path],
        typer.Option("--video", "-v", help="Video file path (for video mode)")
    ] = None,
    
    camera: Annotated[
        int,
        typer.Option("--camera", "-c", help="Camera index (for cam mode)")
    ] = 0,
    
    # Model
    model: Annotated[
        Optional[Path],
        typer.Option("--model", help="YOLO model path")
    ] = None,
    
    # Display options
    no_display: Annotated[
        bool,
        typer.Option("--no-display", help="Disable video display (headless)")
    ] = False,
    
    no_draw: Annotated[
        bool,
        typer.Option("--no-draw", help="Disable drawing on frames (performance)")
    ] = False,
    
    # Debug options
    save_debug: Annotated[
        bool,
        typer.Option("--save-debug", help="Save debug frames and logs")
    ] = False,
    
    fps_log: Annotated[
        bool,
        typer.Option("--fps-log", help="Log FPS statistics")
    ] = True,
    
    # Feature flags
    disable_qrdet: Annotated[
        bool,
        typer.Option("--disable-qrdet", help="Disable qrdet (use pyzbar only)")
    ] = False,
    
    disable_scanner: Annotated[
        bool,
        typer.Option("--disable-scanner", help="Disable contour-based scanner")
    ] = False,
    
    # Shortcuts
    mock: Annotated[
        bool,
        typer.Option("--mock", help="Run in mock mode (no server/camera)")
    ] = False,
):
    """
    Ana kamikaze pipeline'ını çalıştır.
    
    Examples:
        kamikaze-run --mock
        kamikaze-run --mode video --video test.mp4
        kamikaze-run --mode cam --camera 0 --no-display
        kamikaze-run --mode video --video test.mp4 --save-debug --fps-log
    """
    # Load settings
    settings = get_settings()
    
    # Setup logging
    log_level = logging.DEBUG if save_debug else logging.INFO
    
    # Create run directory if saving debug
    run_dir = None
    if save_debug:
        run_dir = create_run_directory(Path(settings.debug_dir))
        log_file = run_dir / "logs" / "pipeline.log"
        setup_logging(level=log_level, log_file=log_file)
        typer.echo(f"📁 Debug output: {run_dir}")
    else:
        setup_logging(level=log_level)
    
    logger = logging.getLogger("siha.cli")
    
    # Determine actual mode
    if mock:
        mode = "mock"
    
    # Validate mode
    if mode == "video" and video is None:
        typer.echo("❌ Video mode requires --video path", err=True)
        raise typer.Exit(1)
    
    typer.echo(f"🚀 Starting Kamikaze Pipeline")
    typer.echo(f"   Mode: {mode}")
    typer.echo(f"   Display: {'off' if no_display else 'on'}")
    typer.echo(f"   Draw: {'off' if no_draw else 'on'}")
    typer.echo(f"   QRDet: {'disabled' if disable_qrdet else 'enabled'}")
    typer.echo(f"   Scanner: {'disabled' if disable_scanner else 'enabled'}")
    
    # Import pipeline (lazy to avoid slow startup)
    from otonom.kamikaze.main import KamikazePipeline
    
    # Create pipeline
    pipeline = KamikazePipeline(
        model_path=str(model) if model else None,
        server_url=settings.server_url,
        mock_mode=(mode == "mock"),
        show_display=not no_display,
    )
    
    # Store config in pipeline for access
    pipeline.no_draw = no_draw
    pipeline.disable_qrdet = disable_qrdet
    pipeline.disable_scanner = disable_scanner
    pipeline.run_dir = run_dir
    pipeline.fps_log_enabled = fps_log
    
    try:
        # Initialize
        if not pipeline.initialize(
            kadi=settings.team_username,
            sifre=settings.team_password
        ):
            typer.echo("❌ Pipeline initialization failed", err=True)
            raise typer.Exit(1)
        
        # Run based on mode
        if mode == "mock":
            pipeline.run_mock_test()
        elif mode == "video":
            pipeline.run_video(str(video))
        elif mode == "cam":
            pipeline.run_camera(camera)
        else:
            typer.echo(f"❌ Unknown mode: {mode}", err=True)
            raise typer.Exit(1)
        
        # Print stats
        pipeline.print_stats()
        
        # Log FPS if enabled
        if fps_log:
            stats = pipeline.fps_tracker.get_stats()
            typer.echo(f"\n📊 FPS Stats:")
            typer.echo(f"   Average: {stats['avg']:.1f}")
            typer.echo(f"   Min: {stats['min']:.1f}")
            typer.echo(f"   Max: {stats['max']:.1f}")
        
        typer.echo("✅ Pipeline completed successfully")
        
    except KeyboardInterrupt:
        typer.echo("\n⚠️ Interrupted by user")
    finally:
        pipeline.cleanup()


@app.command()
def test_camera(
    camera: Annotated[int, typer.Option("--camera", "-c")] = 0,
):
    """Kamera bağlantısını test et."""
    import cv2
    
    typer.echo(f"🎥 Testing camera {camera}...")
    
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        typer.echo("❌ Failed to open camera", err=True)
        raise typer.Exit(1)
    
    ret, frame = cap.read()
    if not ret:
        typer.echo("❌ Failed to read frame", err=True)
        cap.release()
        raise typer.Exit(1)
    
    h, w = frame.shape[:2]
    typer.echo(f"✅ Camera working: {w}x{h}")
    
    cap.release()


@app.command()
def version():
    """Versiyon bilgisini göster."""
    typer.echo("SIHA Kamikaze v1.0.0")
    typer.echo("Teknofest 2026 - Savaşan İHA Yarışması")


def main():
    """Entry point for poetry scripts."""
    app()


if __name__ == "__main__":
    main()
