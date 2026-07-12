"""
main.py

Entry point for MahakalDrawer.

Orchestrates the full pipeline:
    load -> preprocess -> vectorize -> optimize -> render
    -> sketch/neon effect -> reveal -> export

Usage:
    python main.py                      # auto-detects an image in assets/
    python main.py path/to/image.jpg    # explicit image path

Design:
    This module contains no image-processing, rendering, or effect
    logic of its own — it only wires together the core/ modules in
    the correct order, per config.py settings, and handles the
    top-level user-facing concerns: CLI args, logging setup, error
    reporting, and keyboard-triggered restart/exit/screenshot flow.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from config import CONFIG, ensure_directories, ASSETS_DIR, SUPPORTED_EXTENSIONS
from core.preprocess import ImagePreprocessor, ImageLoadError, PreprocessResult
from core.vectorize import Vectorizer, VectorPath
from core.optimize import PathOptimizer
from core.renderer import TurtleRenderer
from core.sketch import GraphiteEffect
from core.neon import NeonEffect
from core.reveal import RevealEffect
from core.controls import ControlsManager
from core.recorder import FrameRecorder

logger = logging.getLogger(__name__)


class MahakalDrawerApp:
    """
    Top-level application orchestrator.

    Usage:
        app = MahakalDrawerApp(image_path=Path("assets/photo.jpg"))
        app.run()
    """

    def __init__(self, image_path: Path, effect_mode: "EffectMode | None" = None) -> None:
        self._image_path = image_path
        self._effect_mode = effect_mode if effect_mode is not None else CONFIG.effect_mode

        self._preprocessor = ImagePreprocessor()
        self._vectorizer = Vectorizer()
        self._optimizer = PathOptimizer()
        self._renderer = TurtleRenderer()
        self._graphite = GraphiteEffect()
        self._neon = NeonEffect()
        self._reveal = RevealEffect()

        self._recorder: FrameRecorder | None = None
        self._controls: ControlsManager | None = None

        self._preprocess_result: PreprocessResult | None = None
        self._optimized_paths: list[VectorPath] = []

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def run(self) -> None:
        """Run the full pipeline end-to-end and hold the window open."""
        self._run_pipeline_stages()
        self._setup_renderer_and_controls()
        self._render_full_animation()
        self._renderer.hold_window()

    # ------------------------------------------------------------------ #
    # Pipeline stages (image -> optimized paths)
    # ------------------------------------------------------------------ #

    def _run_pipeline_stages(self) -> None:
        """Run preprocess -> vectorize -> optimize, storing results."""
        logger.info("=== Starting pipeline for '%s' ===", self._image_path.name)

        self._preprocess_result = self._preprocessor.process(self._image_path)
        raw_paths = self._vectorizer.extract_paths(self._preprocess_result.edges)
        self._optimized_paths = self._optimizer.optimize(raw_paths)

        paths_json_path = CONFIG.recorder.screenshot_dir.parent / "paths.json"
        self._vectorizer.save_paths_json(self._optimized_paths, paths_json_path)

        logger.info("=== Pipeline stages complete ===")

    # ------------------------------------------------------------------ #
    # Renderer + controls setup
    # ------------------------------------------------------------------ #

    def _setup_renderer_and_controls(self) -> None:
        """Initialize the Turtle renderer, recorder, and keyboard controls."""
        assert self._preprocess_result is not None

        self._renderer.setup(
            self._preprocess_result.width, self._preprocess_result.height
        )
        self._recorder = FrameRecorder(self._renderer)
        self._controls = ControlsManager(self._renderer)
        self._controls.bind(
            on_restart=self._handle_restart,
            on_screenshot=self._handle_screenshot,
            on_exit=self._handle_exit,
        )

    # ------------------------------------------------------------------ #
    # Full animation render (draw -> effect -> reveal -> export)
    # ------------------------------------------------------------------ #

    def _render_full_animation(self) -> None:
        """
        Draw the optimized paths using whichever effect is selected via
        self._effect_mode, reveal the original image, and export GIF/MP4.
        """
        assert self._preprocess_result is not None
        assert self._recorder is not None

        width = self._preprocess_result.width
        height = self._preprocess_result.height

        from config import EffectMode

        if self._effect_mode == EffectMode.NEON:
            logger.info("Rendering with neon effect (effect_mode=neon)")
            self._neon.render_neon(
                self._renderer,
                self._optimized_paths,
                width,
                height,
                progress_callback=self._recorder.capture_frame_on_progress,
            )
        elif self._effect_mode == EffectMode.SKETCH:
            logger.info("Rendering with sketch (graphite) effect (effect_mode=sketch)")
            self._graphite.render_sketch(
                self._renderer,
                self._optimized_paths,
                width,
                height,
                progress_callback=self._recorder.capture_frame_on_progress,
            )
        else:
            logger.info("Rendering with plain pen (effect_mode=plain)")
            self._renderer.render_paths(
                self._optimized_paths,
                width,
                height,
                progress_callback=self._recorder.capture_frame_on_progress,
            )

        if CONFIG.reveal.enabled:
            self._reveal.reveal(self._renderer, self._preprocess_result.original_bgr)

        self._export_animation()

    def _export_animation(self) -> None:
        """Export the recorded frame sequence as GIF and MP4."""
        assert self._recorder is not None

        if self._recorder.frame_count == 0:
            logger.warning("No frames recorded; skipping GIF/MP4 export")
            return

        from config import GIF_OUTPUT_FILE, MP4_OUTPUT_FILE

        self._recorder.export_gif(GIF_OUTPUT_FILE)
        self._recorder.export_mp4(MP4_OUTPUT_FILE)

    # ------------------------------------------------------------------ #
    # Control callbacks
    # ------------------------------------------------------------------ #

    def _handle_restart(self) -> None:
        """Re-run the full render from scratch (triggered by 'R' key)."""
        logger.info("Restarting animation")
        if self._recorder is not None:
            self._recorder.clear_frames()
        self._render_full_animation()

    def _handle_screenshot(self) -> None:
        """Save a screenshot of the current canvas (triggered by 'S' key)."""
        if self._recorder is not None:
            try:
                self._recorder.save_screenshot()
            except RuntimeError as exc:
                logger.warning("Screenshot failed: %s", exc)

    def _handle_exit(self) -> None:
        """Close the application (triggered by 'Esc' key)."""
        logger.info("Exiting MahakalDrawer")
        try:
            self._renderer.get_context().screen.bye()
        except Exception:  # noqa: BLE001 - window may already be closed
            pass


# -------------------------------------------------------------------------- #
# Image discovery (drag-and-drop / assets/ auto-detection)
# -------------------------------------------------------------------------- #
import argparse


def parse_cli_args(argv: list[str]) -> argparse.Namespace:
    """
    Parse command-line arguments.

    Usage:
        python main.py assets/tiger.jpg --effect neon
        python main.py --effect sketch
        python main.py assets/photo.jpg --effect plain
    """
    parser = argparse.ArgumentParser(
        prog="MahakalDrawer",
        description="Turn any image into a hand-drawn Turtle animation.",
    )
    parser.add_argument(
        "image_path",
        nargs="?",
        default=None,
        help="Path to the input image. If omitted, auto-detects an image in assets/.",
    )
    parser.add_argument(
        "--effect",
        choices=["plain", "sketch", "neon"],
        default=None,
        help="Rendering effect to apply. Overrides config.py's default effect_mode.",
    )
    return parser.parse_args(argv)

def resolve_image_path(image_path_arg: str | None) -> Path:
    """
    Determine which image to process:
        1. If a path was passed via CLI, use it.
        2. Otherwise, auto-detect the first supported image found in
           assets/, so users can just drag-and-drop a file there.

    Args:
        image_path_arg: The parsed 'image_path' CLI argument, or None.

    Returns:
        Path to the image to process.

    Raises:
        SystemExit: If no valid image is found in either location.
    """
    if image_path_arg:
        candidate = Path(image_path_arg)
        if not candidate.exists():
            logger.error("Specified image path does not exist: %s", candidate)
            sys.exit(1)
        return candidate

    for entry in sorted(ASSETS_DIR.iterdir()):
        if entry.is_file() and entry.suffix.lower() in SUPPORTED_EXTENSIONS:
            logger.info("Auto-detected image in assets/: %s", entry.name)
            return entry

    logger.error(
        "No image provided and no supported image found in '%s'. "
        "Place an image there (%s) or pass a path as an argument.",
        ASSETS_DIR,
        ", ".join(SUPPORTED_EXTENSIONS),
    )
    sys.exit(1)


# -------------------------------------------------------------------------- #
# Logging setup
# -------------------------------------------------------------------------- #

def configure_logging() -> None:
    """Configure root logging per config.py settings."""
    logging.basicConfig(
        level=getattr(logging, CONFIG.LOG_LEVEL if hasattr(CONFIG, "LOG_LEVEL") else "INFO", logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


# -------------------------------------------------------------------------- #
# Entry point
# -------------------------------------------------------------------------- #

def main() -> None:
    """Application entry point."""
    from config import LOG_LEVEL, LOG_FORMAT, LOG_DATE_FORMAT, EffectMode

    logging.basicConfig(level=getattr(logging, LOG_LEVEL), format=LOG_FORMAT, datefmt=LOG_DATE_FORMAT)
    ensure_directories()

    args = parse_cli_args(sys.argv[1:])
    image_path = resolve_image_path(args.image_path)

    effect_override = EffectMode(args.effect) if args.effect is not None else None

    try:
        app = MahakalDrawerApp(image_path, effect_mode=effect_override)
        app.run()
    except ImageLoadError as exc:
        logger.error("Failed to load image: %s", exc)
        sys.exit(1)
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
        sys.exit(0)


if __name__ == "__main__":
    main()