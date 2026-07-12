"""
config.py

Central configuration for MahakalDrawer.

Every constant used across the pipeline (preprocessing, vectorization,
optimization, rendering, effects, export) is defined here. No module
outside this file should hardcode a tunable value — this keeps the
application fully generic (works for any image) and easy to tune.
"""

from __future__ import annotations

from enum import Enum


class EffectMode(str, Enum):
    """Which rendering effect to apply to the main stroke animation."""
    PLAIN = "plain"
    SKETCH = "sketch"
    NEON = "neon"

from dataclasses import dataclass, field
from pathlib import Path


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #

BASE_DIR: Path = Path(__file__).resolve().parent
ASSETS_DIR: Path = BASE_DIR / "assets"
OUTPUT_DIR: Path = BASE_DIR / "output"

PATHS_JSON_FILE: Path = OUTPUT_DIR / "paths.json"
GIF_OUTPUT_FILE: Path = OUTPUT_DIR / "animation.gif"
MP4_OUTPUT_FILE: Path = OUTPUT_DIR / "animation.mp4"

SUPPORTED_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #

LOG_LEVEL: str = "INFO"
LOG_FORMAT: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
LOG_DATE_FORMAT: str = "%H:%M:%S"


# --------------------------------------------------------------------------- #
# Preprocessing
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class PreprocessConfig:
    max_dimension: int = 900

    # Stronger denoising to kill background grain before it reaches CLAHE
    denoise_h: float = 20.0                    # was 10.0
    denoise_template_window: int = 7
    denoise_search_window: int = 25             # was 21

    # Less aggressive contrast boost — CLAHE was amplifying noise
    clahe_clip_limit: float = 1.5               # was 2.5
    clahe_tile_grid_size: tuple[int, int] = (8, 8)

    # Larger block size = less sensitive to tiny local noise;
    # higher C = requires stronger contrast to register as an edge
    threshold_block_size: int = 21               # was 11
    threshold_c: int = 5                          # was 2

    canny_lower: int = 50
    canny_upper: int = 150
    canny_aperture: int = 3
    canny_use_auto: bool = True
    canny_auto_sigma: float = 0.2                # was 0.33 — tighter band, fewer weak edges

    remove_background: bool = False
    bg_removal_model: str = "u2net"


# --------------------------------------------------------------------------- #
# Vectorization
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class VectorizeConfig:
    min_contour_points: int = 6                  # was 4
    min_contour_length: float = 40.0              # was 15.0 — kills small noise blobs
    simplify_tolerance: float = 1.5
    retrieval_mode: str = "LIST"
    approx_mode: str = "SIMPLE"


# --------------------------------------------------------------------------- #
# Path Optimization
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class OptimizeConfig:
    # Merge two paths if their endpoints are within this distance (pixels)
    merge_distance_threshold: float = 6.0

    # Drop paths shorter than this many points after simplification
    min_path_points: int = 2

    # Cap on total number of points across all paths (perf safety valve)
    max_total_points: int = 20000

    # Further Douglas-Peucker pass after nearest-neighbor ordering
    post_merge_simplify_tolerance: float = 1.0


# --------------------------------------------------------------------------- #
# Renderer (Turtle)
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class RendererConfig:
    fullscreen: bool = True
    window_width: int = 1280
    window_height: int = 720
    background_color: str = "#0d0d0d"

    # screen.tracer(n, delay_ms) — n=0 means manual update() calls only
    tracer_n: int = 0
    tracer_delay_ms: int = 0

    # How many segments to draw between manual screen.update() calls
    batch_size: int = 25

    default_fps: int = 60
    min_fps: int = 5
    max_fps: int = 240
    fps_step: int = 5

    pen_color: str = "#e6e6e6"
    pen_width: float = 1.4

    # Margin (fraction of screen) left empty around the autoscaled drawing
    autoscale_margin: float = 0.08


# --------------------------------------------------------------------------- #
# Sketch (graphite) Effect
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class SketchConfig:
    enabled: bool = True
    num_passes: int = 3
    base_pressure: float = 0.6            # 0..1, affects width/opacity proxy
    pressure_variance: float = 0.25
    jitter_pixels: float = 1.2
    stroke_color: str = "#3a3a3a"
    pass_color_falloff: float = 0.15      # each pass gets lighter


# --------------------------------------------------------------------------- #
# Neon Glow Effect
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class NeonConfig:
    enabled: bool = False
    layers: int = 4
    base_color: str = "#00eaff"
    glow_width_step: float = 2.5
    glow_alpha_falloff: float = 0.6       # simulated via color blending
    animate_pulse: bool = True
    pulse_speed: float = 0.05


# --------------------------------------------------------------------------- #
# Reveal Effect
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class RevealConfig:
    enabled: bool = True
    fade_steps: int = 30
    fade_duration_seconds: float = 2.0


# --------------------------------------------------------------------------- #
# Controls
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class ControlsConfig:
    key_pause: str = "space"
    key_restart: str = "r"
    key_exit: str = "Escape"
    key_speed_up: str = "plus"
    key_speed_down: str = "minus"
    key_screenshot: str = "s"


# --------------------------------------------------------------------------- #
# Recorder / Export
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class RecorderConfig:
    capture_every_n_updates: int = 2      # frame-skip to keep file size sane
    gif_fps: int = 30
    mp4_fps: int = 30
    mp4_codec: str = "libx264"
    screenshot_dir: Path = OUTPUT_DIR / "screenshots"


# --------------------------------------------------------------------------- #
# Aggregate Config
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class AppConfig:
    # Single explicit switch controlling which effect main.py applies.
    # Change this to EffectMode.SKETCH, EffectMode.NEON, or EffectMode.PLAIN
    # to pick the look — no other config edits needed to switch modes.
    effect_mode: EffectMode = EffectMode.NEON

    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    vectorize: VectorizeConfig = field(default_factory=VectorizeConfig)
    optimize: OptimizeConfig = field(default_factory=OptimizeConfig)
    renderer: RendererConfig = field(default_factory=RendererConfig)
    sketch: SketchConfig = field(default_factory=SketchConfig)
    neon: NeonConfig = field(default_factory=NeonConfig)
    reveal: RevealConfig = field(default_factory=RevealConfig)
    controls: ControlsConfig = field(default_factory=ControlsConfig)
    recorder: RecorderConfig = field(default_factory=RecorderConfig)


# Singleton instance imported everywhere else: `from config import CONFIG`
CONFIG = AppConfig()


def ensure_directories() -> None:
    """Create required directories on first run if they don't exist."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG.recorder.screenshot_dir.mkdir(parents=True, exist_ok=True)