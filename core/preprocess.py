"""
preprocess.py

Image loading and preprocessing pipeline for MahakalDrawer.

Responsibilities:
    - Load any supported image format (JPG, JPEG, PNG, WEBP, BMP)
    - Optionally remove the background
    - Resize while preserving aspect ratio
    - Convert to grayscale
    - Denoise
    - Enhance local contrast via CLAHE
    - Produce a binary edge map via adaptive threshold + Canny fusion

This module is fully generic: it makes no assumptions about subject
matter (portrait, logo, deity, animal, etc.). All tunables live in
config.py.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from config import CONFIG, SUPPORTED_EXTENSIONS

logger = logging.getLogger(__name__)


class ImageLoadError(Exception):
    """Raised when an input image cannot be loaded or is unsupported."""


class UnsupportedFormatError(ImageLoadError):
    """Raised when the file extension is not in SUPPORTED_EXTENSIONS."""


@dataclass(frozen=True)
class PreprocessResult:
    """
    Container for all intermediate and final preprocessing outputs.

    Attributes:
        original_bgr: The original image (post background-removal if
            enabled), in BGR color space, at its resized dimensions.
        gray: Single-channel grayscale image after denoise + CLAHE.
        edges: Final binary edge map (uint8, values 0 or 255) — the
            fusion of adaptive threshold and Canny, ready for vectorize.py.
        width: Width of the processed image in pixels.
        height: Height of the processed image in pixels.
    """

    original_bgr: NDArray[np.uint8]
    gray: NDArray[np.uint8]
    edges: NDArray[np.uint8]
    width: int
    height: int


class ImagePreprocessor:
    """
    Loads and preprocesses an input image into a clean binary edge map
    suitable for contour extraction in vectorize.py.

    Usage:
        preprocessor = ImagePreprocessor()
        result = preprocessor.process(Path("assets/photo.jpg"))
    """

    def __init__(self) -> None:
        self._cfg = CONFIG.preprocess
        self._bg_remover: "callable | None" = None  # lazy-loaded, see below

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def process(self, image_path: Path) -> PreprocessResult:
        """
        Run the full preprocessing pipeline on a single image file.

        Args:
            image_path: Path to the input image.

        Returns:
            A PreprocessResult containing the resized original,
            grayscale, and final edge map.

        Raises:
            UnsupportedFormatError: If the file extension is not supported.
            ImageLoadError: If the file cannot be read/decoded.
        """
        self._validate_extension(image_path)
        bgr = self._load(image_path)
        logger.info("Loaded image '%s' with shape %s", image_path.name, bgr.shape)

        bgr = self._resize(bgr)
        logger.info("Resized to %dx%d", bgr.shape[1], bgr.shape[0])

        if self._cfg.remove_background:
            bgr = self._remove_background(bgr)
            logger.info("Background removed")

        gray = self._to_grayscale(bgr)
        gray = self._denoise(gray)
        gray = self._apply_clahe(gray)

        edges = self._compute_edges(gray)
        logger.info("Edge map computed: %d non-zero pixels", int(np.count_nonzero(edges)))

        height, width = edges.shape[:2]
        return PreprocessResult(
            original_bgr=bgr,
            gray=gray,
            edges=edges,
            width=width,
            height=height,
        )

    # ------------------------------------------------------------------ #
    # Loading & validation
    # ------------------------------------------------------------------ #

    def _validate_extension(self, image_path: Path) -> None:
        """Ensure the file extension is one MahakalDrawer supports."""
        suffix = image_path.suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            raise UnsupportedFormatError(
                f"Unsupported file extension '{suffix}'. "
                f"Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
            )
        if not image_path.exists():
            raise ImageLoadError(f"File does not exist: {image_path}")

    def _load(self, image_path: Path) -> NDArray[np.uint8]:
        """
        Load an image from disk into a BGR numpy array.

        Uses cv2.imdecode via np.fromfile to safely handle non-ASCII
        Windows paths, which cv2.imread can silently fail on.
        """
        try:
            raw_bytes = np.fromfile(str(image_path), dtype=np.uint8)
            bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
        except Exception as exc:  # noqa: BLE001 - we re-raise as our own type
            raise ImageLoadError(f"Failed to read '{image_path}': {exc}") from exc

        if bgr is None:
            raise ImageLoadError(
                f"OpenCV could not decode '{image_path}'. File may be corrupt."
            )
        return bgr

    # ------------------------------------------------------------------ #
    # Resize
    # ------------------------------------------------------------------ #

    def _resize(self, bgr: NDArray[np.uint8]) -> NDArray[np.uint8]:
        """
        Resize so the longest side equals max_dimension, preserving
        aspect ratio. No-op if the image is already smaller.
        """
        height, width = bgr.shape[:2]
        longest_side = max(height, width)
        max_dim = self._cfg.max_dimension

        if longest_side <= max_dim:
            return bgr

        scale = max_dim / longest_side
        new_width = max(1, round(width * scale))
        new_height = max(1, round(height * scale))

        interpolation = cv2.INTER_AREA  # best for downscaling
        return cv2.resize(bgr, (new_width, new_height), interpolation=interpolation)

    # ------------------------------------------------------------------ #
    # Background removal (optional, lazy-loaded)
    # ------------------------------------------------------------------ #

    def _remove_background(self, bgr: NDArray[np.uint8]) -> NDArray[np.uint8]:
        """
        Remove the background using rembg (U^2-Net), compositing the
        foreground over a flat white background so downstream edge
        detection isn't confused by transparency.

        The rembg import is deferred to this method so that users who
        never enable remove_background don't pay the import cost or
        need onnxruntime working perfectly.
        """
        if self._bg_remover is None:
            try:
                from rembg import remove as rembg_remove
            except ImportError as exc:
                raise ImageLoadError(
                    "remove_background=True but 'rembg' is not installed. "
                    "Install it via requirements.txt or disable the toggle."
                ) from exc
            self._bg_remover = rembg_remove

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgba: NDArray[np.uint8] = self._bg_remover(rgb)

        # Composite RGBA foreground over a white canvas.
        alpha = rgba[:, :, 3:4].astype(np.float32) / 255.0
        foreground = rgba[:, :, :3].astype(np.float32)
        white_bg = np.full_like(foreground, 255.0)
        composited = foreground * alpha + white_bg * (1.0 - alpha)
        composited_bgr = cv2.cvtColor(composited.astype(np.uint8), cv2.COLOR_RGB2BGR)
        return composited_bgr

    # ------------------------------------------------------------------ #
    # Grayscale, denoise, contrast
    # ------------------------------------------------------------------ #

    def _to_grayscale(self, bgr: NDArray[np.uint8]) -> NDArray[np.uint8]:
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    def _denoise(self, gray: NDArray[np.uint8]) -> NDArray[np.uint8]:
        """Apply Non-Local Means denoising to reduce sensor/JPEG noise."""
        return cv2.fastNlMeansDenoising(
            gray,
            h=self._cfg.denoise_h,
            templateWindowSize=self._cfg.denoise_template_window,
            searchWindowSize=self._cfg.denoise_search_window,
        )

    def _apply_clahe(self, gray: NDArray[np.uint8]) -> NDArray[np.uint8]:
        """
        Contrast Limited Adaptive Histogram Equalization — boosts local
        contrast so edges remain detectable in both bright and dark
        regions of the image, unlike global histogram equalization.
        """
        clahe = cv2.createCLAHE(
            clipLimit=self._cfg.clahe_clip_limit,
            tileGridSize=self._cfg.clahe_tile_grid_size,
        )
        return clahe.apply(gray)

    # ------------------------------------------------------------------ #
    # Edge detection (adaptive threshold + Canny fusion)
    # ------------------------------------------------------------------ #

    def _compute_edges(self, gray: NDArray[np.uint8]) -> NDArray[np.uint8]:
        """
        Produce the final binary edge map by fusing two complementary
        techniques:
          - Adaptive threshold: captures solid boundaries/regions,
            robust to uneven lighting.
          - Canny: captures fine gradient-based edges.

        The two are combined with a bitwise OR so the vectorizer gets
        the union of both — better recall than either alone, which
        matters for varied subjects (line art vs. photographic portraits).
        """
        adaptive = cv2.adaptiveThreshold(
            gray,
            maxValue=255,
            adaptiveMethod=cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            thresholdType=cv2.THRESH_BINARY_INV,
            blockSize=self._cfg.threshold_block_size,
            C=self._cfg.threshold_c,
        )

        lower, upper = self._resolve_canny_thresholds(gray)
        canny = cv2.Canny(
            gray,
            threshold1=lower,
            threshold2=upper,
            apertureSize=self._cfg.canny_aperture,
        )

        fused = cv2.bitwise_or(adaptive, canny)
        return fused

    def _resolve_canny_thresholds(self, gray: NDArray[np.uint8]) -> tuple[int, int]:
        """
        Compute Canny thresholds. If canny_use_auto is enabled, derive
        them from the image's median intensity (standard auto-Canny
        heuristic) so the pipeline adapts per-image instead of relying
        on fixed thresholds tuned for one kind of subject.
        """
        if not self._cfg.canny_use_auto:
            return self._cfg.canny_lower, self._cfg.canny_upper

        median = float(np.median(gray))
        sigma = self._cfg.canny_auto_sigma
        lower = int(max(0, (1.0 - sigma) * median))
        upper = int(min(255, (1.0 + sigma) * median))
        return lower, upper