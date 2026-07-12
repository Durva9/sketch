"""
reveal.py

Final "reveal" effect for MahakalDrawer: fades from the completed
Turtle line-drawing into the original source photograph.

Responsibilities:
    - Generate a sequence of alpha-blended frames between a blank/dark
      canvas and the original image
    - Display those frames as the Turtle screen background in sequence,
      creating a smooth crossfade animation
    - Leave the final frame as the fully revealed original image

Turtle cannot alpha-blend its vector strokes directly, so this module
sidesteps that limitation entirely: it renders the fade in raster
space (via OpenCV/Pillow) and swaps pre-blended frames as the screen's
background image using Screen.bgpic(). This is both simpler and far
more reliable than attempting real-time alpha compositing in Tkinter.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from config import CONFIG
from core.renderer import TurtleRenderer

logger = logging.getLogger(__name__)

# Directory where intermediate fade frames are written as temp PNGs,
# since Turtle's bgpic() requires a file path (GIF/PNG), not an
# in-memory array.
_FADE_FRAME_DIR = CONFIG.recorder.screenshot_dir.parent / "_reveal_frames"


class RevealEffect:
    """
    Fades the Turtle canvas into the original source image.

    Usage:
        effect = RevealEffect()
        effect.reveal(renderer, original_bgr)
    """

    def __init__(self) -> None:
        self._cfg = CONFIG.reveal
        self._renderer_cfg = CONFIG.renderer

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def reveal(self, renderer: TurtleRenderer, original_bgr: NDArray[np.uint8]) -> None:
        """
        Run the fade-to-original-image animation on the given renderer's
        screen.

        Args:
            renderer: An already-set-up, already-drawn TurtleRenderer.
            original_bgr: The original (resized) source image in BGR,
                typically PreprocessResult.original_bgr.
        """
        if not self._cfg.enabled:
            logger.info("Reveal effect disabled; skipping")
            return

        context = renderer.get_context()
        screen = context.screen

        canvas_width = int(screen.window_width())
        canvas_height = int(screen.window_height())

        background_rgb = self._solid_color_frame(
            canvas_width, canvas_height, self._renderer_cfg.background_color
        )
        target_rgb = self._prepare_target_frame(original_bgr, canvas_width, canvas_height)

        frame_paths = self._generate_fade_frames(background_rgb, target_rgb)
        logger.info("Generated %d reveal fade frames", len(frame_paths))

        self._play_frames(screen, frame_paths)
        logger.info("Reveal complete")

    # ------------------------------------------------------------------ #
    # Frame preparation
    # ------------------------------------------------------------------ #

    def _solid_color_frame(
        self, width: int, height: int, hex_color: str
    ) -> NDArray[np.uint8]:
        """Create a flat RGB frame matching the renderer's background color."""
        hex_color = hex_color.lstrip("#")
        r = int(hex_color[0:2], 16)
        g = int(hex_color[2:4], 16)
        b = int(hex_color[4:6], 16)
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:, :] = (r, g, b)
        return frame

    def _prepare_target_frame(
        self, original_bgr: NDArray[np.uint8], canvas_width: int, canvas_height: int
    ) -> NDArray[np.uint8]:
        """
        Resize and center the original image onto a canvas-sized frame,
        matching the same autoscale logic used by the renderer so the
        revealed photo aligns with where the drawing was rendered.
        """
        img_height, img_width = original_bgr.shape[:2]

        margin = self._renderer_cfg.autoscale_margin
        usable_width = canvas_width * (1.0 - 2 * margin)
        usable_height = canvas_height * (1.0 - 2 * margin)

        scale = min(usable_width / img_width, usable_height / img_height)
        new_width = max(1, round(img_width * scale))
        new_height = max(1, round(img_height * scale))

        resized = cv2.resize(original_bgr, (new_width, new_height), interpolation=cv2.INTER_AREA)
        resized_rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

        canvas = self._solid_color_frame(
            canvas_width, canvas_height, self._renderer_cfg.background_color
        )

        offset_x = (canvas_width - new_width) // 2
        offset_y = (canvas_height - new_height) // 2
        canvas[offset_y : offset_y + new_height, offset_x : offset_x + new_width] = resized_rgb

        return canvas

    # ------------------------------------------------------------------ #
    # Fade frame generation
    # ------------------------------------------------------------------ #

    def _generate_fade_frames(
        self, start_rgb: NDArray[np.uint8], end_rgb: NDArray[np.uint8]
    ) -> list[Path]:
        """
        Generate N alpha-blended frames between start_rgb and end_rgb,
        saving each as a temporary PNG (required by Turtle's bgpic()
        API, which loads images from disk).

        Returns:
            Ordered list of file paths, frame 0 (start) to frame N-1 (end).
        """
        _FADE_FRAME_DIR.mkdir(parents=True, exist_ok=True)
        self._clear_old_frames()

        steps = self._cfg.fade_steps
        frame_paths: list[Path] = []

        start_f = start_rgb.astype(np.float32)
        end_f = end_rgb.astype(np.float32)

        for step in range(steps):
            alpha = step / max(1, steps - 1)
            blended = (start_f * (1 - alpha) + end_f * alpha).astype(np.uint8)

            frame_path = _FADE_FRAME_DIR / f"frame_{step:04d}.png"
            Image.fromarray(blended).save(frame_path)
            frame_paths.append(frame_path)

        return frame_paths

    def _clear_old_frames(self) -> None:
        """Remove any leftover fade frames from a previous run."""
        for existing in _FADE_FRAME_DIR.glob("frame_*.png"):
            existing.unlink(missing_ok=True)

    # ------------------------------------------------------------------ #
    # Playback
    # ------------------------------------------------------------------ #

    def _play_frames(self, screen, frame_paths: list[Path]) -> None:
        """
        Display each fade frame as the screen background in sequence,
        paced to fill fade_duration_seconds total.
        """
        if not frame_paths:
            return

        per_frame_delay = self._cfg.fade_duration_seconds / len(frame_paths)

        for frame_path in frame_paths:
            screen.bgpic(str(frame_path))
            screen.update()
            time.sleep(per_frame_delay)