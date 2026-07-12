"""
recorder.py

Frame capture and video/GIF export for MahakalDrawer.

Responsibilities:
    - Capture Turtle canvas frames periodically during rendering
      (via postscript export -> raster conversion)
    - Save on-demand screenshots (triggered by controls.py's 'S' key)
    - Export the accumulated frame sequence as an animated GIF
    - Export the accumulated frame sequence as an MP4 video

Turtle's canvas has no native frame-buffer access, so frame capture
goes through Tkinter's postscript() export, converted to a raster
image via Pillow. This is the standard, most reliable approach for
extracting raster frames from a Tk canvas.
"""

from __future__ import annotations

import io
import logging
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from config import CONFIG
from core.renderer import RenderContext, TurtleRenderer

logger = logging.getLogger(__name__)


class FrameRecorder:
    """
    Captures frames from a TurtleRenderer's canvas and exports them
    as GIF/MP4, plus supports on-demand screenshot saves.

    Usage:
        recorder = FrameRecorder(renderer)
        # ... pass recorder.capture_frame as a progress_callback-driven hook ...
        recorder.export_gif(Path("output/animation.gif"))
        recorder.export_mp4(Path("output/animation.mp4"))
    """

    def __init__(self, renderer: TurtleRenderer) -> None:
        self._renderer = renderer
        self._cfg = CONFIG.recorder
        self._frames: list[NDArray[np.uint8]] = []
        self._update_counter = 0

    # ------------------------------------------------------------------ #
    # Frame capture (called during rendering)
    # ------------------------------------------------------------------ #

    def capture_frame_on_progress(self, segments_drawn: int, total_segments: int) -> None:
        """
        Progress-callback-compatible method: pass this directly as the
        `progress_callback` argument to TurtleRenderer.render_paths()
        (or GraphiteEffect.render_sketch() / NeonEffect.render_neon()).

        Captures a frame every `capture_every_n_updates` calls, rather
        than every single call, to keep the exported file size and
        memory usage reasonable on large/detailed images.
        """
        self._update_counter += 1
        if self._update_counter % self._cfg.capture_every_n_updates != 0:
            return

        frame = self._grab_canvas_as_array()
        if frame is not None:
            self._frames.append(frame)

    def capture_frame_now(self) -> None:
        """Force-capture a single frame immediately, regardless of counter state."""
        frame = self._grab_canvas_as_array()
        if frame is not None:
            self._frames.append(frame)

    def append_external_frame(self, frame: NDArray[np.uint8]) -> None:
        """
        Append a pre-rendered frame (e.g. one of reveal.py's fade
        frames) directly into the recorded sequence, so the exported
        GIF/MP4 includes the reveal animation too.
        """
        self._frames.append(frame)

    # ------------------------------------------------------------------ #
    # Screenshot (on-demand, triggered by controls.py)
    # ------------------------------------------------------------------ #

    def save_screenshot(self) -> Path:
        """
        Save the current canvas state as a timestamped PNG in the
        screenshot directory. Intended to be wired as controls.py's
        on_screenshot callback.

        Returns:
            The path the screenshot was saved to.
        """
        frame = self._grab_canvas_as_array()
        if frame is None:
            raise RuntimeError("Failed to capture canvas for screenshot")

        self._cfg.screenshot_dir.mkdir(parents=True, exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        output_path = self._cfg.screenshot_dir / f"screenshot_{timestamp}.png"

        Image.fromarray(frame).save(output_path)
        logger.info("Screenshot saved to '%s'", output_path)
        return output_path

    # ------------------------------------------------------------------ #
    # Canvas -> raster array conversion
    # ------------------------------------------------------------------ #

    def _grab_canvas_as_array(self) -> NDArray[np.uint8] | None:
        """
        Convert the current Turtle canvas to an RGB numpy array via
        Tkinter's postscript() export, piped through Pillow (which
        requires Ghostscript to be installed for EPS decoding).

        Returns:
            An (H, W, 3) uint8 RGB array, or None if capture failed
            (e.g. Ghostscript not available) — logged as a warning
            rather than raised, so a missing capture doesn't crash
            the whole animation.
        """
        try:
            canvas = self._renderer.get_canvas_image()
            postscript_data = canvas.postscript(colormode="color")
            image = Image.open(io.BytesIO(postscript_data.encode("utf-8")))
            image = image.convert("RGB")
            return np.array(image, dtype=np.uint8)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Frame capture failed (Ghostscript may be missing): %s", exc)
            return None

    # ------------------------------------------------------------------ #
    # Export
    # ------------------------------------------------------------------ #

    def export_gif(self, output_path: Path) -> None:
        """
        Export all captured frames as an animated GIF.

        Args:
            output_path: Destination file path, e.g. output/animation.gif
        """
        if not self._frames:
            logger.warning("No frames captured; skipping GIF export")
            return

        output_path.parent.mkdir(parents=True, exist_ok=True)
        fps = self._cfg.gif_fps
        duration_per_frame = 1.0 / fps

        imageio.mimsave(
            str(output_path),
            self._frames,
            duration=duration_per_frame,
            loop=0,
        )
        logger.info("Exported GIF (%d frames) to '%s'", len(self._frames), output_path)

    def export_mp4(self, output_path: Path) -> None:
        """
        Export all captured frames as an MP4 video.

        Args:
            output_path: Destination file path, e.g. output/animation.mp4
        """
        if not self._frames:
            logger.warning("No frames captured; skipping MP4 export")
            return

        output_path.parent.mkdir(parents=True, exist_ok=True)
        fps = self._cfg.mp4_fps

        writer = imageio.get_writer(
            str(output_path),
            fps=fps,
            codec=self._cfg.mp4_codec,
        )
        try:
            for frame in self._frames:
                writer.append_data(frame)
        finally:
            writer.close()

        logger.info("Exported MP4 (%d frames) to '%s'", len(self._frames), output_path)

    # ------------------------------------------------------------------ #
    # State management
    # ------------------------------------------------------------------ #

    def clear_frames(self) -> None:
        """Discard all captured frames (used on restart, 'R' key)."""
        self._frames.clear()
        self._update_counter = 0
        logger.info("Recorder frame buffer cleared")

    @property
    def frame_count(self) -> int:
        return len(self._frames)