"""
sketch.py

Graphite pencil sketch effect for MahakalDrawer.

Responsibilities:
    - Simulate pencil pressure variation along strokes (affects width
      and shade darkness)
    - Apply small random jitter to segment endpoints to mimic natural
      hand tremor, avoiding a sterile, perfectly-vectorized look
    - Support multiple layered passes over the same paths: pass 0 is a
      light white outline, pass 1 is the full-strength dark stroke
      color, and passes 2+ progressively lighten, mimicking how a real
      pencil sketch is built up in layers

This module produces a SegmentHook (see renderer.py) that the renderer
calls before drawing each segment, plus a pass-orchestration method
that drives multiple render_paths() calls through TurtleRenderer.

Note: this module always renders the sketch effect when called.
Whether sketch should be used at all is decided by main.py via
CONFIG.effect_mode / the --effect CLI flag, not by this module.
"""

from __future__ import annotations

import logging
import random

from config import CONFIG
from core.renderer import RenderContext, TurtleRenderer
from core.vectorize import VectorPath

logger = logging.getLogger(__name__)


class GraphiteEffect:
    """
    Produces a segment_hook compatible with TurtleRenderer.render_paths()
    that simulates pencil pressure and jitter, and orchestrates multiple
    sketch passes.

    Usage:
        effect = GraphiteEffect()
        effect.render_sketch(renderer, paths, image_width, image_height)
    """

    def __init__(self) -> None:
        self._cfg = CONFIG.sketch
        self._rng = random.Random()

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def render_sketch(
        self,
        renderer: TurtleRenderer,
        paths: list[VectorPath],
        image_width: int,
        image_height: int,
        progress_callback=None,
    ) -> None:
        """
        Render all configured pencil passes over the given paths.

        Args:
            renderer: An already-set-up TurtleRenderer (setup() called).
            paths: Optimized paths from optimize.py.
            image_width: Source image width, for coordinate transform.
            image_height: Source image height, for coordinate transform.
            progress_callback: Optional (segments_drawn, total_segments)
                callback, forwarded to each pass. Note that with
                multiple passes, this will be called once per pass —
                callers wanting overall progress should account for
                num_passes externally if needed.
        """
        num_passes = self._cfg.num_passes
        logger.info("Rendering sketch effect with %d passes", num_passes)

        for pass_index in range(num_passes):
            logger.info("Starting sketch pass %d/%d", pass_index + 1, num_passes)
            jittered_paths = self._apply_jitter_to_paths(paths)

            hook = self._make_segment_hook(pass_index, num_passes)
            renderer.render_paths(
                jittered_paths,
                image_width,
                image_height,
                segment_hook=hook,
                progress_callback=progress_callback,
            )

        logger.info("Sketch effect complete")

    # ------------------------------------------------------------------ #
    # Jitter
    # ------------------------------------------------------------------ #

    def _apply_jitter_to_paths(self, paths: list[VectorPath]) -> list[VectorPath]:
        """
        Return a new list of VectorPath objects with each point offset
        by a small random jitter, simulating natural hand tremor.
        Endpoints (first/last point of each path) are left unjittered
        so paths still connect cleanly during nearest-neighbor travel.
        """
        jitter_amount = self._cfg.jitter_pixels
        if jitter_amount <= 0:
            return paths

        jittered: list[VectorPath] = []
        for path in paths:
            if len(path.points) < 3:
                jittered.append(path)
                continue

            new_points = [path.points[0]]  # keep start unjittered
            for x, y in path.points[1:-1]:
                dx = self._rng.uniform(-jitter_amount, jitter_amount)
                dy = self._rng.uniform(-jitter_amount, jitter_amount)
                new_points.append((x + dx, y + dy))
            new_points.append(path.points[-1])  # keep end unjittered

            jittered.append(VectorPath(points=new_points, length=path.length))

        return jittered

    # ------------------------------------------------------------------ #
    # Pressure simulation + pass shading (segment hook)
    # ------------------------------------------------------------------ #

    def _make_segment_hook(self, pass_index: int, num_passes: int):
        """
        Build a segment_hook closure for a specific pass. Each call
        simulates pencil pressure by randomly varying pen width, and
        applies the pass color scheme (white -> dark -> progressively
        lighter) so passes layer in graphite density like a real
        sketch rather than a single flat-width line.
        """
        base_pressure = self._cfg.base_pressure
        variance = self._cfg.pressure_variance
        pass_color = self._compute_pass_color(pass_index, num_passes)

        def hook(
            context: RenderContext,
            prev_point: tuple[float, float],
            curr_point: tuple[float, float],
        ) -> None:
            pressure = base_pressure + self._rng.uniform(-variance, variance)
            pressure = max(0.1, min(1.0, pressure))

            pen_width = max(0.5, pressure * CONFIG.renderer.pen_width * 1.5)
            context.turtle_obj.pensize(pen_width)
            context.turtle_obj.pencolor(pass_color)

        return hook

    def _compute_pass_color(self, pass_index: int, num_passes: int) -> str:
        """
        Compute the pencil color for a given pass.

        Pass sequence:
            - Pass 0: pure white — a light initial outline pass, as if
              lightly sketching guide lines before committing ink.
            - Pass 1: full-strength stroke_color (darkest pass) — the
              main bold pencil pass.
            - Pass 2+: progressively lighter than stroke_color, via the
              same falloff used previously, so later passes layer in
              softer graphite texture on top of the dark base pass.
        """
        if pass_index == 0:
            return "#ffffff"

        base_hex = self._cfg.stroke_color
        falloff = self._cfg.pass_color_falloff

        # Shift so pass_index=1 -> lighten_factor=0 (full dark stroke_color)
        lighten_factor = (pass_index - 1) * falloff
        return self._lighten_hex_color(base_hex, lighten_factor)

    @staticmethod
    def _lighten_hex_color(hex_color: str, factor: float) -> str:
        """
        Lighten a '#rrggbb' hex color toward white by the given factor
        (0.0 = unchanged, 1.0 = pure white). Clamped to [0, 1].
        """
        factor = max(0.0, min(1.0, factor))
        hex_color = hex_color.lstrip("#")
        r = int(hex_color[0:2], 16)
        g = int(hex_color[2:4], 16)
        b = int(hex_color[4:6], 16)

        r = int(r + (255 - r) * factor)
        g = int(g + (255 - g) * factor)
        b = int(b + (255 - b) * factor)

        return f"#{r:02x}{g:02x}{b:02x}"