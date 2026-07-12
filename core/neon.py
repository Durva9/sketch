"""
neon.py

Neon glow effect for MahakalDrawer.

Responsibilities:
    - Render each stroke as multiple overlapping layers of increasing
      width and decreasing intensity, simulating an additive glow since
      Turtle has no native alpha/blend support
    - Support configurable base glow color
    - Animate a smooth pulsing brightness effect across the glow layers

This module produces a rendering routine that draws all layers (back
to front: widest/dimmest first, thinnest/brightest last) for each
stroke, plugging into TurtleRenderer the same way sketch.py does.

Note: this module always renders neon when called. Whether neon should
be used at all is decided by main.py via CONFIG.effect_mode / the
--effect CLI flag, not by this module.
"""

from __future__ import annotations

import logging
import math
import time

from config import CONFIG
from core.renderer import RenderContext, TurtleRenderer
from core.vectorize import VectorPath

logger = logging.getLogger(__name__)


class NeonEffect:
    """
    Produces layered glow rendering compatible with TurtleRenderer.

    Usage:
        effect = NeonEffect()
        effect.render_neon(renderer, paths, image_width, image_height)
    """

    def __init__(self) -> None:
        self._cfg = CONFIG.neon
        self._start_time = time.monotonic()

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def render_neon(
        self,
        renderer: TurtleRenderer,
        paths: list[VectorPath],
        image_width: int,
        image_height: int,
        progress_callback=None,
    ) -> None:
        """
        Render all glow layers for the given paths, back to front
        (widest/dimmest first, thinnest/brightest last), so the
        additive-glow illusion reads correctly.

        Args:
            renderer: An already-set-up TurtleRenderer.
            paths: Optimized paths from optimize.py.
            image_width: Source image width, for coordinate transform.
            image_height: Source image height, for coordinate transform.
            progress_callback: Optional (segments_drawn, total_segments)
                callback, forwarded to each layer pass.
        """
        num_layers = self._cfg.layers
        logger.info("Rendering neon glow effect with %d layers", num_layers)

        # Draw widest/dimmest layer first (layer index num_layers-1 down to 0),
        # so brighter, thinner core strokes are drawn last and sit on top.
        for layer_index in reversed(range(num_layers)):
            logger.info("Starting neon layer %d/%d", num_layers - layer_index, num_layers)

            hook = self._make_segment_hook(layer_index, num_layers)
            renderer.render_paths(
                paths,
                image_width,
                image_height,
                segment_hook=hook,
                progress_callback=progress_callback,
            )

        logger.info("Neon glow effect complete")

    # ------------------------------------------------------------------ #
    # Layer hook construction
    # ------------------------------------------------------------------ #

    def _make_segment_hook(self, layer_index: int, num_layers: int):
        """
        Build a segment_hook closure for a specific glow layer.

        layer_index=0 is the innermost (thinnest, brightest) layer.
        Higher layer_index values are progressively wider and dimmer,
        simulating light falloff away from the core stroke.
        """
        width_step = self._cfg.glow_width_step
        alpha_falloff = self._cfg.glow_alpha_falloff
        base_pen_width = CONFIG.renderer.pen_width

        layer_width = base_pen_width + (layer_index * width_step)
        layer_intensity = alpha_falloff ** layer_index  # dims exponentially outward

        def hook(
            context: RenderContext,
            prev_point: tuple[float, float],
            curr_point: tuple[float, float],
        ) -> None:
            pulse_intensity = self._compute_pulse_intensity()
            effective_intensity = min(1.0, layer_intensity * pulse_intensity)

            color = self._blend_toward_background(effective_intensity)
            context.turtle_obj.pensize(layer_width)
            context.turtle_obj.pencolor(color)

        return hook

    # ------------------------------------------------------------------ #
    # Pulse animation
    # ------------------------------------------------------------------ #

    def _compute_pulse_intensity(self) -> float:
        """
        Compute a smooth oscillating intensity multiplier in [0.6, 1.0]
        based on elapsed wall-clock time, so the glow gently pulses
        during rendering rather than staying static. Returns 1.0
        (no pulsing) if animate_pulse is disabled.
        """
        if not self._cfg.animate_pulse:
            return 1.0

        elapsed = time.monotonic() - self._start_time
        oscillation = math.sin(elapsed * self._cfg.pulse_speed * 2 * math.pi)
        # Map sine's [-1, 1] to a gentle [0.6, 1.0] range so the glow
        # never fully vanishes, just breathes.
        return 0.8 + 0.2 * oscillation

    # ------------------------------------------------------------------ #
    # Color blending
    # ------------------------------------------------------------------ #

    def _blend_toward_background(self, intensity: float) -> str:
        """
        Blend the base neon color toward the renderer's background
        color by (1 - intensity), simulating additive glow falloff
        since Turtle cannot do true alpha compositing.

        Args:
            intensity: 0.0 = fully background color (invisible glow),
                1.0 = fully saturated base_color.

        Returns:
            A '#rrggbb' hex string.
        """
        intensity = max(0.0, min(1.0, intensity))
        base_r, base_g, base_b = self._hex_to_rgb(self._cfg.base_color)
        bg_r, bg_g, bg_b = self._hex_to_rgb(CONFIG.renderer.background_color)

        r = int(bg_r + (base_r - bg_r) * intensity)
        g = int(bg_g + (base_g - bg_g) * intensity)
        b = int(bg_b + (base_b - bg_b) * intensity)

        return f"#{r:02x}{g:02x}{b:02x}"

    @staticmethod
    def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
        """Convert a '#rrggbb' hex string to an (r, g, b) int tuple."""
        hex_color = hex_color.lstrip("#")
        r = int(hex_color[0:2], 16)
        g = int(hex_color[2:4], 16)
        b = int(hex_color[4:6], 16)
        return r, g, b