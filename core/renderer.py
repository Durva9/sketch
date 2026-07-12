"""
renderer.py

Turtle-based rendering engine for MahakalDrawer.

Responsibilities:
    - Set up a fullscreen (or windowed) Turtle screen
    - Autoscale and center the vector paths to fit the screen regardless
      of source image dimensions/aspect ratio
    - Render paths with buffered updates (screen.tracer(0) + manual
      update() batching) for performance at >10k points
    - Expose hooks (callbacks) for other modules — sketch.py, neon.py,
      reveal.py, controls.py, recorder.py — to plug into the render loop
      without this module needing to know about their internals

This module owns the turtle.Screen() and turtle.Turtle() instances;
all other rendering-adjacent modules operate on objects it provides,
rather than creating their own screens/turtles.
"""

from __future__ import annotations

import logging
import turtle
from dataclasses import dataclass
from typing import Callable

from config import CONFIG
from core.vectorize import VectorPath

logger = logging.getLogger(__name__)

# Callback invoked after each batch of segments is drawn (for recorder.py
# frame capture, progress reporting, etc.). Receives (segments_drawn, total_segments).
ProgressCallback = Callable[[int, int], None]

# Callback invoked once per drawn segment, before the segment is drawn,
# allowing sketch.py/neon.py to adjust pen state (color, width) dynamically.
SegmentHook = Callable[["RenderContext", tuple[float, float], tuple[float, float]], None]


@dataclass
class RenderContext:
    """
    Mutable rendering state shared with hooks (sketch/neon effects).
    Bundled so effect modules can read/adjust pen properties without
    reaching into the renderer's internals directly.
    """

    turtle_obj: turtle.RawTurtle
    screen: turtle.TurtleScreen
    scale: float
    offset_x: float
    offset_y: float
    is_paused: bool = False
    speed_multiplier: float = 1.0


class AutoScaler:
    """
    Computes the scale factor and offset needed to fit a set of paths
    (in image pixel coordinates) into the Turtle canvas, centered, with
    a configurable margin.
    """

    def __init__(self, canvas_width: int, canvas_height: int) -> None:
        self._canvas_width = canvas_width
        self._canvas_height = canvas_height
        self._cfg = CONFIG.renderer

    def compute(
        self, image_width: int, image_height: int
    ) -> tuple[float, float, float]:
        """
        Args:
            image_width: Width of the source image in pixels.
            image_height: Height of the source image in pixels.

        Returns:
            (scale, offset_x, offset_y) such that transforming an image
            coordinate (x, y) via:
                screen_x = (x - image_width / 2) * scale + offset_x
                screen_y = -(y - image_height / 2) * scale + offset_y
            places it correctly centered on the Turtle canvas.
        """
        margin = self._cfg.autoscale_margin
        usable_width = self._canvas_width * (1.0 - 2 * margin)
        usable_height = self._canvas_height * (1.0 - 2 * margin)

        scale_x = usable_width / image_width if image_width else 1.0
        scale_y = usable_height / image_height if image_height else 1.0
        scale = min(scale_x, scale_y)

        # Turtle's default coordinate system is centered at (0, 0), so
        # offset is 0 unless we want to shift the drawing off-center.
        offset_x = 0.0
        offset_y = 0.0

        return scale, offset_x, offset_y


class TurtleRenderer:
    """
    Owns the Turtle screen/turtle lifecycle and drives path rendering.

    Usage:
        renderer = TurtleRenderer()
        renderer.setup(image_width=900, image_height=506)
        renderer.render_paths(
            paths,
            segment_hook=my_sketch_hook,
            progress_callback=my_progress_reporter,
        )
        renderer.hold_window()
    """

    def __init__(self) -> None:
        self._cfg = CONFIG.renderer
        self._screen: turtle.TurtleScreen | None = None
        self._turtle: turtle.RawTurtle | None = None
        self._context: RenderContext | None = None

    # ------------------------------------------------------------------ #
    # Setup
    # ------------------------------------------------------------------ #

    def setup(self, image_width: int, image_height: int) -> RenderContext:
        """
        Initialize the Turtle screen and turtle, compute autoscale
        parameters for the given image dimensions, and return the
        RenderContext other modules will use.

        Args:
            image_width: Width of the source image in pixels.
            image_height: Height of the source image in pixels.

        Returns:
            The initialized RenderContext.
        """
        screen = turtle.Screen()
        screen.title("MahakalDrawer")
        screen.bgcolor(self._cfg.background_color)

        if self._cfg.fullscreen:
            screen.setup(width=1.0, height=1.0)
        else:
            screen.setup(width=self._cfg.window_width, height=self._cfg.window_height)

        # tracer(0) disables automatic screen updates entirely; we call
        # screen.update() manually in controlled batches. This is the
        # single biggest performance lever for >10k point renders.
        screen.tracer(self._cfg.tracer_n, self._cfg.tracer_delay_ms)

        canvas_width = screen.window_width()
        canvas_height = screen.window_height()

        pen = turtle.RawTurtle(screen)
        pen.hideturtle()
        pen.speed(0)  # speed(0) = no per-step animation delay; we control pacing manually
        pen.pensize(self._cfg.pen_width)
        pen.color(self._cfg.pen_color)
        pen.penup()

        scaler = AutoScaler(int(canvas_width), int(canvas_height))
        scale, offset_x, offset_y = scaler.compute(image_width, image_height)

        self._screen = screen
        self._turtle = pen
        self._context = RenderContext(
            turtle_obj=pen,
            screen=screen,
            scale=scale,
            offset_x=offset_x,
            offset_y=offset_y,
        )

        logger.info(
            "Renderer initialized: canvas=%dx%d, scale=%.4f",
            canvas_width,
            canvas_height,
            scale,
        )
        return self._context

    # ------------------------------------------------------------------ #
    # Coordinate transform
    # ------------------------------------------------------------------ #

    def to_screen_coords(
        self, context: RenderContext, image_x: float, image_y: float, image_width: int, image_height: int
    ) -> tuple[float, float]:
        """
        Transform an image-pixel coordinate into Turtle screen
        coordinates, applying autoscale, centering, and Y-axis flip
        (image Y grows downward; Turtle Y grows upward).
        """
        screen_x = (image_x - image_width / 2) * context.scale + context.offset_x
        screen_y = -(image_y - image_height / 2) * context.scale + context.offset_y
        return screen_x, screen_y

    # ------------------------------------------------------------------ #
    # Rendering
    # ------------------------------------------------------------------ #

    def render_paths(
        self,
        paths: list[VectorPath],
        image_width: int,
        image_height: int,
        segment_hook: SegmentHook | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> None:
        """
        Draw all paths onto the canvas using buffered rendering.

        Args:
            paths: Ordered, optimized paths from optimize.py.
            image_width: Source image width (for coordinate transform).
            image_height: Source image height (for coordinate transform).
            segment_hook: Optional callback invoked before each segment
                is drawn, allowing effect modules (sketch.py, neon.py)
                to mutate pen color/width dynamically.
            progress_callback: Optional callback invoked after each
                batch, receiving (segments_drawn, total_segments).
        """
        if self._context is None or self._turtle is None or self._screen is None:
            raise RuntimeError("Renderer.setup() must be called before render_paths()")

        context = self._context
        pen = self._turtle
        screen = self._screen
        batch_size = self._cfg.batch_size

        total_segments = sum(max(0, len(p.points) - 1) for p in paths)
        segments_drawn = 0
        batch_counter = 0

        logger.info("Rendering %d paths, %d total segments", len(paths), total_segments)

        for path in paths:
            if len(path.points) < 2:
                continue

            self._wait_while_paused(context)

            start_x, start_y = self.to_screen_coords(
                context, *path.points[0], image_width, image_height
            )
            pen.penup()
            pen.goto(start_x, start_y)
            pen.pendown()

            for i in range(1, len(path.points)):
                self._wait_while_paused(context)

                prev_point = path.points[i - 1]
                curr_point = path.points[i]

                if segment_hook is not None:
                    segment_hook(context, prev_point, curr_point)

                screen_x, screen_y = self.to_screen_coords(
                    context, *curr_point, image_width, image_height
                )
                pen.goto(screen_x, screen_y)

                segments_drawn += 1
                batch_counter += 1

                if batch_counter >= batch_size:
                    screen.update()
                    batch_counter = 0
                    if progress_callback is not None:
                        progress_callback(segments_drawn, total_segments)

            pen.penup()

        # Final flush to ensure the last partial batch is displayed.
        screen.update()
        if progress_callback is not None:
            progress_callback(segments_drawn, total_segments)

        logger.info("Rendering complete: %d segments drawn", segments_drawn)

    # ------------------------------------------------------------------ #
    # Pause support (used by controls.py via RenderContext.is_paused)
    # ------------------------------------------------------------------ #

    def _wait_while_paused(self, context: RenderContext) -> None:
        """
        Block the render loop while is_paused is True, still servicing
        the Tk event loop so keyboard controls remain responsive.
        controls.py toggles context.is_paused via key bindings.
        """
        while context.is_paused:
            if self._screen is not None:
                self._screen.update()
                self._screen._root.update()  # process pending Tk events (key presses)

    # ------------------------------------------------------------------ #
    # Window lifecycle
    # ------------------------------------------------------------------ #

    def clear(self) -> None:
        """Clear the canvas without destroying the window (used by 'R' restart)."""
        if self._turtle is not None:
            self._turtle.clear()
            self._turtle.penup()

    def hold_window(self) -> None:
        """Block until the user closes the window. Call at the end of main.py."""
        if self._screen is not None:
            turtle.done()

    def get_context(self) -> RenderContext:
        """Return the current RenderContext, raising if setup() wasn't called."""
        if self._context is None:
            raise RuntimeError("Renderer.setup() must be called first")
        return self._context

    def get_canvas_image(self):
        """
        Return a PostScript-based snapshot of the canvas for
        recorder.py / controls.py screenshot support. Returns the
        raw turtle Canvas widget so callers can use postscript() export.
        """
        if self._screen is None:
            raise RuntimeError("Renderer.setup() must be called first")
        return self._screen.getcanvas()