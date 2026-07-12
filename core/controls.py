"""
controls.py

Keyboard control bindings for MahakalDrawer.

Responsibilities:
    - Bind Space/R/Esc/+/-/S to their respective actions
    - Pause/resume rendering by toggling RenderContext.is_paused (which
      renderer.py's render loop checks between segments)
    - Restart the animation from scratch
    - Exit the application cleanly
    - Adjust rendering speed by scaling batch delay/behavior
    - Trigger a screenshot save via recorder.py

This module owns no rendering logic itself — it only manipulates
RenderContext state and delegates restart/screenshot actions to
callbacks supplied by main.py, keeping it decoupled from the specific
pipeline orchestration.
"""

from __future__ import annotations

import logging
from typing import Callable

from config import CONFIG
from core.renderer import RenderContext, TurtleRenderer

logger = logging.getLogger(__name__)

# Callback signatures supplied by main.py
RestartCallback = Callable[[], None]
ScreenshotCallback = Callable[[], None]
ExitCallback = Callable[[], None]


class ControlsManager:
    """
    Binds keyboard controls to a TurtleRenderer's screen and manages
    pause/speed state via the shared RenderContext.

    Usage:
        controls = ControlsManager(renderer)
        controls.bind(
            on_restart=my_restart_fn,
            on_screenshot=my_screenshot_fn,
            on_exit=my_exit_fn,
        )
    """

    def __init__(self, renderer: TurtleRenderer) -> None:
        self._renderer = renderer
        self._cfg = CONFIG.controls
        self._context: RenderContext = renderer.get_context()

        self._on_restart: RestartCallback | None = None
        self._on_screenshot: ScreenshotCallback | None = None
        self._on_exit: ExitCallback | None = None

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def bind(
        self,
        on_restart: RestartCallback | None = None,
        on_screenshot: ScreenshotCallback | None = None,
        on_exit: ExitCallback | None = None,
    ) -> None:
        """
        Register key bindings on the renderer's screen.

        Args:
            on_restart: Called when 'R' is pressed. Typically re-runs
                the rendering pipeline from main.py.
            on_screenshot: Called when 'S' is pressed. Typically
                delegates to recorder.py's screenshot capture.
            on_exit: Called when 'Esc' is pressed, after pause state is
                cleared. Typically closes the window / stops the app.
        """
        self._on_restart = on_restart
        self._on_screenshot = on_screenshot
        self._on_exit = on_exit

        screen = self._context.screen
        screen.listen()

        screen.onkey(self._toggle_pause, self._cfg.key_pause)
        screen.onkey(self._handle_restart, self._cfg.key_restart)
        screen.onkey(self._handle_exit, self._cfg.key_exit)
        screen.onkey(self._speed_up, self._cfg.key_speed_up)
        screen.onkey(self._speed_down, self._cfg.key_speed_down)
        screen.onkey(self._handle_screenshot, self._cfg.key_screenshot)

        logger.info(
            "Controls bound: pause=%s restart=%s exit=%s speed_up=%s "
            "speed_down=%s screenshot=%s",
            self._cfg.key_pause,
            self._cfg.key_restart,
            self._cfg.key_exit,
            self._cfg.key_speed_up,
            self._cfg.key_speed_down,
            self._cfg.key_screenshot,
        )

    # ------------------------------------------------------------------ #
    # Pause / resume
    # ------------------------------------------------------------------ #

    def _toggle_pause(self) -> None:
        self._context.is_paused = not self._context.is_paused
        state = "paused" if self._context.is_paused else "resumed"
        logger.info("Rendering %s", state)

    # ------------------------------------------------------------------ #
    # Restart
    # ------------------------------------------------------------------ #

    def _handle_restart(self) -> None:
        logger.info("Restart requested")
        self._context.is_paused = False
        self._renderer.clear()
        if self._on_restart is not None:
            self._on_restart()

    # ------------------------------------------------------------------ #
    # Exit
    # ------------------------------------------------------------------ #

    def _handle_exit(self) -> None:
        logger.info("Exit requested")
        self._context.is_paused = False
        if self._on_exit is not None:
            self._on_exit()
        else:
            # Default behavior: close the Turtle window.
            try:
                self._context.screen.bye()
            except Exception:  # noqa: BLE001 - window may already be closed
                pass

    # ------------------------------------------------------------------ #
    # Speed adjustment
    # ------------------------------------------------------------------ #

    def _speed_up(self) -> None:
        cfg = CONFIG.renderer
        new_multiplier = self._context.speed_multiplier + (cfg.fps_step / cfg.default_fps)
        max_multiplier = cfg.max_fps / cfg.default_fps
        self._context.speed_multiplier = min(new_multiplier, max_multiplier)
        logger.info("Speed increased: multiplier=%.2f", self._context.speed_multiplier)

    def _speed_down(self) -> None:
        cfg = CONFIG.renderer
        new_multiplier = self._context.speed_multiplier - (cfg.fps_step / cfg.default_fps)
        min_multiplier = cfg.min_fps / cfg.default_fps
        self._context.speed_multiplier = max(new_multiplier, min_multiplier)
        logger.info("Speed decreased: multiplier=%.2f", self._context.speed_multiplier)

    # ------------------------------------------------------------------ #
    # Screenshot
    # ------------------------------------------------------------------ #

    def _handle_screenshot(self) -> None:
        logger.info("Screenshot requested")
        if self._on_screenshot is not None:
            self._on_screenshot()
        else:
            logger.warning("No screenshot handler registered; ignoring 'S' key")