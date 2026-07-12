"""
vectorize.py

Converts a binary edge map into simplified vector paths suitable for
Turtle animation.

Responsibilities:
    - Extract contours from the edge map via OpenCV
    - Filter out noise (tiny/short contours)
    - Simplify each contour's curve using Douglas-Peucker approximation
    - Emit a list of Path objects, each a sequence of (x, y) points,
      ready to be JSON-serialized or handed to optimize.py

This module makes no assumptions about image subject matter — it
operates purely on pixel geometry.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, asdict
from pathlib import Path as FilePath

import cv2
import numpy as np
from numpy.typing import NDArray
from skimage.measure import approximate_polygon

from config import CONFIG

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class VectorPath:
    """
    A single simplified stroke path.

    Attributes:
        points: Ordered list of (x, y) pixel coordinates forming the path.
        length: Cumulative Euclidean arc length of the path, in pixels.
    """

    points: list[tuple[float, float]]
    length: float

    def to_dict(self) -> dict:
        """Serialize to a plain dict for JSON export."""
        return {"points": self.points, "length": self.length}


class Vectorizer:
    """
    Extracts and simplifies vector paths from a binary edge map.

    Usage:
        vectorizer = Vectorizer()
        paths = vectorizer.extract_paths(edge_map)
        vectorizer.save_paths_json(paths, Path("output/paths.json"))
    """

    _RETRIEVAL_MODES = {
        "LIST": cv2.RETR_LIST,
        "EXTERNAL": cv2.RETR_EXTERNAL,
        "TREE": cv2.RETR_TREE,
    }

    _APPROX_MODES = {
        "SIMPLE": cv2.CHAIN_APPROX_SIMPLE,
        "NONE": cv2.CHAIN_APPROX_NONE,
    }

    def __init__(self) -> None:
        self._cfg = CONFIG.vectorize

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def extract_paths(self, edges: NDArray[np.uint8]) -> list[VectorPath]:
        """
        Run the full vectorization pipeline on a binary edge map.

        Args:
            edges: Binary (0/255) edge map, typically from
                ImagePreprocessor.process().edges

        Returns:
            A list of simplified VectorPath objects, filtered of noise.
        """
        raw_contours = self._find_contours(edges)
        logger.info("Found %d raw contours", len(raw_contours))

        filtered = self._filter_contours(raw_contours)
        logger.info("%d contours remain after noise filtering", len(filtered))

        paths = [self._simplify_contour(contour) for contour in filtered]
        paths = [p for p in paths if p is not None]
        logger.info("%d vector paths after simplification", len(paths))

        return paths

    def save_paths_json(self, paths: list[VectorPath], output_path: FilePath) -> None:
        """
        Serialize a list of VectorPath objects to a JSON file.

        Args:
            paths: Paths produced by extract_paths() (or optimize.py).
            output_path: Destination file path, e.g. output/paths.json.
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "path_count": len(paths),
            "paths": [p.to_dict() if isinstance(p, VectorPath) else asdict(p) for p in paths],
        }
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        logger.info("Saved %d paths to '%s'", len(paths), output_path)

    @staticmethod
    def load_paths_json(input_path: FilePath) -> list[VectorPath]:
        """
        Load previously saved paths from a JSON file, reconstructing
        VectorPath objects. Useful for skipping preprocessing/vectorize
        on re-runs of the same image.
        """
        with input_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)

        paths: list[VectorPath] = []
        for entry in payload["paths"]:
            points = [tuple(pt) for pt in entry["points"]]
            paths.append(VectorPath(points=points, length=entry["length"]))
        return paths

    # ------------------------------------------------------------------ #
    # Contour extraction
    # ------------------------------------------------------------------ #

    def _find_contours(self, edges: NDArray[np.uint8]) -> list[NDArray[np.int32]]:
        """Extract raw contours from the binary edge map via OpenCV."""
        retrieval_mode = self._RETRIEVAL_MODES[self._cfg.retrieval_mode]
        approx_mode = self._APPROX_MODES[self._cfg.approx_mode]

        contours, _hierarchy = cv2.findContours(edges, retrieval_mode, approx_mode)
        return list(contours)

    # ------------------------------------------------------------------ #
    # Noise filtering
    # ------------------------------------------------------------------ #

    def _filter_contours(
        self, contours: list[NDArray[np.int32]]
    ) -> list[NDArray[np.int32]]:
        """
        Drop contours that are too short (in point count) or too small
        (in arc length) to represent a meaningful stroke — these are
        typically noise from denoising artifacts or JPEG compression.
        """
        filtered: list[NDArray[np.int32]] = []
        for contour in contours:
            if len(contour) < self._cfg.min_contour_points:
                continue
            arc_length = cv2.arcLength(contour, closed=False)
            if arc_length < self._cfg.min_contour_length:
                continue
            filtered.append(contour)
        return filtered

    # ------------------------------------------------------------------ #
    # Curve simplification
    # ------------------------------------------------------------------ #

    def _simplify_contour(self, contour: NDArray[np.int32]) -> VectorPath | None:
        """
        Simplify a single contour using Douglas-Peucker approximation
        (via skimage), reducing point count while preserving shape.

        Returns:
            A VectorPath, or None if the contour collapses to fewer
            than 2 points after simplification (degenerate case).
        """
        # cv2 contours have shape (N, 1, 2) — squeeze to (N, 2)
        points_2d = contour.reshape(-1, 2).astype(np.float64)

        simplified = approximate_polygon(
            points_2d, tolerance=self._cfg.simplify_tolerance
        )

        if len(simplified) < 2:
            return None

        length = self._compute_arc_length(simplified)
        point_tuples = [(float(x), float(y)) for x, y in simplified]

        return VectorPath(points=point_tuples, length=length)

    @staticmethod
    def _compute_arc_length(points: NDArray[np.float64]) -> float:
        """Compute total Euclidean arc length of an ordered point sequence."""
        if len(points) < 2:
            return 0.0
        diffs = np.diff(points, axis=0)
        segment_lengths = np.sqrt((diffs ** 2).sum(axis=1))
        return float(segment_lengths.sum())