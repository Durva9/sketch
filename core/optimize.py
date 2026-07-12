"""
optimize.py

Optimizes vector paths for efficient, natural-looking Turtle animation.

Responsibilities:
    - Merge paths whose endpoints are close together (fragments of the
      same visual stroke that contour extraction split apart)
    - Re-simplify merged paths to remove redundant points
    - Order paths via a greedy nearest-neighbor tour to minimize pen
      travel distance between strokes
    - Enforce a hard cap on total point count for performance safety

This module contains no image-processing logic — it operates purely
on the geometric path data produced by vectorize.py.
"""

from __future__ import annotations

import logging

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree
from skimage.measure import approximate_polygon

from config import CONFIG
from core.vectorize import VectorPath, Vectorizer

logger = logging.getLogger(__name__)


class PathOptimizer:
    """
    Optimizes a list of VectorPath objects for rendering.

    Usage:
        optimizer = PathOptimizer()
        optimized = optimizer.optimize(paths)
    """

    def __init__(self) -> None:
        self._cfg = CONFIG.optimize

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def optimize(self, paths: list[VectorPath]) -> list[VectorPath]:
        """
        Run the full optimization pipeline.

        Args:
            paths: Raw simplified paths from Vectorizer.extract_paths().

        Returns:
            Optimized, ordered list of VectorPath objects ready for
            renderer.py.
        """
        working = self._filter_min_points(paths)
        logger.info("%d paths remain after min-point filtering", len(working))

        working = self._merge_paths(working)
        logger.info("%d paths remain after merging", len(working))

        working = self._resimplify_paths(working)

        working = self._order_nearest_neighbor(working)
        logger.info("Paths ordered via nearest-neighbor tour")

        working = self._enforce_point_cap(working)
        total_points = sum(len(p.points) for p in working)
        logger.info(
            "Optimization complete: %d paths, %d total points",
            len(working),
            total_points,
        )
        return working

    # ------------------------------------------------------------------ #
    # Min-point filtering
    # ------------------------------------------------------------------ #

    def _filter_min_points(self, paths: list[VectorPath]) -> list[VectorPath]:
        """Drop paths with fewer points than min_path_points."""
        return [p for p in paths if len(p.points) >= self._cfg.min_path_points]

    # ------------------------------------------------------------------ #
    # Merging
    # ------------------------------------------------------------------ #

    def _merge_paths(self, paths: list[VectorPath]) -> list[VectorPath]:
        """
        Merge paths whose endpoints lie within merge_distance_threshold
        of each other. Uses a KDTree over all path endpoints for
        efficient nearest-neighbor lookup, so this scales to thousands
        of paths without an O(n^2) scan.

        A single greedy pass: each path attempts to extend its tail by
        finding the closest available endpoint of another path, merging
        repeatedly until no more merges are possible or the chain closes.
        """
        if len(paths) <= 1:
            return paths

        chains: list[list[tuple[float, float]]] = [list(p.points) for p in paths]
        active = list(range(len(chains)))
        threshold = self._cfg.merge_distance_threshold

        merged_any = True
        while merged_any and len(active) > 1:
            merged_any = False
            endpoints, owners = self._build_endpoint_index(chains, active)
            if len(endpoints) < 2:
                break
            tree = cKDTree(endpoints)

            consumed: set[int] = set()
            new_active: list[int] = []

            for chain_idx in active:
                if chain_idx in consumed:
                    continue

                chain = chains[chain_idx]
                tail = np.array(chain[-1])
                distance, neighbor_idx = tree.query(tail, k=2)  # k=2: skip self-match

                match = self._resolve_merge_candidate(
                    distance, neighbor_idx, owners, chain_idx, threshold, consumed
                )

                if match is not None:
                    other_idx, reverse = match
                    other_chain = chains[other_idx]
                    if reverse:
                        other_chain = list(reversed(other_chain))
                    chains[chain_idx] = chain + other_chain
                    consumed.add(other_idx)
                    merged_any = True

                new_active.append(chain_idx)

            active = [idx for idx in new_active if idx not in consumed]

        return [
            VectorPath(points=chains[idx], length=self._arc_length(chains[idx]))
            for idx in active
        ]

    def _build_endpoint_index(
        self, chains: list[list[tuple[float, float]]], active: list[int]
    ) -> tuple[NDArray[np.float64], list[tuple[int, bool]]]:
        """
        Build a flat array of endpoints (start + end of each active chain)
        alongside an owner list mapping each row back to (chain_idx, is_start).
        """
        endpoints: list[tuple[float, float]] = []
        owners: list[tuple[int, bool]] = []
        for idx in active:
            chain = chains[idx]
            endpoints.append(chain[0])
            owners.append((idx, True))
            endpoints.append(chain[-1])
            owners.append((idx, False))
        return np.array(endpoints, dtype=np.float64), owners

    def _resolve_merge_candidate(
        self,
        distances: NDArray[np.float64],
        neighbor_indices: NDArray[np.int_],
        owners: list[tuple[int, bool]],
        current_chain_idx: int,
        threshold: float,
        consumed: set[int],
    ) -> tuple[int, bool] | None:
        """
        Given KDTree query results for a chain's tail point, find the
        closest valid merge candidate: a different, not-yet-consumed
        chain's endpoint within threshold distance.

        Returns:
            (other_chain_idx, reverse_other_chain) or None if no valid
            candidate exists.
        """
        for dist, owner_row in zip(distances, neighbor_indices):
            other_idx, is_start = owners[owner_row]
            if other_idx == current_chain_idx or other_idx in consumed:
                continue
            if dist > threshold:
                return None
            # If the matched endpoint is the *start* of the other chain,
            # it already connects head-to-tail correctly (no reverse needed).
            # If it's the *end*, we must reverse the other chain so its
            # matched point becomes first.
            reverse = not is_start
            return other_idx, reverse
        return None

    # ------------------------------------------------------------------ #
    # Re-simplification after merge
    # ------------------------------------------------------------------ #

    def _resimplify_paths(self, paths: list[VectorPath]) -> list[VectorPath]:
        """
        Run Douglas-Peucker simplification again on merged paths, since
        merging can introduce redundant near-collinear points at the
        junction between two formerly-separate paths.
        """
        tolerance = self._cfg.post_merge_simplify_tolerance
        result: list[VectorPath] = []

        for path in paths:
            if len(path.points) < 3:
                result.append(path)
                continue

            points_arr = np.array(path.points, dtype=np.float64)
            simplified = approximate_polygon(points_arr, tolerance=tolerance)

            if len(simplified) < 2:
                continue

            point_tuples = [(float(x), float(y)) for x, y in simplified]
            result.append(
                VectorPath(points=point_tuples, length=self._arc_length(point_tuples))
            )

        return result

    # ------------------------------------------------------------------ #
    # Nearest-neighbor ordering
    # ------------------------------------------------------------------ #

    def _order_nearest_neighbor(self, paths: list[VectorPath]) -> list[VectorPath]:
        """
        Greedily order paths to minimize total pen-travel distance
        between the end of one stroke and the start of the next.
        Each path may be reversed if its end point is closer to the
        current pen position than its start point.

        This is a classic greedy nearest-neighbor heuristic — not
        globally optimal (that's NP-hard, a TSP variant), but fast and
        visually effective for stroke ordering.
        """
        if len(paths) <= 1:
            return paths

        remaining = list(paths)
        ordered: list[VectorPath] = []

        current_pos = np.array(remaining[0].points[0], dtype=np.float64)

        while remaining:
            starts = np.array([p.points[0] for p in remaining], dtype=np.float64)
            ends = np.array([p.points[-1] for p in remaining], dtype=np.float64)

            dist_to_start = np.linalg.norm(starts - current_pos, axis=1)
            dist_to_end = np.linalg.norm(ends - current_pos, axis=1)

            best_start_idx = int(np.argmin(dist_to_start))
            best_end_idx = int(np.argmin(dist_to_end))

            if dist_to_start[best_start_idx] <= dist_to_end[best_end_idx]:
                chosen_idx = best_start_idx
                chosen_path = remaining.pop(chosen_idx)
            else:
                chosen_idx = best_end_idx
                chosen_path = remaining.pop(chosen_idx)
                chosen_path = VectorPath(
                    points=list(reversed(chosen_path.points)),
                    length=chosen_path.length,
                )

            ordered.append(chosen_path)
            current_pos = np.array(chosen_path.points[-1], dtype=np.float64)

        return ordered

    # ------------------------------------------------------------------ #
    # Point cap enforcement
    # ------------------------------------------------------------------ #

    def _enforce_point_cap(self, paths: list[VectorPath]) -> list[VectorPath]:
        """
        If total points exceed max_total_points, drop the shortest
        (least visually significant) paths until under the cap. This
        preserves major strokes/contours and sacrifices fine detail
        first, which degrades gracefully on very large/detailed images.
        """
        total_points = sum(len(p.points) for p in paths)
        if total_points <= self._cfg.max_total_points:
            return paths

        logger.warning(
            "Total points (%d) exceed cap (%d); dropping shortest paths",
            total_points,
            self._cfg.max_total_points,
        )

        # Sort by length descending, keep adding until the cap would be exceeded.
        by_length = sorted(paths, key=lambda p: p.length, reverse=True)
        kept: list[VectorPath] = []
        running_total = 0

        for path in by_length:
            point_count = len(path.points)
            if running_total + point_count > self._cfg.max_total_points:
                continue
            kept.append(path)
            running_total += point_count

        logger.info("Kept %d of %d paths after point-cap enforcement", len(kept), len(paths))
        return kept

    # ------------------------------------------------------------------ #
    # Shared helper
    # ------------------------------------------------------------------ #

    @staticmethod
    def _arc_length(points: list[tuple[float, float]]) -> float:
        """
        Compute arc length for a point sequence. Delegates to
        Vectorizer's implementation to avoid duplicating the same
        math in two modules.
        """
        arr = np.array(points, dtype=np.float64)
        return Vectorizer._compute_arc_length(arr)