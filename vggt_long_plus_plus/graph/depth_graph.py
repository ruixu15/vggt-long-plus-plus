"""Joint local/auxiliary log-depth corrections at fixed window scales."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vggt_long_plus_plus.geometry.depth_alignment import (
    ContextKey,
    RegionEdge,
    RegionFactors,
)
from vggt_long_plus_plus.geometry.incremental_depth import RegionalDepthSystem


@dataclass(frozen=True)
class _EdgeBlock:
    source: np.ndarray
    target: np.ndarray
    weight: np.ndarray
    log_ratio: np.ndarray


class RegionalDepthGraph:
    """Relative layer observations with an area-weighted raw-shape prior."""

    def __init__(self):
        self.frames: dict[ContextKey, dict[int, slice]] = {}
        self._areas: list[np.ndarray] = []
        self._size = 0
        self._edges: dict[tuple[ContextKey, ContextKey], _EdgeBlock] = {}
        self.last_solution: np.ndarray | None = None
        self._solved_scales: dict[ContextKey, float] | None = None
        self._linear_system = None
        self._system_keys = None
        self._system_blocks = ()
        self._system_areas = ()

    def snapshot(self):
        """Share immutable observations, without sharing mutable solver state."""
        result = RegionalDepthGraph()
        result.frames = self.frames.copy()
        result._areas = self._areas.copy()
        result._size = self._size
        result._edges = self._edges.copy()
        return result

    def adopt_observations(self, snapshot):
        """Advance a worker's graph to a producer snapshot, retaining its solution."""
        if (
            self._size != snapshot._size
            or len(self._areas) != len(snapshot._areas)
            or any(a is not b for a, b in zip(self._areas, snapshot._areas))
            or self._edges.keys() != snapshot._edges.keys()
            or any(
                self._edges[key] is not value for key, value in snapshot._edges.items()
            )
        ):
            self._solved_scales = None
        if self.last_solution is not None and (
            self._size > snapshot._size
            or any(
                snapshot.frames.get(key) != frames
                for key, frames in self.frames.items()
            )
        ):
            self.last_solution = None
        self.frames = snapshot.frames
        self._areas = snapshot._areas
        self._size = snapshot._size
        self._edges = snapshot._edges

    def add_window(self, window: RegionFactors) -> None:
        self._solved_scales = None
        frames = self.frames[window.key] = {}
        for frame, areas in window.frames.items():
            frames[frame] = slice(self._size, self._size + len(areas))
            self._size += len(areas)
            areas = np.array(areas, dtype=np.float64, copy=True)
            areas.flags.writeable = False
            self._areas.append(areas)
        grouped: dict[tuple[ContextKey, ContextKey], list[RegionEdge]] = {}
        for edge in window.edges:
            grouped.setdefault((edge.source[0], edge.target[0]), []).append(edge)
        # Every edge arrives with its newest endpoint's window. Pack immutable
        # observations once; scale changes only update a scalar per window pair.
        for key, edges in grouped.items():
            self._edges[key] = _EdgeBlock(
                np.fromiter(
                    (
                        self.frames[e.source[0]][e.source[1]].start + e.source[2] - 1
                        for e in edges
                    ),
                    dtype=np.intp,
                    count=len(edges),
                ),
                np.fromiter(
                    (
                        self.frames[e.target[0]][e.target[1]].start + e.target[2] - 1
                        for e in edges
                    ),
                    dtype=np.intp,
                    count=len(edges),
                ),
                np.fromiter(
                    (e.weight for e in edges), dtype=np.float64, count=len(edges)
                ),
                np.fromiter(
                    (e.log_ratio for e in edges), dtype=np.float64, count=len(edges)
                ),
            )

    def solve(
        self, scales: dict[ContextKey, float]
    ) -> dict[int, dict[int, np.ndarray]]:
        """Return depth corrections for local chunks whose coefficients changed."""
        scales = {key: scales[key] for key in self.frames if key in scales}
        if scales == self._solved_scales:
            return {}
        areas = np.concatenate(self._areas) if self._areas else np.empty(0)
        edges = [
            (key, block)
            for key, block in self._edges.items()
            if key[0] in scales and key[1] in scales
        ]
        system_keys = tuple(key for key, _ in edges)
        blocks = tuple(block for _, block in edges)
        previous_count = len(self._system_blocks)
        extendable = self._linear_system is not None and (
            self._system_keys == system_keys[:previous_count]
            and len(blocks) >= previous_count
            and all(a is b for a, b in zip(self._system_blocks, blocks))
            and len(self._areas) >= len(self._system_areas)
            and all(a is b for a, b in zip(self._system_areas, self._areas))
        )
        rebuild = not extendable
        extend = extendable and (
            len(areas) != len(self._linear_system.diagonal)
            or len(blocks) != previous_count
        )
        if rebuild or extend:
            added = blocks if rebuild else blocks[previous_count:]
            source = (
                np.concatenate([b.source for b in added])
                if added
                else np.empty(0, dtype=np.intp)
            )
            target = (
                np.concatenate([b.target for b in added])
                if added
                else np.empty(0, dtype=np.intp)
            )
            weight = np.concatenate([b.weight for b in added]) if added else np.empty(0)
            if rebuild:
                self._linear_system = RegionalDepthSystem(areas, source, target, weight)
            else:
                self._linear_system.extend(
                    areas[len(self._linear_system.diagonal) :], source, target, weight
                )
            self._system_keys, self._system_blocks = system_keys, blocks
            self._system_areas = tuple(self._areas)
        if edges:
            delta = np.concatenate(
                [block.log_ratio + scales[a] - scales[b] for (a, b), block in edges]
            )
        else:
            delta = np.empty(0)
        initial = (
            None
            if self.last_solution is None
            else np.pad(self.last_solution, (0, len(areas) - len(self.last_solution)))
        )
        state = self._linear_system.solve(delta, initial)
        updated = {}
        for (kind, chunk_id), frames in self.frames.items():
            if kind != "local":
                continue
            changed = self.last_solution is None or any(
                section.stop > len(self.last_solution)
                or not np.array_equal(state[section], self.last_solution[section])
                for section in frames.values()
            )
            if changed:
                updated[chunk_id] = {
                    frame: np.r_[0.0, state[section]]
                    for frame, section in frames.items()
                }
        self.last_solution = state
        self._solved_scales = scales
        return updated
