"""Exact parallel centre-fibre E-step backend for aligned GFL-MPE."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path
import os

import numpy as np


@dataclass(frozen=True)
class _GroupedPlan:
    source_observation_pointer: int
    source_center_pointer: int
    row_count: int
    observation_sorted: np.ndarray
    center_sorted: np.ndarray
    original_index_sorted: np.ndarray
    group_starts: np.ndarray
    group_count: int
    maximum_group_size: int


def _pointer(value: np.ndarray) -> int:
    return int(value.__array_interface__["data"][0])


def _make_plan(observation: np.ndarray, center: np.ndarray) -> _GroupedPlan:
    order = np.argsort(center, kind="stable")
    observed_sorted = np.ascontiguousarray(observation[order], dtype=np.float64)
    center_sorted = np.ascontiguousarray(center[order], dtype=np.int64)
    original = np.ascontiguousarray(order, dtype=np.int64)
    if center_sorted.size:
        starts = np.r_[0, 1 + np.flatnonzero(center_sorted[1:] != center_sorted[:-1])]
        ends = np.r_[starts[1:], center_sorted.size]
        group_starts = np.ascontiguousarray(
            np.r_[starts, center_sorted.size], dtype=np.int64
        )
        maximum_group_size = int(np.max(ends - starts))
        group_count = int(starts.size)
    else:
        group_starts = np.zeros(1, dtype=np.int64)
        maximum_group_size = 0
        group_count = 0
    return _GroupedPlan(
        source_observation_pointer=_pointer(observation),
        source_center_pointer=_pointer(center),
        row_count=int(observation.size),
        observation_sorted=observed_sorted,
        center_sorted=center_sorted,
        original_index_sorted=original,
        group_starts=group_starts,
        group_count=group_count,
        maximum_group_size=maximum_group_size,
    )
