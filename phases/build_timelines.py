"""
Phase 1: Build Instance Timelines.

Groups per-frame bounding boxes into per-instance trajectories and computes
mean speed (normalized by scan step).
"""

from __future__ import annotations

import logging
from collections import defaultdict
from math import hypot

from config import SCAN_STEP
from data_structures import BBox, InstanceTimeline
from phases.parse_bb import FrameBBoxes

logger = logging.getLogger(__name__)

# Type alias
SeqTimelines = dict[int, InstanceTimeline]   # inst_id -> InstanceTimeline


def build_timelines(frame_bboxes: FrameBBoxes) -> SeqTimelines:
    """
    Build instance timelines from parsed frame data.

    Parameters
    ----------
    frame_bboxes : dict  frame_num -> [BBox, ...]

    Returns
    -------
    dict  inst_id -> InstanceTimeline
    """
    # Collect trajectory points grouped by instance
    inst_points: dict[int, list[tuple[int, float, float]]] = defaultdict(list)
    inst_class: dict[int, int] = {}

    for frame_num in sorted(frame_bboxes.keys()):
        for bbox in frame_bboxes[frame_num]:
            inst_points[bbox.inst_id].append((frame_num, bbox.cx, bbox.cy))
            inst_class[bbox.inst_id] = bbox.class_id  # last seen class wins

    timelines: SeqTimelines = {}
    for inst_id, points in inst_points.items():
        points.sort(key=lambda p: p[0])
        first_frame = points[0][0]
        last_frame = points[-1][0]

        # Compute mean speed (pixels/frame), normalized by scan step
        mean_speed = _compute_mean_speed(points)

        timelines[inst_id] = InstanceTimeline(
            inst_id=inst_id,
            class_id=inst_class[inst_id],
            first_frame=first_frame,
            last_frame=last_frame,
            trajectory=points,
            mean_speed=mean_speed,
        )

    logger.info("Built %d instance timelines", len(timelines))
    return timelines


def _compute_mean_speed(points: list[tuple[int, float, float]]) -> float:
    """
    Mean displacement per frame between consecutive trajectory points.

    Since L1 sampling is every SCAN_STEP frames, we normalize:
        speed = raw_displacement / frame_gap
    """
    if len(points) < 2:
        return 0.0

    total_speed = 0.0
    n_pairs = 0
    for i in range(len(points) - 1):
        f1, cx1, cy1 = points[i]
        f2, cx2, cy2 = points[i + 1]
        frame_gap = f2 - f1
        if frame_gap <= 0:
            continue
        displacement = hypot(cx2 - cx1, cy2 - cy1)
        total_speed += displacement / frame_gap
        n_pairs += 1

    return total_speed / n_pairs if n_pairs > 0 else 0.0
