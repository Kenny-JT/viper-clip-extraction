"""
Phase 2: Detect Pairwise Interactions.

Sub-steps:
  2a. Frame-level proximity detection
  2b. Span construction + gap merging
  2c. Motion classification
  2d. Significance scoring
"""

from __future__ import annotations

import logging
from collections import defaultdict
from itertools import combinations
from math import hypot

import numpy as np

from config import (
    INFRASTRUCTURE_CLASSES,
    INTERACTION_MERGE_GAP,
    MIN_INTERACTION_FRAMES,
    MODIFIER_BOTTOM_EDGE,
    MODIFIER_DURATION_MAX,
    MODIFIER_DURATION_MIN,
    MODIFIER_PERSON,
    MODIFIER_STATIC,
    PERSON_CLASS,
    PROXIMITY_THRESHOLD_PX,
    SCAN_STEP,
    SIGNIFICANCE_THRESHOLD,
)
from data_structures import BBox, InstanceTimeline, InteractionSpan
from phases.parse_bb import FrameBBoxes
from phases.build_timelines import SeqTimelines

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────
# 2a. Frame-level proximity
# ──────────────────────────────────────────────────────

def bbox_edge_distance(a: BBox, b: BBox) -> float:
    """Minimum distance between bbox edges. 0 if overlapping."""
    dx = max(0.0, max(a.x1 - b.x2, b.x1 - a.x2))
    dy = max(0.0, max(a.y1 - b.y2, b.y1 - a.y2))
    return hypot(dx, dy)


def _is_infrastructure_pair(class_a: int, class_b: int) -> bool:
    """Both classes are static infrastructure -> skip."""
    return class_a in INFRASTRUCTURE_CLASSES and class_b in INFRASTRUCTURE_CLASSES


def _detect_proximity(frame_bboxes: FrameBBoxes) -> dict[tuple[int, int], list[tuple[int, float]]]:
    """
    For each frame, find all bbox pairs within proximity threshold.

    Returns
    -------
    dict  (inst_a, inst_b) -> [(frame_num, distance), ...]
        Keys are ordered so inst_a < inst_b.
    """
    pair_frames: dict[tuple[int, int], list[tuple[int, float]]] = defaultdict(list)

    for frame_num in sorted(frame_bboxes.keys()):
        bboxes = frame_bboxes[frame_num]
        for a, b in combinations(bboxes, 2):
            # Skip infrastructure-infrastructure pairs
            if _is_infrastructure_pair(a.class_id, b.class_id):
                continue

            dist = bbox_edge_distance(a, b)
            if dist < PROXIMITY_THRESHOLD_PX:
                key = (min(a.inst_id, b.inst_id), max(a.inst_id, b.inst_id))
                pair_frames[key].append((frame_num, dist))

    return pair_frames


# ──────────────────────────────────────────────────────
# 2b. Span construction + gap merging
# ──────────────────────────────────────────────────────

def _build_raw_spans(frames_dists: list[tuple[int, float]]) -> list[tuple[int, int, float]]:
    """
    Group proximity detections into consecutive runs.

    Allows gaps up to SCAN_STEP + 1 (since L1 samples every 5th frame).

    Returns list of (start_frame, end_frame, mean_distance).
    """
    if not frames_dists:
        return []

    frames_dists.sort(key=lambda x: x[0])
    max_gap = SCAN_STEP + 1

    spans: list[tuple[int, int, float]] = []
    span_start = frames_dists[0][0]
    span_end = frames_dists[0][0]
    dists = [frames_dists[0][1]]

    for frame_num, dist in frames_dists[1:]:
        if frame_num - span_end <= max_gap:
            span_end = frame_num
            dists.append(dist)
        else:
            spans.append((span_start, span_end, sum(dists) / len(dists)))
            span_start = frame_num
            span_end = frame_num
            dists = [dist]

    spans.append((span_start, span_end, sum(dists) / len(dists)))
    return spans


def _merge_spans(spans: list[tuple[int, int, float]]) -> list[tuple[int, int, float]]:
    """Merge spans separated by <= INTERACTION_MERGE_GAP (30 frames = 2s)."""
    if not spans:
        return []

    merged: list[tuple[int, int, float]] = [spans[0]]
    for start, end, avg_d in spans[1:]:
        prev_start, prev_end, prev_d = merged[-1]
        if start - prev_end <= INTERACTION_MERGE_GAP:
            # Weighted average of distances
            prev_dur = prev_end - prev_start + 1
            cur_dur = end - start + 1
            new_d = (prev_d * prev_dur + avg_d * cur_dur) / (prev_dur + cur_dur)
            merged[-1] = (prev_start, end, new_d)
        else:
            merged.append((start, end, avg_d))

    return merged


# ──────────────────────────────────────────────────────
# 2c. Motion classification
# ──────────────────────────────────────────────────────

def _classify_motion(timeline_a: InstanceTimeline, timeline_b: InstanceTimeline,
                     start: int, end: int) -> str:
    """
    Classify relative motion between two instances in [start, end].

    Returns one of: approaching, receding, parallel, crossing, static.
    """
    # Extract center positions for both instances within the span
    pts_a = {f: (cx, cy) for f, cx, cy in timeline_a.trajectory if start <= f <= end}
    pts_b = {f: (cx, cy) for f, cx, cy in timeline_b.trajectory if start <= f <= end}

    common_frames = sorted(set(pts_a.keys()) & set(pts_b.keys()))
    if len(common_frames) < 2:
        # Not enough data points — fall back to static check
        if timeline_a.is_static() and timeline_b.is_static():
            return "static"
        return "crossing"  # default for insufficient data

    # Compute distance series
    distances = []
    for f in common_frames:
        ax, ay = pts_a[f]
        bx, by = pts_b[f]
        distances.append(hypot(bx - ax, by - ay))

    # Linear regression on distance vs time index
    x = np.arange(len(distances), dtype=np.float64)
    y = np.array(distances, dtype=np.float64)
    if len(x) >= 2:
        slope = float(np.polyfit(x, y, 1)[0])
    else:
        slope = 0.0

    # Normalize slope by frame gap (L1 step)
    avg_gap = (common_frames[-1] - common_frames[0]) / max(1, len(common_frames) - 1)
    slope_per_frame = slope / max(1.0, avg_gap)

    if slope_per_frame < -1.5:
        return "approaching"
    elif slope_per_frame > 1.5:
        return "receding"
    else:
        # Both static?
        if timeline_a.is_static() and timeline_b.is_static():
            return "static"

        # Check direction vectors for parallel vs crossing
        dirs_a = _direction_vectors(pts_a, common_frames)
        dirs_b = _direction_vectors(pts_b, common_frames)
        if dirs_a is not None and dirs_b is not None:
            cos_sim = _cosine_similarity(dirs_a, dirs_b)
            if cos_sim > 0.7:
                return "parallel"

        return "crossing"


def _direction_vectors(pts: dict[int, tuple[float, float]],
                       frames: list[int]) -> np.ndarray | None:
    """Compute mean direction vector from trajectory points."""
    if len(frames) < 2:
        return None
    dx_total, dy_total = 0.0, 0.0
    count = 0
    for i in range(len(frames) - 1):
        f1, f2 = frames[i], frames[i + 1]
        if f1 in pts and f2 in pts:
            dx_total += pts[f2][0] - pts[f1][0]
            dy_total += pts[f2][1] - pts[f1][1]
            count += 1
    if count == 0:
        return None
    return np.array([dx_total / count, dy_total / count])


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two 2D direction vectors."""
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a < 1e-9 or norm_b < 1e-9:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


# ──────────────────────────────────────────────────────
# 2d. Significance scoring
# ──────────────────────────────────────────────────────

def _compute_significance(span_start: int, span_end: int,
                          class_a: int, class_b: int,
                          motion_type: str,
                          timeline_a: InstanceTimeline,
                          timeline_b: InstanceTimeline,
                          frame_bboxes: FrameBBoxes) -> float:
    """Multiplicative significance score for an interaction span."""
    score = 1.0
    duration = span_end - span_start

    # Motion modifier: static interactions less interesting
    if motion_type == "static":
        score *= MODIFIER_STATIC

    # Person modifier: person interactions more interesting
    if class_a == PERSON_CLASS or class_b == PERSON_CLASS:
        score *= MODIFIER_PERSON

    # Visibility modifier: bottom-edge instances partially occluded
    a_bottom = False
    b_bottom = False
    for frame_num in range(span_start, span_end + 1, max(1, SCAN_STEP)):
        if frame_num in frame_bboxes:
            for bbox in frame_bboxes[frame_num]:
                if bbox.inst_id == timeline_a.inst_id and bbox.is_bottom_edge:
                    a_bottom = True
                if bbox.inst_id == timeline_b.inst_id and bbox.is_bottom_edge:
                    b_bottom = True
            if a_bottom or b_bottom:
                break
    if a_bottom or b_bottom:
        score *= MODIFIER_BOTTOM_EDGE

    # Duration modifier: longer interactions more significant
    t = (duration - MIN_INTERACTION_FRAMES) / 25.0  # 0..1 over ~25 frames
    t = min(1.0, max(0.0, t))
    duration_mod = MODIFIER_DURATION_MIN + (MODIFIER_DURATION_MAX - MODIFIER_DURATION_MIN) * t
    score *= duration_mod

    return score


# ──────────────────────────────────────────────────────
# Main entry point
# ──────────────────────────────────────────────────────

def detect_interactions(frame_bboxes: FrameBBoxes,
                        timelines: SeqTimelines) -> list[InteractionSpan]:
    """
    Full Phase 2: detect, merge, classify, and score all interactions.

    Returns list of InteractionSpan (both significant and not).
    """
    # 2a: proximity detection
    pair_frames = _detect_proximity(frame_bboxes)
    logger.info("Found %d instance pairs with proximity events", len(pair_frames))

    interaction_spans: list[InteractionSpan] = []

    for (inst_a, inst_b), frames_dists in pair_frames.items():
        tl_a = timelines.get(inst_a)
        tl_b = timelines.get(inst_b)
        if tl_a is None or tl_b is None:
            continue

        # 2b: build spans + merge
        raw_spans = _build_raw_spans(frames_dists)
        merged_spans = _merge_spans(raw_spans)

        # Filter by minimum duration
        merged_spans = [(s, e, d) for s, e, d in merged_spans
                        if (e - s) >= MIN_INTERACTION_FRAMES]

        for span_start, span_end, avg_dist in merged_spans:
            # 2c: motion classification
            motion_type = _classify_motion(tl_a, tl_b, span_start, span_end)

            # 2d: significance scoring
            significance = _compute_significance(
                span_start, span_end,
                tl_a.class_id, tl_b.class_id,
                motion_type, tl_a, tl_b, frame_bboxes,
            )
            is_sig = significance >= SIGNIFICANCE_THRESHOLD

            interaction_spans.append(InteractionSpan(
                inst_a=inst_a,
                inst_b=inst_b,
                class_a=tl_a.class_id,
                class_b=tl_b.class_id,
                start_frame=span_start,
                end_frame=span_end,
                motion_type=motion_type,
                avg_distance=avg_dist,
                significance=significance,
                is_significant=is_sig,
            ))

    n_sig = sum(1 for s in interaction_spans if s.is_significant)
    logger.info("Detected %d interaction spans (%d significant)",
                len(interaction_spans), n_sig)
    return interaction_spans
