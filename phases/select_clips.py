"""
Phase 6: Greedy Selection.

Two-round selection:
  Round 1: Rare-class coverage (ensure each rare class has representation)
  Round 2: Score-ranked fill (top-scoring clips, respecting overlap/per-seq limits)
"""

from __future__ import annotations

import logging
from collections import Counter

from config import (
    MAX_CLIPS_PER_SEQ,
    RARE_CLASSES,
    TARGET_CLIPS,
    THING_CLASSES,
)
from data_structures import CandidateClip

logger = logging.getLogger(__name__)


def _temporal_overlap(a: CandidateClip, b: CandidateClip) -> float:
    """Compute temporal overlap ratio between two clips (from same sequence)."""
    overlap_start = max(a.start_frame, b.start_frame)
    overlap_end = min(a.end_frame, b.end_frame)
    overlap = max(0, overlap_end - overlap_start)
    min_duration = min(a.duration_frames, b.duration_frames)
    return overlap / min_duration if min_duration > 0 else 0.0


def _classes_in_clip(clip: CandidateClip) -> set[int]:
    """Get all thing classes participating in significant interactions."""
    classes: set[int] = set()
    for ixn in clip.interactions:
        if ixn.is_significant:
            classes.add(ixn.class_a)
            classes.add(ixn.class_b)
    return classes


def select_clips(candidates: list[CandidateClip],
                 target: int | None = None,
                 max_per_seq: int | None = None) -> list[CandidateClip]:
    """
    Greedy clip selection with rare-class coverage and diversity constraints.

    Parameters
    ----------
    candidates : scored and sorted candidate clips (all sequences)
    target : target number of clips (default: TARGET_CLIPS)
    max_per_seq : max clips per sequence (default: MAX_CLIPS_PER_SEQ)

    Returns
    -------
    list of selected CandidateClip
    """
    target = target or TARGET_CLIPS
    max_per_seq = max_per_seq or MAX_CLIPS_PER_SEQ

    selected: list[CandidateClip] = []
    used_ids: set[str] = set()  # clip_id dedup
    seq_counts: Counter[str] = Counter()
    covered_classes: set[int] = set()

    # ── Round 1: Rare-Class Coverage ──────────────────────────
    for rare_cls in RARE_CLASSES:
        if rare_cls in covered_classes:
            continue

        # Find best-scoring candidate containing this rare class
        best: CandidateClip | None = None
        for c in candidates:
            if c.clip_id in used_ids:
                continue
            clip_classes = _classes_in_clip(c)
            if rare_cls in clip_classes:
                if best is None or c.score > best.score:
                    best = c

        if best is not None:
            selected.append(best)
            used_ids.add(best.clip_id)
            seq_counts[best.sequence] += 1
            covered_classes.update(_classes_in_clip(best))
            logger.info("Round 1: selected %s for rare class %s (%s), score=%.1f",
                        best.clip_id, rare_cls,
                        THING_CLASSES.get(rare_cls, "?"), best.score)

    logger.info("Round 1 complete: %d clips selected, %d rare classes covered",
                len(selected), len(covered_classes & RARE_CLASSES))

    # ── Round 2: Score-Ranked Fill ────────────────────────────
    remaining = sorted(
        [c for c in candidates if c.clip_id not in used_ids],
        key=lambda c: c.score,
        reverse=True,
    )

    for candidate in remaining:
        if len(selected) >= target:
            break

        # Skip if too much temporal overlap with already-selected clip from same seq
        same_seq_selected = [s for s in selected if s.sequence == candidate.sequence]
        if any(_temporal_overlap(candidate, s) > 0.3 for s in same_seq_selected):
            continue

        # Skip if sequence already at max
        if seq_counts[candidate.sequence] >= max_per_seq:
            continue

        selected.append(candidate)
        used_ids.add(candidate.clip_id)
        seq_counts[candidate.sequence] += 1

    logger.info("Round 2 complete: %d total clips selected", len(selected))

    # ── Handle under-selection ────────────────────────────────
    if len(selected) < target:
        logger.warning(
            "Only selected %d / %d clips. Consider relaxing MAX_CLIPS_PER_SEQ "
            "or lowering SIGNIFICANCE_THRESHOLD.",
            len(selected), target,
        )

    return selected


def generate_report(selected: list[CandidateClip]) -> dict:
    """Generate validation report for the selection."""
    if not selected:
        return {"total_clips": 0}

    all_classes: Counter[str] = Counter()
    rare_counter: Counter[str] = Counter()
    motion_counter: Counter[str] = Counter()

    for clip in selected:
        for ixn in clip.interactions:
            if ixn.is_significant:
                all_classes[THING_CLASSES.get(ixn.class_a, str(ixn.class_a))] += 1
                all_classes[THING_CLASSES.get(ixn.class_b, str(ixn.class_b))] += 1
                motion_counter[ixn.motion_type] += 1
                if ixn.class_a in RARE_CLASSES:
                    rare_counter[THING_CLASSES.get(ixn.class_a, str(ixn.class_a))] += 1
                if ixn.class_b in RARE_CLASSES:
                    rare_counter[THING_CLASSES.get(ixn.class_b, str(ixn.class_b))] += 1

    report = {
        "total_clips": len(selected),
        "total_duration_s": round(sum(c.duration_s for c in selected), 1),
        "avg_duration_s": round(sum(c.duration_s for c in selected) / len(selected), 2),
        "avg_score": round(sum(c.score for c in selected) / len(selected), 1),
        "min_score": round(min(c.score for c in selected), 1),
        "max_score": round(max(c.score for c in selected), 1),
        "sequences_used": len(set(c.sequence for c in selected)),
        "sequences_total": 47,
        "thing_class_coverage": dict(all_classes.most_common()),
        "rare_class_coverage": dict(rare_counter.most_common()),
        "motion_type_distribution": dict(motion_counter.most_common()),
        "clips_per_sequence": dict(Counter(c.sequence for c in selected).most_common()),
    }

    logger.info("Selection report: %d clips, %.1f s total, avg score %.1f",
                report["total_clips"], report["total_duration_s"], report["avg_score"])
    return report
