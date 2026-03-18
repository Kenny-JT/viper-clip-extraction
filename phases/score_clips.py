"""
Phase 5: Score Candidate Clips.

Seven-dimensional scoring with rare-class bonus.
All sub-scores normalized to [0, 100] before weighting.
"""

from __future__ import annotations

import logging

from config import (
    RARE_CLASSES,
    RARE_CLASS_BONUS,
    W_CLASS_DIVERSITY,
    W_COMPLETENESS,
    W_DENSITY,
    W_LIFECYCLE,
    W_MOTION_DIVERSITY,
    W_PAIR_DIVERSITY,
    W_RICHNESS,
)
from data_structures import CandidateClip, InstanceTimeline
from phases.build_timelines import SeqTimelines

logger = logging.getLogger(__name__)


def score_clip(clip: CandidateClip, timelines: SeqTimelines) -> float:
    """
    Compute composite score for a candidate clip.

    Populates clip.score and clip.score_breakdown.
    Returns the total score.
    """
    interactions = [i for i in clip.interactions if i.is_significant]

    # ── 1. Richness (0-100) ──────────────────────────────────
    # Saturation at 8 complete interactions.
    richness = min(100.0, clip.n_complete / 8 * 100) if clip.n_complete > 0 else 0.0

    # ── 2. Completeness (0-100) ──────────────────────────────
    # Start at 100; each partial cut costs 12 points.
    completeness = max(0.0, 100.0 - clip.n_partial * 12)

    # ── 3. Class diversity (0-100) ────────────────────────────
    # Distinct thing classes in interactions. Saturation at 5.
    interacting_classes: set[int] = set()
    for i in interactions:
        interacting_classes.add(i.class_a)
        interacting_classes.add(i.class_b)
    class_diversity = min(100.0, len(interacting_classes) / 5 * 100) if interacting_classes else 0.0

    # ── 4. Pair diversity (0-100) ─────────────────────────────
    # Distinct (classA, classB) types. Saturation at 4.
    pair_types: set[tuple[int, ...]] = set()
    for i in interactions:
        pair = tuple(sorted([i.class_a, i.class_b]))
        pair_types.add(pair)
    pair_diversity = min(100.0, len(pair_types) / 4 * 100) if pair_types else 0.0

    # ── 5. Motion diversity (0-100) ───────────────────────────
    # Distinct motion types. Saturation at 3.
    motion_types = set(i.motion_type for i in interactions)
    motion_diversity = min(100.0, len(motion_types) / 3 * 100) if motion_types else 0.0

    # ── 6. Lifecycle completeness (0-100) ─────────────────────
    # Ratio of participants whose entire lifetime is within the clip.
    participants: set[int] = set()
    for i in interactions:
        participants.add(i.inst_a)
        participants.add(i.inst_b)

    n_complete_lifecycle = 0
    for pid in participants:
        tl = timelines.get(pid)
        if tl and tl.first_frame >= clip.start_frame and tl.last_frame <= clip.end_frame:
            n_complete_lifecycle += 1
    lifecycle = (n_complete_lifecycle / len(participants) * 100) if participants else 0.0

    # ── 7. Temporal density (0-100) ───────────────────────────
    # Interactions per second. Saturation at 1.5 ips.
    ips = clip.n_complete / clip.duration_s if clip.duration_s > 0 else 0.0
    density = min(100.0, ips / 1.5 * 100)

    # ── 8. Rare class bonus (additive) ────────────────────────
    rare_in_clip = interacting_classes & RARE_CLASSES
    rare_bonus = len(rare_in_clip) * RARE_CLASS_BONUS

    # ── Composite ─────────────────────────────────────────────
    weighted = (
        W_RICHNESS * richness
        + W_COMPLETENESS * completeness
        + W_CLASS_DIVERSITY * class_diversity
        + W_PAIR_DIVERSITY * pair_diversity
        + W_MOTION_DIVERSITY * motion_diversity
        + W_LIFECYCLE * lifecycle
        + W_DENSITY * density
    )
    total = weighted + rare_bonus

    clip.score = total
    clip.score_breakdown = {
        "richness": round(richness, 1),
        "completeness": round(completeness, 1),
        "class_diversity": round(class_diversity, 1),
        "pair_diversity": round(pair_diversity, 1),
        "motion_diversity": round(motion_diversity, 1),
        "lifecycle": round(lifecycle, 1),
        "density": round(density, 1),
        "rare_bonus": rare_bonus,
        "weighted_base": round(weighted, 1),
        "total": round(total, 1),
    }

    return total


def score_all_clips(clips: list[CandidateClip],
                    timelines_by_seq: dict[str, SeqTimelines]) -> list[CandidateClip]:
    """Score all candidate clips across all sequences."""
    for clip in clips:
        timelines = timelines_by_seq.get(clip.sequence, {})
        score_clip(clip, timelines)

    clips.sort(key=lambda c: c.score, reverse=True)
    logger.info("Scored %d clips. Score range: %.1f - %.1f",
                len(clips),
                clips[-1].score if clips else 0,
                clips[0].score if clips else 0)
    return clips
