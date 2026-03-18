"""
Phase 4: Generate Candidate Clips.

Creates candidate clips from interaction events with three cases:
  Case 1: Event fits target duration (75-150 frames)  -> direct clip
  Case 2: Event too short (< 75 frames)               -> expand / merge
  Case 3: Event too long  (> 150 frames)              -> sliding window

Then performs boundary refinement using L2 parsing.
"""

from __future__ import annotations

import logging
from pathlib import Path

from config import (
    CLIP_BUFFER_FRAMES,
    CLIP_ELASTIC_FRAMES,
    CLIP_TARGET_FRAMES,
    REFINE_RADIUS,
    SIGNIFICANCE_THRESHOLD,
)
from data_structures import CandidateClip, InteractionEvent, InteractionSpan
from phases.parse_bb import parse_range_l2
from phases.detect_interactions import bbox_edge_distance
from config import PROXIMITY_THRESHOLD_PX, MIN_INTERACTION_FRAMES

logger = logging.getLogger(__name__)


def _clip_bounds(start: int, end: int, seq_length: int) -> tuple[int, int]:
    """Clamp to valid frame range [0, seq_length]."""
    return max(0, start), min(seq_length, end)


def _interactions_in_range(interactions: list[InteractionSpan],
                           start: int, end: int) -> tuple[list[InteractionSpan], int, int]:
    """
    Classify interactions relative to clip [start, end].

    Returns (overlapping, n_complete, n_partial).
    """
    overlapping: list[InteractionSpan] = []
    n_complete = 0
    n_partial = 0

    for span in interactions:
        if span.end_frame < start or span.start_frame > end:
            continue  # No overlap
        overlapping.append(span)
        if span.start_frame >= start and span.end_frame <= end:
            n_complete += 1
        else:
            n_partial += 1

    return overlapping, n_complete, n_partial


def _generate_from_event(event: InteractionEvent, event_idx: int,
                         seq_id: str, seq_length: int,
                         all_events: list[InteractionEvent]) -> list[CandidateClip]:
    """Generate candidate clips from a single event."""
    candidates: list[CandidateClip] = []
    duration = event.duration_frames

    if CLIP_TARGET_FRAMES[0] <= duration <= CLIP_TARGET_FRAMES[1]:
        # ── Case 1: Event fits target ──
        start, end = _clip_bounds(
            event.start_frame - CLIP_BUFFER_FRAMES,
            event.end_frame + CLIP_BUFFER_FRAMES,
            seq_length,
        )
        clip_dur = end - start
        if CLIP_ELASTIC_FRAMES[0] <= clip_dur <= CLIP_ELASTIC_FRAMES[1]:
            ixns, n_c, n_p = _interactions_in_range(event.interactions, start, end)
            candidates.append(CandidateClip(
                sequence=seq_id, start_frame=start, end_frame=end,
                source_event_idx=event_idx, interactions=ixns,
                n_complete=n_c, n_partial=n_p,
            ))

    elif duration < CLIP_TARGET_FRAMES[0]:
        # ── Case 2: Event too short ──
        # 2a. Try merging with adjacent events
        merged_start = event.start_frame
        merged_end = event.end_frame
        merged_interactions = list(event.interactions)

        for other_idx, other in enumerate(all_events):
            if other_idx == event_idx:
                continue
            # If next event starts within 45 frames (3s), merge
            if (other.start_frame > event.end_frame
                    and other.start_frame - event.end_frame <= 45):
                merged_end = max(merged_end, other.end_frame)
                merged_interactions.extend(other.interactions)
            elif (other.end_frame < event.start_frame
                  and event.start_frame - other.end_frame <= 45):
                merged_start = min(merged_start, other.start_frame)
                merged_interactions.extend(other.interactions)

        merged_duration = merged_end - merged_start
        if merged_duration >= CLIP_TARGET_FRAMES[0]:
            # Merged is big enough
            start, end = _clip_bounds(
                merged_start - CLIP_BUFFER_FRAMES,
                merged_end + CLIP_BUFFER_FRAMES,
                seq_length,
            )
        else:
            # 2b. Expand symmetrically
            deficit = CLIP_TARGET_FRAMES[0] - merged_duration
            pad = deficit // 2 + CLIP_BUFFER_FRAMES
            start, end = _clip_bounds(
                merged_start - pad,
                merged_end + (deficit - deficit // 2) + CLIP_BUFFER_FRAMES,
                seq_length,
            )

        clip_dur = end - start
        if CLIP_ELASTIC_FRAMES[0] <= clip_dur <= CLIP_ELASTIC_FRAMES[1]:
            ixns, n_c, n_p = _interactions_in_range(merged_interactions, start, end)
            candidates.append(CandidateClip(
                sequence=seq_id, start_frame=start, end_frame=end,
                source_event_idx=event_idx, interactions=ixns,
                n_complete=n_c, n_partial=n_p,
            ))

    else:
        # ── Case 3: Event too long -> sliding window ──
        window_size = CLIP_TARGET_FRAMES[1]  # 150 frames (10s)
        step = 30  # 2s step

        for win_start in range(event.start_frame, event.end_frame - window_size + 1, step):
            win_end = win_start + window_size
            ixns, n_c, n_p = _interactions_in_range(event.interactions, win_start, win_end)
            if n_c > 0:  # Must have at least one complete interaction
                candidates.append(CandidateClip(
                    sequence=seq_id, start_frame=win_start, end_frame=win_end,
                    source_event_idx=event_idx, interactions=ixns,
                    n_complete=n_c, n_partial=n_p,
                ))

    return candidates


def _refine_boundaries(clip: CandidateClip, all_interactions: list[InteractionSpan],
                       seq_length: int, bb_dir: Path | None = None) -> CandidateClip | None:
    """
    Boundary refinement using L2 parsing.

    Attempts to extend clip boundaries to fully contain partially-cut interactions,
    within elastic limits.
    """
    start = clip.start_frame
    end = clip.end_frame

    for ixn in clip.interactions:
        if ixn.start_frame >= start and ixn.end_frame <= end:
            continue  # Already complete

        # Try extending to include full interaction
        new_start = min(start, ixn.start_frame)
        new_end = max(end, ixn.end_frame)
        extension_needed = (start - new_start) + (new_end - end)

        if extension_needed <= 30 and (new_end - new_start) <= CLIP_ELASTIC_FRAMES[1]:
            start = max(0, new_start)
            end = min(seq_length, new_end)

    # Re-validate duration
    clip_dur = end - start
    if clip_dur < CLIP_ELASTIC_FRAMES[0]:
        return None

    # Recount interactions with new boundaries
    ixns, n_c, n_p = _interactions_in_range(all_interactions, start, end)
    sig_ixns = [i for i in ixns if i.is_significant]
    if not sig_ixns:
        return None  # No significant interactions after refinement

    clip.start_frame = start
    clip.end_frame = end
    clip.interactions = ixns
    clip.n_complete = n_c
    clip.n_partial = n_p
    return clip


def generate_candidates(seq_id: str, events: list[InteractionEvent],
                        all_interactions: list[InteractionSpan],
                        seq_length: int,
                        bb_dir: Path | None = None) -> list[CandidateClip]:
    """
    Generate and refine candidate clips for a sequence.

    Parameters
    ----------
    seq_id : str
    events : list of InteractionEvent from Phase 3
    all_interactions : list of InteractionSpan from Phase 2
    seq_length : int  last frame number in the sequence
    bb_dir : optional override for bounding box directory

    Returns
    -------
    list of CandidateClip (refined, validated)
    """
    if not events:
        logger.info("Seq %s: no events, skipping clip generation", seq_id)
        return []

    # Generate raw candidates from all events
    raw_candidates: list[CandidateClip] = []
    for idx, event in enumerate(events):
        raw_candidates.extend(
            _generate_from_event(event, idx, seq_id, seq_length, events)
        )

    logger.info("Seq %s: generated %d raw candidates from %d events",
                seq_id, len(raw_candidates), len(events))

    # Refine boundaries
    refined: list[CandidateClip] = []
    sig_interactions = [i for i in all_interactions if i.is_significant]
    for clip in raw_candidates:
        result = _refine_boundaries(clip, sig_interactions, seq_length, bb_dir)
        if result is not None:
            refined.append(result)

    logger.info("Seq %s: %d candidates after refinement", seq_id, len(refined))
    return refined
