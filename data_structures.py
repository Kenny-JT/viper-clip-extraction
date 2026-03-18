"""
VIPER Clip Extraction — Data Structures.

Core dataclasses used throughout the pipeline.
Corresponds to Section 2 of script-framework.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from config import IMAGE_H, FPS


# ──────────────────────────────────────────────────────
# Per-frame bounding box
# ──────────────────────────────────────────────────────

@dataclass
class BBox:
    inst_id: int
    class_id: int
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2

    @property
    def w(self) -> float:
        return self.x2 - self.x1

    @property
    def h(self) -> float:
        return self.y2 - self.y1

    @property
    def is_bottom_edge(self) -> bool:
        return self.y2 > IMAGE_H * 0.95


# ──────────────────────────────────────────────────────
# Instance trajectory across a sequence
# ──────────────────────────────────────────────────────

@dataclass
class InstanceTimeline:
    inst_id: int
    class_id: int
    first_frame: int
    last_frame: int
    trajectory: list[tuple[int, float, float]]  # [(frame, cx, cy), ...]
    # Derived after construction
    mean_speed: float = 0.0  # pixels/frame, normalized by scan step

    def is_static(self, threshold: float = 2.0) -> bool:
        """Mean displacement < threshold px/frame -> static."""
        return self.mean_speed < threshold


# ──────────────────────────────────────────────────────
# Pairwise interaction span
# ──────────────────────────────────────────────────────

@dataclass
class InteractionSpan:
    inst_a: int
    inst_b: int
    class_a: int
    class_b: int
    start_frame: int
    end_frame: int
    motion_type: str           # approaching | receding | parallel | crossing | static
    avg_distance: float        # mean edge distance in px
    significance: float        # computed score after modifiers
    is_significant: bool       # significance >= SIGNIFICANCE_THRESHOLD

    @property
    def duration_frames(self) -> int:
        return self.end_frame - self.start_frame

    @property
    def duration_s(self) -> float:
        return self.duration_frames / FPS


# ──────────────────────────────────────────────────────
# Temporal cluster of overlapping interactions
# ──────────────────────────────────────────────────────

@dataclass
class InteractionEvent:
    """A cluster of temporally overlapping significant interactions."""
    start_frame: int
    end_frame: int
    interactions: list[InteractionSpan]
    participants: set[int] = field(default_factory=set)   # instance IDs
    class_set: set[int] = field(default_factory=set)      # thing class IDs

    @property
    def duration_frames(self) -> int:
        return self.end_frame - self.start_frame


# ──────────────────────────────────────────────────────
# Candidate clip (scored, ready for selection)
# ──────────────────────────────────────────────────────

@dataclass
class CandidateClip:
    sequence: str              # e.g. "039"
    start_frame: int
    end_frame: int
    source_event_idx: int      # which InteractionEvent spawned this
    interactions: list[InteractionSpan]
    n_complete: int            # interactions fully contained
    n_partial: int             # interactions partially cut
    score: float = 0.0
    score_breakdown: dict = field(default_factory=dict)

    @property
    def duration_frames(self) -> int:
        return self.end_frame - self.start_frame

    @property
    def duration_s(self) -> float:
        return self.duration_frames / FPS

    @property
    def clip_id(self) -> str:
        return f"{self.sequence}_{self.start_frame:05d}_{self.end_frame:05d}"
