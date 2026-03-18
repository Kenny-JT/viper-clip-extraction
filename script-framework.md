# VIPER Clip Extraction — Detailed Implementation Framework

> **Status**: Design specification. Not yet implemented.
> **Scope**: Val split only (47 sequences, 49,815 frames).

---

## 0. Goals & Constraints

**Objective**: Extract short video clips (5-10s) from VIPER val sequences where object-object spatial and motion relationships are rich and complete. The downstream task is training/evaluating AI models that infer proximity and motion relations between people and objects in driving scenes.

**Clip budget**:
- Total val duration: 49,815 frames / 15 fps = 3,321 s = **55.35 min**
- Target: `total_minutes × 2.5` = **~138 clips**
- Each clip: 5-10s (75-150 frames), elastic 3-12s (45-180 frames) for interaction completeness

**Quality bar**: every selected clip must contain at least one *significant* interaction (see Section 4 for definition). Weather is not a selection criterion.

---

## 1. Constants & Parameters

```python
# ──────────────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────────────
VIPER_ROOT     = "/u/jtu9/scratch/sgg/datasets/viper/val/extracted/val"
IMG_DIR        = f"{VIPER_ROOT}/img"       # {seq:03d}/{seq}_{frame:05d}.jpg
BB_DIR         = f"{VIPER_ROOT}/bb"        # {seq:03d}/{seq}_{frame:05d}.csv
INST_DIR       = f"{VIPER_ROOT}/inst"      # {seq:03d}/{seq}_{frame:05d}.png
CLS_DIR        = f"{VIPER_ROOT}/cls"       # {seq:03d}/{seq}_{frame:05d}.png
OUTPUT_DIR     = "<working_dir>/output"

# ──────────────────────────────────────────────────────
# Video
# ──────────────────────────────────────────────────────
FPS                = 15
IMAGE_W, IMAGE_H   = 1920, 1080

# ──────────────────────────────────────────────────────
# Clip geometry
# ──────────────────────────────────────────────────────
CLIP_TARGET_FRAMES = (75, 150)      # 5-10 s
CLIP_ELASTIC_FRAMES = (45, 180)     # 3-12 s (hard bounds after refinement)
CLIP_BUFFER_FRAMES = 15             # ~1 s breathing room each side (O5)

# ──────────────────────────────────────────────────────
# Interaction detection
# ──────────────────────────────────────────────────────
PROXIMITY_THRESHOLD_PX = 100        # 2D bbox edge distance in pixels
MIN_INTERACTION_FRAMES = 8          # ≥ 0.53 s to count as interaction
INTERACTION_MERGE_GAP  = 30         # 2 s — merge same-pair spans gapped < this (O4)

# ──────────────────────────────────────────────────────
# Significance modifiers (all multiplicative)
# ──────────────────────────────────────────────────────
MODIFIER_STATIC       = 0.7         # both instances near-stationary (O2)
MODIFIER_PERSON       = 1.5         # at least one participant is person (O6)
MODIFIER_BOTTOM_EDGE  = 0.7         # bbox.y2 > IMAGE_H * 0.95 (O7)
MODIFIER_DURATION_MIN = 0.5         # at MIN_INTERACTION_FRAMES
MODIFIER_DURATION_MAX = 1.0         # at 30+ frames

SIGNIFICANCE_THRESHOLD = 0.5        # interactions below this are discarded

# ──────────────────────────────────────────────────────
# Scoring weights (clip-level composite score)
# ──────────────────────────────────────────────────────
W_RICHNESS       = 0.25             # number of significant interactions
W_COMPLETENESS   = 0.20             # penalty for cut interactions
W_CLASS_DIVERSITY = 0.15            # distinct thing classes in interactions
W_PAIR_DIVERSITY  = 0.10            # distinct (classA, classB) pair types
W_MOTION_DIVERSITY = 0.10           # distinct motion relation types
W_LIFECYCLE       = 0.10            # participant lifecycle completeness
W_DENSITY         = 0.10            # interactions per second (temporal density)
RARE_CLASS_BONUS  = 8               # points per rare class present in interactions

# ──────────────────────────────────────────────────────
# Selection
# ──────────────────────────────────────────────────────
TARGET_CLIPS       = 138            # 55.35 min × 2.5
MAX_CLIPS_PER_SEQ  = 5              # diversity across sequences

# ──────────────────────────────────────────────────────
# Frame sampling (O3)
# ──────────────────────────────────────────────────────
SCAN_STEP          = 5              # Level 1: parse every 5th frame
REFINE_RADIUS      = 200            # Level 2: go frame-by-frame within ±200 of candidate edges

# ──────────────────────────────────────────────────────
# Thing classes
# ──────────────────────────────────────────────────────
THING_CLASSES = {
    13: "trafficlight", 16: "firehydrant", 17: "chair", 19: "trashcan",
    20: "person", 23: "motorcycle", 24: "car", 25: "van", 26: "bus", 27: "truck",
}
RARE_CLASSES = {23, 25, 17, 16, 26}  # motorcycle, van, chair, firehydrant, bus
PERSON_CLASS = 20

# Class-pair validity (O2 extension): skip static-infrastructure × static-infrastructure
INFRASTRUCTURE_CLASSES = {13, 16, 17, 19}  # trafficlight, firehydrant, chair, trashcan
# Pairs where BOTH are infrastructure → invalid (they never move relative to each other)
```

---

## 2. Data Structures

```python
from dataclasses import dataclass, field

@dataclass
class BBox:
    inst_id: int
    class_id: int
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def cx(self) -> float: return (self.x1 + self.x2) / 2
    @property
    def cy(self) -> float: return (self.y1 + self.y2) / 2
    @property
    def w(self) -> float: return self.x2 - self.x1
    @property
    def h(self) -> float: return self.y2 - self.y1
    @property
    def is_bottom_edge(self) -> bool: return self.y2 > IMAGE_H * 0.95


@dataclass
class InstanceTimeline:
    inst_id: int
    class_id: int
    first_frame: int
    last_frame: int
    trajectory: list[tuple[int, float, float]]  # [(frame, cx, cy), ...]
    # Derived
    mean_speed: float = 0.0           # pixels/frame, computed after construction

    def is_static(self, threshold: float = 2.0) -> bool:
        """Mean displacement < threshold px/frame → static."""
        return self.mean_speed < threshold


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
    def duration_frames(self) -> int: return self.end_frame - self.start_frame
    @property
    def duration_s(self) -> float: return self.duration_frames / FPS


@dataclass
class InteractionEvent:
    """A cluster of temporally overlapping significant interactions."""
    start_frame: int
    end_frame: int
    interactions: list[InteractionSpan]
    participants: set[int] = field(default_factory=set)     # instance IDs
    class_set: set[int] = field(default_factory=set)        # thing class IDs

    @property
    def duration_frames(self) -> int: return self.end_frame - self.start_frame


@dataclass
class CandidateClip:
    sequence: str              # "039"
    start_frame: int
    end_frame: int
    source_event_idx: int      # which InteractionEvent spawned this
    interactions: list[InteractionSpan]
    n_complete: int            # interactions fully contained
    n_partial: int             # interactions partially cut
    score: float = 0.0
    score_breakdown: dict = field(default_factory=dict)

    @property
    def duration_frames(self) -> int: return self.end_frame - self.start_frame
    @property
    def duration_s(self) -> float: return self.duration_frames / FPS
```

---

## 3. Pipeline Phases

### Phase 0: Parse Bounding Box Data

```
Input:  bb/{seq}/{seq}_{frame:05d}.csv  (one CSV per frame, no header)
        Columns: inst_id, class_id, x1, y1, x2, y2, [3D: 22 more columns]
Output: dict[seq_id, dict[frame_num, list[BBox]]]
```

**Two-level parsing (O3)**:

| Level | When | Step | Frames parsed | Purpose |
|-------|------|------|---------------|---------|
| L1 (scan) | Phase 0 initial | every 5th frame | ~10K total | Global interaction detection |
| L2 (refine) | Phase 4 | every frame in ±200 of clip edges | variable | Precise boundary placement |

**Logic**:
1. List all sequence directories in `BB_DIR`
2. For each sequence, list frame CSVs, parse at `SCAN_STEP` interval
3. From each CSV, extract only rows where `class_id ∈ THING_CLASSES`
4. Store as `{frame_num: [BBox, ...]}`

**Robustness**:
- Handle missing/empty CSVs gracefully (some frames may lack thing instances)
- Parse only first 6 columns (inst_id through y2); ignore 3D columns for now (O1: 2D first)

---

### Phase 1: Build Instance Timelines

```
Input:  Phase 0 output (per-sequence bbox dict)
Output: dict[seq_id, dict[inst_id, InstanceTimeline]]
```

**Logic**:
1. For each sequence, iterate all parsed frames in order
2. For each BBox, append `(frame, cx, cy)` to the corresponding `InstanceTimeline`
3. After all frames processed, compute `mean_speed`:
   ```python
   displacements = [dist((cx_i, cy_i), (cx_{i+1}, cy_{i+1})) for consecutive pairs]
   mean_speed = mean(displacements) if displacements else 0.0
   ```
   Note: with L1 sampling (every 5 frames), normalize speed by step size:
   `mean_speed = raw_displacement / SCAN_STEP`

**Output used by**:
- Phase 2: classify motion type
- Phase 2: identify static instances
- Phase 5: lifecycle completeness scoring

---

### Phase 2: Detect Pairwise Interactions

```
Input:  Phase 0 bbox data + Phase 1 timelines
Output: dict[seq_id, list[InteractionSpan]]
```

#### Step 2a: Frame-Level Proximity

For each frame, for each pair of BBoxes `(a, b)`:

1. **Pair validity check**: skip if both `class_a ∈ INFRASTRUCTURE_CLASSES` AND `class_b ∈ INFRASTRUCTURE_CLASSES` (two stationary infrastructure objects can't interact meaningfully)

2. **Edge distance computation**:
   ```python
   def bbox_edge_distance(a: BBox, b: BBox) -> float:
       """Minimum distance between bbox edges. 0 if overlapping."""
       dx = max(0, max(a.x1 - b.x2, b.x1 - a.x2))
       dy = max(0, max(a.y1 - b.y2, b.y1 - a.y2))
       return sqrt(dx*dx + dy*dy)
   ```

3. If `edge_distance < PROXIMITY_THRESHOLD_PX` → record `(inst_a, inst_b, frame)` as proximate

#### Step 2b: Span Construction + Gap Merging (O4)

For each unique instance pair `(inst_a, inst_b)` within a sequence:

1. Collect all frames where they are proximate → sorted list of frame numbers
2. Group into consecutive runs (allowing gaps ≤ `SCAN_STEP` since we sampled every 5th frame):
   ```
   raw_spans = group_consecutive(frames, max_gap=SCAN_STEP + 1)
   ```
3. Merge spans separated by ≤ `INTERACTION_MERGE_GAP` (30 frames = 2s):
   ```python
   merged = []
   for span in raw_spans:
       if merged and span.start - merged[-1].end <= INTERACTION_MERGE_GAP:
           merged[-1].end = span.end
       else:
           merged.append(span)
   ```
4. Filter: discard spans shorter than `MIN_INTERACTION_FRAMES` (8 frames ≈ 0.53s)

#### Step 2c: Motion Classification

For each surviving span, classify the motion relationship using bbox center trajectories from Phase 1:

```python
def classify_motion(timeline_a, timeline_b, start, end) -> str:
    """
    Extract center positions for both instances in [start, end].
    Compute pairwise distance at each frame → distance_series.
    
    Linear regression on distance_series:
        slope < -1.5 px/frame  → "approaching"
        slope > +1.5 px/frame  → "receding"
        |slope| ≤ 1.5:
            if both instances static (mean_speed < 2.0): → "static"
            else:
                compute direction vectors for A and B
                cosine_similarity > 0.7  → "parallel"
                else                     → "crossing"
    """
```

Motion type meanings for SGG:
| Type | Scene example | SGG relation |
|------|---------------|-------------|
| approaching | person walking toward car | "person approaching car" |
| receding | car pulling away from person | "car moving-away-from person" |
| parallel | two cars in adjacent lanes | "car beside car" (moving) |
| crossing | person crossing in front of car | "person crossing-path-of car" |
| static | two parked cars side by side | "car beside car" (parked) |

#### Step 2d: Significance Scoring

For each InteractionSpan, compute a multiplicative significance score:

```python
def compute_significance(span, timeline_a, timeline_b) -> float:
    # Base
    score = 1.0
    
    # Motion modifier (O2): static interactions are less interesting
    if span.motion_type == "static":
        score *= MODIFIER_STATIC                      # ×0.7
    
    # Person modifier (O6): person interactions are more interesting
    if span.class_a == PERSON_CLASS or span.class_b == PERSON_CLASS:
        score *= MODIFIER_PERSON                      # ×1.5
    
    # Visibility modifier (O7): bottom-edge instances are partially occluded
    # Check if EITHER participant has bbox at bottom edge during span
    a_bottom = any(bbox.is_bottom_edge for bbox in get_bboxes(timeline_a, span))
    b_bottom = any(bbox.is_bottom_edge for bbox in get_bboxes(timeline_b, span))
    if a_bottom or b_bottom:
        score *= MODIFIER_BOTTOM_EDGE                 # ×0.7
    
    # Duration modifier: longer interactions are more significant
    t = (span.duration_frames - MIN_INTERACTION_FRAMES) / 25.0  # 0..1 over ~25 frames
    duration_mod = MODIFIER_DURATION_MIN + (MODIFIER_DURATION_MAX - MODIFIER_DURATION_MIN) * min(1.0, max(0.0, t))
    # At 8 frames → 0.5, at 33+ frames → 1.0
    score *= duration_mod
    
    return score
```

**Significance examples**:

| Scenario | motion | person | edge | dur | = significance | Pass? |
|----------|--------|--------|------|-----|----------------|-------|
| Person approaching car, visible, 2s | ×1.0 | ×1.5 | ×1.0 | ×1.0 | **1.50** | Yes |
| Person near firehydrant, static, visible, 1s | ×0.7 | ×1.5 | ×1.0 | ×0.7 | **0.74** | Yes |
| Two cars parallel, visible, 3s | ×1.0 | ×1.0 | ×1.0 | ×1.0 | **1.00** | Yes |
| Two cars static, visible, 2s | ×0.7 | ×1.0 | ×1.0 | ×1.0 | **0.70** | Yes |
| Two cars static, bottom-edge, short | ×0.7 | ×1.0 | ×0.7 | ×0.5 | **0.245** | No |
| Car near trashcan, static, short | ×0.7 | ×1.0 | ×1.0 | ×0.5 | **0.35** | No |
| Motorcycle crossing car, visible, 1.5s | ×1.0 | ×1.0 | ×1.0 | ×0.8 | **0.80** | Yes |

**Threshold 0.5 effectively filters out**: doubly-penalized interactions (static + short, or static + bottom-edge, or short + bottom-edge), which are the least informative for SGG.

After significance scoring:
- Set `span.significance = score`
- Set `span.is_significant = (score >= SIGNIFICANCE_THRESHOLD)`
- **Discard non-significant spans** from all downstream phases

---

### Phase 3: Cluster Interactions into Events

```
Input:  list[InteractionSpan] (significant only) per sequence
Output: list[InteractionEvent] per sequence
```

**Algorithm**: interval merging with tolerance.

```python
def cluster_interactions(spans: list[InteractionSpan]) -> list[InteractionEvent]:
    """
    1. Sort all significant spans by start_frame
    2. Initialize first event from first span
    3. For each subsequent span:
       - If span.start_frame <= current_event.end_frame + INTERACTION_MERGE_GAP:
           extend current event (merge)
       - Else:
           finalize current event, start new one
    4. For each event, collect:
       - participants = union of all inst_a, inst_b
       - class_set = union of all class_a, class_b
    """
```

**Expected outcome**: long sequences with persistent traffic will produce large events (hundreds of frames). Quiet stretches produce no events. This naturally identifies the "interesting" segments.

---

### Phase 4: Generate Candidate Clips

```
Input:  list[InteractionEvent] per sequence + Phase 1 timelines
Output: list[CandidateClip] (global, across all sequences)
```

This is the interaction-boundary-aware clip generation. Three cases by event duration:

#### Case 1: Event fits target (75-150 frames, 5-10s)

```python
# Direct candidate — add buffer and done
clip_start = max(0, event.start_frame - CLIP_BUFFER_FRAMES)
clip_end   = min(seq_length, event.end_frame + CLIP_BUFFER_FRAMES)
# Verify still within elastic bounds
assert CLIP_ELASTIC_FRAMES[0] <= (clip_end - clip_start) <= CLIP_ELASTIC_FRAMES[1]
```

#### Case 2: Event too short (< 75 frames)

```python
# 2a. Try merging with adjacent events
#     If next event starts within 45 frames (3s) → merge events and retry
# 2b. If still short, expand symmetrically
deficit = CLIP_TARGET_FRAMES[0] - event.duration_frames
pad = deficit // 2 + CLIP_BUFFER_FRAMES
clip_start = max(0, event.start_frame - pad)
clip_end   = min(seq_length, event.end_frame + (deficit - deficit//2) + CLIP_BUFFER_FRAMES)
# 2c. Check for bonus interactions in the expanded region
#     (there may be sub-threshold interactions that add value)
```

#### Case 3: Event too long (> 150 frames)

```python
# Sliding window within the event
window_size = CLIP_TARGET_FRAMES[1]  # 150 frames (10s)
step = 30                             # 2s step
for win_start in range(event.start_frame, event.end_frame - window_size + 1, step):
    win_end = win_start + window_size
    # Collect interactions fully within [win_start, win_end]
    # Score this window (preview of Phase 5)
    # Keep as candidate
```

#### Boundary Refinement (post-generation, all cases)

For each candidate clip `[start, end]`:

1. **L2 parsing**: parse bb/ CSVs frame-by-frame in `[start - REFINE_RADIUS, end + REFINE_RADIUS]`
2. **Interaction edge check**: for each interaction span overlapping the clip:
   - Fully contained → `n_complete += 1`
   - Partially cut at start or end:
     - Can we extend ≤ 30 frames (2s) to include the full span? → extend
     - Extension would exceed `CLIP_ELASTIC_FRAMES[1]` (180 frames)? → don't extend, `n_partial += 1`
3. **Re-validate duration**: ensure clip is still within elastic bounds after extensions
4. **Drop invalid clips**: duration < `CLIP_ELASTIC_FRAMES[0]` or no significant interactions after refinement

---

### Phase 5: Score Candidate Clips

```
Input:  list[CandidateClip] with interactions and metadata
Output: same list with score and score_breakdown populated
```

All sub-scores are normalized to [0, 100] before weighting.

```python
def score_clip(clip: CandidateClip, timelines: dict) -> float:
    interactions = [i for i in clip.interactions if i.is_significant]
    
    # ── 1. Richness (0-100) ──────────────────────────────────────
    # Number of significant interactions fully contained.
    # Saturation at 8 interactions = perfect richness.
    richness = min(100.0, clip.n_complete / 8 * 100)
    
    # ── 2. Completeness (0-100) ──────────────────────────────────
    # Penalize partially cut interactions.
    # Start at 100; each partial cut costs 12 points.
    completeness = max(0.0, 100.0 - clip.n_partial * 12)
    
    # ── 3. Class diversity (0-100) ────────────────────────────────
    # How many distinct thing classes participate in interactions.
    # Saturation at 5 classes.
    interacting_classes = set()
    for i in interactions:
        interacting_classes.add(i.class_a)
        interacting_classes.add(i.class_b)
    class_diversity = min(100.0, len(interacting_classes) / 5 * 100)
    
    # ── 4. Pair diversity (0-100) ─────────────────────────────────
    # How many distinct (classA, classB) relationship types.
    # Saturation at 4 pair types.
    pair_types = set()
    for i in interactions:
        pair = tuple(sorted([i.class_a, i.class_b]))
        pair_types.add(pair)
    pair_diversity = min(100.0, len(pair_types) / 4 * 100)
    
    # ── 5. Motion diversity (0-100) ───────────────────────────────
    # How many distinct motion types (approaching/receding/parallel/crossing/static).
    # Saturation at 3 types.
    motion_types = set(i.motion_type for i in interactions)
    motion_diversity = min(100.0, len(motion_types) / 3 * 100)
    
    # ── 6. Lifecycle completeness (0-100) ─────────────────────────
    # For each instance participating in interactions:
    #   "complete" if instance's first_frame >= clip.start AND last_frame <= clip.end
    #   i.e., the instance's entire lifetime is within the clip.
    # Score = ratio of complete instances.
    participants = set()
    for i in interactions:
        participants.add(i.inst_a)
        participants.add(i.inst_b)
    n_complete_lifecycle = 0
    for pid in participants:
        tl = timelines.get(pid)
        if tl and tl.first_frame >= clip.start_frame and tl.last_frame <= clip.end_frame:
            n_complete_lifecycle += 1
    lifecycle = (n_complete_lifecycle / len(participants) * 100) if participants else 0
    
    # ── 7. Temporal density (0-100) ───────────────────────────────
    # Interactions per second — rewards clips that are action-packed.
    # Saturation at 1.5 interactions/second.
    ips = clip.n_complete / clip.duration_s if clip.duration_s > 0 else 0
    density = min(100.0, ips / 1.5 * 100)
    
    # ── 8. Rare class bonus (additive, uncapped) ──────────────────
    rare_in_clip = interacting_classes & RARE_CLASSES
    rare_bonus = len(rare_in_clip) * RARE_CLASS_BONUS  # 8 pts each
    
    # ── Composite ─────────────────────────────────────────────────
    weighted = (W_RICHNESS        * richness
              + W_COMPLETENESS    * completeness
              + W_CLASS_DIVERSITY * class_diversity
              + W_PAIR_DIVERSITY  * pair_diversity
              + W_MOTION_DIVERSITY * motion_diversity
              + W_LIFECYCLE       * lifecycle
              + W_DENSITY         * density)
    
    total = weighted + rare_bonus
    
    clip.score = total
    clip.score_breakdown = {
        "richness":         round(richness, 1),
        "completeness":     round(completeness, 1),
        "class_diversity":  round(class_diversity, 1),
        "pair_diversity":   round(pair_diversity, 1),
        "motion_diversity": round(motion_diversity, 1),
        "lifecycle":        round(lifecycle, 1),
        "density":          round(density, 1),
        "rare_bonus":       rare_bonus,
        "weighted_base":    round(weighted, 1),
        "total":            round(total, 1),
    }
    return total
```

**Score range analysis**:

| Scenario | rich | comp | cls | pair | mot | life | dens | rare | ≈ total |
|----------|------|------|-----|------|-----|------|------|------|---------|
| Best case: 8+ interactions, no cuts, 5 classes, 4 pair types, 3 motion types, all lifecycle complete, dense, 2 rare classes | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 16 | **116** |
| Good clip: 5 interactions, 1 cut, 3 classes, 2 pairs, 2 motion, 60% lifecycle, moderate density, 1 rare | 62 | 88 | 60 | 50 | 67 | 60 | 50 | 8 | **70** |
| Mediocre: 2 interactions, no cut, 2 classes, 1 pair, 1 motion, 30% lifecycle, sparse | 25 | 100 | 40 | 25 | 33 | 30 | 20 | 0 | **40** |
| Poor: 1 interaction, 1 cut, 1 class, 1 pair, 1 motion, 0% lifecycle | 12 | 88 | 20 | 25 | 33 | 0 | 10 | 0 | **25** |

---

### Phase 6: Greedy Selection

```
Input:  all CandidateClips (scored), across all 47 sequences
Output: ~138 selected clips
```

#### Round 1: Rare-Class Coverage (D strategy)

```python
for rare_cls in RARE_CLASSES:  # motorcycle, van, chair, firehydrant, bus
    if rare_cls not in covered_classes:
        # Find best-scoring candidate containing this rare class in its interactions
        best = max(candidates_with_class(rare_cls), key=lambda c: c.score)
        select(best)
        # Mark all classes in this clip as covered
```

Expected: 3-5 clips selected in this round (some clips may cover multiple rare classes).

#### Round 2: Score-Ranked Fill

```python
remaining = sorted(unselected_candidates, key=lambda c: c.score, reverse=True)
for candidate in remaining:
    if len(selected) >= TARGET_CLIPS:
        break
    
    # Skip if too much temporal overlap with already-selected clip from same sequence
    if any(temporal_overlap(candidate, s) > 0.3 for s in selected if s.sequence == candidate.sequence):
        continue
    
    # Skip if this sequence already has MAX_CLIPS_PER_SEQ clips selected
    seq_count = sum(1 for s in selected if s.sequence == candidate.sequence)
    if seq_count >= MAX_CLIPS_PER_SEQ:
        continue
    
    select(candidate)
```

#### Round 3: Validation Report

After selection, compute and log:

```python
report = {
    "total_clips": len(selected),
    "total_duration_s": sum(c.duration_s for c in selected),
    "avg_duration_s": mean(c.duration_s for c in selected),
    "avg_score": mean(c.score for c in selected),
    "min_score": min(c.score for c in selected),
    "sequences_used": len(set(c.sequence for c in selected)),
    "sequences_total": 47,
    "thing_class_coverage": {cls_name: count for ...},     # how many clips contain each class
    "rare_class_coverage":  {cls_name: count for ...},     # specifically for rare classes
    "motion_type_distribution": Counter(motion_types...),  # across all clips
    "clips_per_sequence": Counter(c.sequence for c in selected),
}
```

---

### Phase 7: Export

Two outputs: metadata JSON + video files.

#### 7a. Metadata JSON

```python
output = {
    "version": "1.0",
    "generated_at": "<ISO timestamp>",
    "parameters": {  # dump all constants from Section 1 for reproducibility
        "PROXIMITY_THRESHOLD_PX": 100,
        "SIGNIFICANCE_THRESHOLD": 0.5,
        "TARGET_CLIPS": 138,
        # ... all params
    },
    "summary": report,      # from Phase 6 Round 3
    "clips": [
        {
            "clip_id": "039_00450_00590",
            "sequence": "039",
            "start_frame": 450,
            "end_frame": 590,
            "duration_frames": 140,
            "duration_s": 9.33,
            "score": 78.5,
            "score_breakdown": { ... },
            "significant_interactions": [
                {
                    "inst_a": 5,  "class_a": "person",
                    "inst_b": 12, "class_b": "car",
                    "frames": [460, 580],
                    "motion_type": "approaching",
                    "significance": 1.50,
                    "complete": true
                },
                ...
            ],
            "all_instances_visible": [
                {
                    "inst_id": 5,
                    "class": "person",
                    "present_frames": [445, 595],
                    "lifecycle_complete": true
                },
                ...
            ]
        },
        ...
    ]
}
# Write to OUTPUT_DIR/clip_selection.json
```

#### 7b. Video File Export

Each clip → one MP4 file at original resolution (1920×1080, 15 fps).

**Source**: VIPER stores frames as individual JPEGs: `img/{seq}/{seq}_{frame:05d}.jpg`

**Method**: for each selected clip, collect the frame file paths in order, then encode with ffmpeg.

```python
def export_clip_video(clip: CandidateClip):
    """
    1. Collect frame paths
       frames = [f"img/{seq}/{seq}_{f:05d}.jpg" for f in range(clip.start_frame, clip.end_frame + 1)]
       
       Note: VIPER frames may not be perfectly sequential (the *0-*9 pattern).
       Need to list actual files in the directory and filter to [start, end].
       
    2. Write a temporary frame list file for ffmpeg concat demuxer:
       frame_list.txt:
         file '/path/to/039_00450.jpg'
         duration 0.0667
         file '/path/to/039_00451.jpg'
         duration 0.0667
         ...
       
    3. Encode:
       ffmpeg -f concat -safe 0 -i frame_list.txt \
              -c:v libx264 -preset medium -crf 18 \
              -pix_fmt yuv420p -r 15 \
              -movflags +faststart \
              output/{clip_id}.mp4
              
    4. Clean up frame_list.txt
    """
```

**Output directory structure**:
```
output/
├── clip_selection.json         # Full metadata
├── clip_selection_summary.csv  # Quick reference: clip_id, seq, start, end, duration, score
├── videos/
│   ├── 039_00450_00590.mp4
│   ├── 039_01200_01340.mp4
│   ├── 041_00100_00250.mp4
│   └── ...
└── logs/
    └── extraction.log          # Per-sequence processing stats, timing, warnings
```

---

## 4. Significance Threshold Design

### Why threshold = 0.5

The significance score is a product of 4 multiplicative modifiers on a base of 1.0:

```
significance = 1.0 × motion_mod × person_mod × visibility_mod × duration_mod
```

| Modifier | Favorable | Unfavorable |
|----------|-----------|-------------|
| motion | ×1.0 (dynamic) | ×0.7 (static) |
| person | ×1.5 (has person) | ×1.0 (no person) |
| visibility | ×1.0 (clear) | ×0.7 (bottom-edge) |
| duration | ×1.0 (≥33 frames) | ×0.5 (8 frames, minimum) |

Full range: **0.245** (all unfavorable) to **1.50** (all favorable).

Threshold **0.5** means an interaction must have **at most one severe penalty** to pass:

| Passes (≥ 0.5) | Fails (< 0.5) |
|-----------------|----------------|
| Dynamic + visible + any duration | Static + bottom-edge (any) |
| Static + visible + long duration (0.7) | Static + visible + very short (0.35) |
| Dynamic + bottom-edge + medium+ duration | Dynamic + bottom-edge + short (0.35) |
| Any person interaction (minimum 0.525) | Short + bottom-edge + non-person (0.245) |

**Key property**: any interaction involving a person passes regardless of other factors (minimum: static × person × bottom-edge × short = 0.7 × 1.5 × 0.7 × 0.5 = **0.37** ... hmm that fails).

Let me reconsider. We want person interactions to almost always pass. The worst-case person interaction is: static + bottom-edge + minimum duration = 0.7 × 1.5 × 0.7 × 0.5 = 0.3675. That fails at 0.5.

**Revised threshold = 0.35** would let all person interactions pass except the absolute worst case. But that also lets through more non-person junk.

**Decision**: keep threshold at **0.5** but make person modifier stronger at **×1.5**, and accept that extremely degraded person interactions (static, bottom-edge, minimum duration) get filtered — these are genuinely low-value (a barely-visible person standing motionless near the bottom edge for half a second).

---

## 5. Execution Estimate

| Phase | Per-sequence work | Total (47 seq) | Bottleneck |
|-------|-------------------|----------------|------------|
| 0: Parse BB (L1) | ~212 CSVs × parse | ~10K CSV reads | Disk I/O |
| 1: Timelines | In-memory grouping | Negligible | — |
| 2: Interactions | O(K²) per frame, K≈32 avg instances | ~10K frames × ~500 pairs = 5M distance calcs | CPU |
| 3: Clustering | Sort + merge | Negligible | — |
| 4: Candidates | Sliding window + L2 refinement | Variable | Disk I/O (L2 re-parse) |
| 5: Scoring | Per-candidate arithmetic | Negligible | — |
| 6: Selection | Greedy over ~1000s of candidates | Negligible | — |
| 7: Export | ffmpeg encode ~138 clips | ~138 × ~3s encode = ~7 min | CPU/Disk |
| **Total estimate** | | **15-30 min** on cluster | |

---

## 6. Edge Cases & Failure Modes

| Scenario | Handling |
|----------|----------|
| Sequence has no significant interactions | Skip sequence; log warning. Possible for very short sequences with sparse traffic. |
| All events in a sequence are > 150 frames | Normal — Phase 4 Case 3 handles via sliding window. Expected for busy urban sequences. |
| Rare class only appears in non-significant interactions | Lower threshold for that specific class to 0.3 (special case in Phase 2d). Log. |
| Selected < 138 clips after Round 2 | Relax `MAX_CLIPS_PER_SEQ` to 7, then to 10. If still short, lower significance threshold to 0.4. |
| Selected > 138 clips after rare-class coverage | Normal — Round 2 respects TARGET_CLIPS cap. |
| Two clips from same sequence have high score but overlap 20% | Allowed (overlap threshold is 30%). They share some context but each brings unique interactions. |
| ffmpeg fails on a clip (missing frames) | Log error, skip clip, note in summary. Frame gaps in VIPER are possible for damaged downloads. |
| Instance ID collision across sequences | Not an issue — all processing is per-sequence. Clip IDs include sequence prefix. |

---

## 7. File Layout (Implementation)

```
sgg_planning/viper/
├── script-framework.md          ← this document
├── viper-subset-selection.md    ← earlier analysis
├── extract_clips.py             ← main script (to be implemented)
├── config.py                    ← all constants from Section 1
├── data_structures.py           ← dataclasses from Section 2
├── phases/
│   ├── parse_bb.py              ← Phase 0
│   ├── build_timelines.py       ← Phase 1
│   ├── detect_interactions.py   ← Phase 2 (proximity, motion, significance)
│   ├── cluster_events.py        ← Phase 3
│   ├── generate_clips.py        ← Phase 4
│   ├── score_clips.py           ← Phase 5
│   ├── select_clips.py          ← Phase 6
│   └── export.py                ← Phase 7 (JSON + ffmpeg)
└── output/                      ← generated at runtime
    ├── clip_selection.json
    ├── clip_selection_summary.csv
    ├── videos/
    └── logs/
```
