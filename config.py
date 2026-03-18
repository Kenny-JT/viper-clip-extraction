"""
VIPER Clip Extraction — Configuration Constants.

All tuneable parameters for the interaction-driven clip extraction pipeline.
Corresponds to Section 1 of script-framework.md.
"""

from pathlib import Path

# ──────────────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────────────
VIPER_ROOT = Path("/u/jtu9/scratch/sgg/datasets/viper/val/extracted/val")
IMG_DIR = VIPER_ROOT / "img"       # {seq:03d}/{seq}_{frame:05d}.jpg
BB_DIR = VIPER_ROOT / "bb"         # {seq:03d}/{seq}_{frame:05d}.csv
INST_DIR = VIPER_ROOT / "inst"     # {seq:03d}/{seq}_{frame:05d}.png
CLS_DIR = VIPER_ROOT / "cls"       # {seq:03d}/{seq}_{frame:05d}.png
OUTPUT_DIR = Path("output")

# ──────────────────────────────────────────────────────
# Video
# ──────────────────────────────────────────────────────
FPS = 15
IMAGE_W, IMAGE_H = 1920, 1080

# ──────────────────────────────────────────────────────
# Clip geometry
# ──────────────────────────────────────────────────────
CLIP_TARGET_FRAMES = (75, 150)       # 5-10 s
CLIP_ELASTIC_FRAMES = (45, 180)      # 3-12 s (hard bounds after refinement)
CLIP_BUFFER_FRAMES = 15              # ~1 s breathing room each side

# ──────────────────────────────────────────────────────
# Interaction detection
# ──────────────────────────────────────────────────────
PROXIMITY_THRESHOLD_PX = 100         # 2D bbox edge distance in pixels
MIN_INTERACTION_FRAMES = 8           # >= 0.53 s to count as interaction
INTERACTION_MERGE_GAP = 30           # 2 s — merge same-pair spans gapped < this

# ──────────────────────────────────────────────────────
# Significance modifiers (all multiplicative)
# ──────────────────────────────────────────────────────
MODIFIER_STATIC = 0.7               # both instances near-stationary
MODIFIER_PERSON = 1.5               # at least one participant is person
MODIFIER_BOTTOM_EDGE = 0.7          # bbox.y2 > IMAGE_H * 0.95
MODIFIER_DURATION_MIN = 0.5         # at MIN_INTERACTION_FRAMES
MODIFIER_DURATION_MAX = 1.0         # at 30+ frames

SIGNIFICANCE_THRESHOLD = 0.5        # interactions below this are discarded

# ──────────────────────────────────────────────────────
# Scoring weights (clip-level composite score)
# ──────────────────────────────────────────────────────
W_RICHNESS = 0.25                    # number of significant interactions
W_COMPLETENESS = 0.20               # penalty for cut interactions
W_CLASS_DIVERSITY = 0.15             # distinct thing classes in interactions
W_PAIR_DIVERSITY = 0.10             # distinct (classA, classB) pair types
W_MOTION_DIVERSITY = 0.10           # distinct motion relation types
W_LIFECYCLE = 0.10                   # participant lifecycle completeness
W_DENSITY = 0.10                     # interactions per second
RARE_CLASS_BONUS = 8                 # points per rare class present

# ──────────────────────────────────────────────────────
# Selection
# ──────────────────────────────────────────────────────
TARGET_CLIPS = 138                   # 55.35 min * 2.5
MAX_CLIPS_PER_SEQ = 5               # diversity across sequences

# ──────────────────────────────────────────────────────
# Frame sampling (two-level)
# ──────────────────────────────────────────────────────
SCAN_STEP = 5                        # L1: parse every 5th frame
REFINE_RADIUS = 200                  # L2: frame-by-frame within +/-200 of clip edges

# ──────────────────────────────────────────────────────
# Thing classes
# ──────────────────────────────────────────────────────
THING_CLASSES: dict[int, str] = {
    13: "trafficlight",
    16: "firehydrant",
    17: "chair",
    19: "trashcan",
    20: "person",
    23: "motorcycle",
    24: "car",
    25: "van",
    26: "bus",
    27: "truck",
}
RARE_CLASSES: set[int] = {23, 25, 17, 16, 26}  # motorcycle, van, chair, firehydrant, bus
PERSON_CLASS = 20

# Infrastructure classes: pairs where BOTH are infrastructure are invalid
INFRASTRUCTURE_CLASSES: set[int] = {13, 16, 17, 19}
