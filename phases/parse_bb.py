"""
Phase 0: Parse Bounding Box Data.

Two-level parsing:
  L1 (scan)   — every SCAN_STEP-th frame for global interaction detection.
  L2 (refine) — every frame in a given range for precise boundary placement.
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path

from config import BB_DIR, SCAN_STEP, THING_CLASSES
from data_structures import BBox

logger = logging.getLogger(__name__)

# Type aliases
FrameBBoxes = dict[int, list[BBox]]          # frame_num -> [BBox, ...]
SeqBBoxes = dict[str, FrameBBoxes]           # seq_id   -> FrameBBoxes


def _parse_csv(path: Path) -> list[BBox]:
    """Parse a single frame CSV, keeping only thing-class rows."""
    bboxes: list[BBox] = []
    try:
        with open(path, newline="") as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) < 6:
                    continue
                try:
                    inst_id = int(row[0])
                    class_id = int(row[1])
                except ValueError:
                    continue
                if class_id not in THING_CLASSES:
                    continue
                try:
                    x1, y1, x2, y2 = float(row[2]), float(row[3]), float(row[4]), float(row[5])
                except ValueError:
                    continue
                bboxes.append(BBox(inst_id=inst_id, class_id=class_id,
                                   x1=x1, y1=y1, x2=x2, y2=y2))
    except FileNotFoundError:
        pass  # Missing CSV — some frames may lack thing instances
    except Exception as exc:
        logger.warning("Error parsing %s: %s", path, exc)
    return bboxes


def _list_frame_numbers(seq_dir: Path) -> list[int]:
    """Return sorted frame numbers present in a sequence bb directory."""
    frames: list[int] = []
    for p in seq_dir.iterdir():
        if p.suffix == ".csv":
            # Filename pattern: {seq}_{frame:05d}.csv
            try:
                frame_num = int(p.stem.split("_")[-1])
                frames.append(frame_num)
            except ValueError:
                continue
    frames.sort()
    return frames


def parse_all_sequences_l1(bb_dir: Path | None = None) -> SeqBBoxes:
    """
    L1 scan: parse every SCAN_STEP-th frame across all sequences.

    Returns
    -------
    dict  seq_id -> {frame_num: [BBox, ...]}
    """
    bb_dir = bb_dir or BB_DIR
    result: SeqBBoxes = {}

    seq_dirs = sorted(p for p in bb_dir.iterdir() if p.is_dir())
    logger.info("Found %d sequence directories in %s", len(seq_dirs), bb_dir)

    for seq_dir in seq_dirs:
        seq_id = seq_dir.name  # e.g. "039"
        all_frames = _list_frame_numbers(seq_dir)
        if not all_frames:
            logger.warning("Sequence %s has no CSV files", seq_id)
            continue

        frame_bboxes: FrameBBoxes = {}
        parsed_count = 0
        for frame_num in all_frames:
            # L1: sample every SCAN_STEP-th frame
            if frame_num % SCAN_STEP != 0:
                continue
            csv_path = seq_dir / f"{seq_id}_{frame_num:05d}.csv"
            bboxes = _parse_csv(csv_path)
            frame_bboxes[frame_num] = bboxes
            parsed_count += 1

        result[seq_id] = frame_bboxes
        logger.info("Seq %s: %d frames listed, %d parsed (L1), %d total bboxes",
                     seq_id, len(all_frames), parsed_count,
                     sum(len(v) for v in frame_bboxes.values()))

    return result


def parse_range_l2(seq_id: str, start: int, end: int,
                   bb_dir: Path | None = None) -> FrameBBoxes:
    """
    L2 refine: parse every frame in [start, end] for a single sequence.

    Used during Phase 4 boundary refinement.
    """
    bb_dir = bb_dir or BB_DIR
    seq_dir = bb_dir / seq_id
    if not seq_dir.is_dir():
        logger.warning("Sequence directory %s does not exist", seq_dir)
        return {}

    frame_bboxes: FrameBBoxes = {}
    for frame_num in range(start, end + 1):
        csv_path = seq_dir / f"{seq_id}_{frame_num:05d}.csv"
        bboxes = _parse_csv(csv_path)
        if bboxes:  # Only store non-empty frames
            frame_bboxes[frame_num] = bboxes

    return frame_bboxes


def get_sequence_frame_range(seq_id: str, bb_dir: Path | None = None) -> tuple[int, int]:
    """Return (first_frame, last_frame) for a sequence based on available CSVs."""
    bb_dir = bb_dir or BB_DIR
    seq_dir = bb_dir / seq_id
    frames = _list_frame_numbers(seq_dir)
    if not frames:
        return (0, 0)
    return (frames[0], frames[-1])
