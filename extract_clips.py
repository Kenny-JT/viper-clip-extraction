#!/usr/bin/env python3
"""
VIPER Clip Extraction — Main Orchestrator.

Runs the full 7-phase pipeline:
  Phase 0: Parse bounding box CSVs (L1 scan)
  Phase 1: Build instance timelines
  Phase 2: Detect pairwise interactions
  Phase 3: Cluster interactions into events
  Phase 4: Generate candidate clips
  Phase 5: Score candidate clips
  Phase 6: Greedy selection
  Phase 7: Export (JSON + video)

Usage:
    python extract_clips.py [--bb-dir PATH] [--img-dir PATH] [--output-dir PATH]
                            [--no-video] [--target-clips N] [--max-per-seq N]
                            [--verbose]
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

# Ensure project root is on sys.path for imports
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config as cfg
from phases.parse_bb import parse_all_sequences_l1, get_sequence_frame_range
from phases.build_timelines import build_timelines
from phases.detect_interactions import detect_interactions
from phases.cluster_events import cluster_interactions
from phases.generate_clips import generate_candidates
from phases.score_clips import score_all_clips
from phases.select_clips import select_clips, generate_report
from phases.export import export_metadata, export_all_videos

logger = logging.getLogger("viper_extract")


def setup_logging(output_dir: Path, verbose: bool = False) -> None:
    """Configure logging to both console and file."""
    log_dir = output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    level = logging.DEBUG if verbose else logging.INFO
    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"

    logging.basicConfig(level=level, format=fmt, handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(log_dir / "extraction.log", mode="w"),
    ])


def run_pipeline(bb_dir: Path | None = None,
                 img_dir: Path | None = None,
                 output_dir: Path | None = None,
                 export_video: bool = True,
                 target_clips: int | None = None,
                 max_per_seq: int | None = None) -> None:
    """Execute the full clip extraction pipeline."""

    bb_dir = bb_dir or cfg.BB_DIR
    output_dir = output_dir or cfg.OUTPUT_DIR

    t_start = time.time()

    # ────────────────────────────────────────────────────
    # Phase 0: Parse Bounding Boxes (L1 scan)
    # ────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("Phase 0: Parsing bounding box data (L1 scan)")
    logger.info("=" * 60)
    t0 = time.time()
    seq_bboxes = parse_all_sequences_l1(bb_dir)
    logger.info("Phase 0 done in %.1f s — %d sequences", time.time() - t0, len(seq_bboxes))

    if not seq_bboxes:
        logger.error("No sequences found. Check BB_DIR: %s", bb_dir)
        return

    # ────────────────────────────────────────────────────
    # Phase 1: Build Instance Timelines
    # ────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("Phase 1: Building instance timelines")
    logger.info("=" * 60)
    t0 = time.time()
    timelines_by_seq = {}
    for seq_id, frame_bboxes in seq_bboxes.items():
        timelines_by_seq[seq_id] = build_timelines(frame_bboxes)
    logger.info("Phase 1 done in %.1f s", time.time() - t0)

    # ────────────────────────────────────────────────────
    # Phase 2: Detect Pairwise Interactions
    # ────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("Phase 2: Detecting pairwise interactions")
    logger.info("=" * 60)
    t0 = time.time()
    interactions_by_seq = {}
    for seq_id, frame_bboxes in seq_bboxes.items():
        timelines = timelines_by_seq[seq_id]
        interactions_by_seq[seq_id] = detect_interactions(frame_bboxes, timelines)
    logger.info("Phase 2 done in %.1f s", time.time() - t0)

    # ────────────────────────────────────────────────────
    # Phase 3: Cluster Interactions into Events
    # ────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("Phase 3: Clustering interactions into events")
    logger.info("=" * 60)
    t0 = time.time()
    events_by_seq = {}
    for seq_id, interactions in interactions_by_seq.items():
        events_by_seq[seq_id] = cluster_interactions(interactions)
    total_events = sum(len(v) for v in events_by_seq.values())
    logger.info("Phase 3 done in %.1f s — %d events total", time.time() - t0, total_events)

    # ────────────────────────────────────────────────────
    # Phase 4: Generate Candidate Clips
    # ────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("Phase 4: Generating candidate clips")
    logger.info("=" * 60)
    t0 = time.time()
    all_candidates = []
    for seq_id, events in events_by_seq.items():
        _, seq_last = get_sequence_frame_range(seq_id, bb_dir)
        candidates = generate_candidates(
            seq_id, events, interactions_by_seq[seq_id], seq_last, bb_dir,
        )
        all_candidates.extend(candidates)
    logger.info("Phase 4 done in %.1f s — %d candidates total",
                time.time() - t0, len(all_candidates))

    if not all_candidates:
        logger.error("No candidate clips generated. Aborting.")
        return

    # ────────────────────────────────────────────────────
    # Phase 5: Score Candidate Clips
    # ────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("Phase 5: Scoring candidate clips")
    logger.info("=" * 60)
    t0 = time.time()
    all_candidates = score_all_clips(all_candidates, timelines_by_seq)
    logger.info("Phase 5 done in %.1f s", time.time() - t0)

    # ────────────────────────────────────────────────────
    # Phase 6: Greedy Selection
    # ────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("Phase 6: Selecting clips (greedy)")
    logger.info("=" * 60)
    t0 = time.time()
    selected = select_clips(all_candidates, target_clips, max_per_seq)
    report = generate_report(selected)
    logger.info("Phase 6 done in %.1f s", time.time() - t0)

    # ────────────────────────────────────────────────────
    # Phase 7: Export
    # ────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("Phase 7: Exporting results")
    logger.info("=" * 60)
    t0 = time.time()

    json_path = export_metadata(selected, report, timelines_by_seq, output_dir)
    logger.info("Metadata: %s", json_path)

    if export_video:
        n_ok = export_all_videos(selected, output_dir, img_dir)
        logger.info("Videos exported: %d / %d", n_ok, len(selected))
    else:
        logger.info("Video export skipped (--no-video)")

    logger.info("Phase 7 done in %.1f s", time.time() - t0)

    # ────────────────────────────────────────────────────
    # Summary
    # ────────────────────────────────────────────────────
    elapsed = time.time() - t_start
    logger.info("=" * 60)
    logger.info("PIPELINE COMPLETE in %.1f s (%.1f min)", elapsed, elapsed / 60)
    logger.info("  Clips selected:  %d", report.get("total_clips", 0))
    logger.info("  Total duration:  %.1f s", report.get("total_duration_s", 0))
    logger.info("  Avg score:       %.1f", report.get("avg_score", 0))
    logger.info("  Sequences used:  %d / %d",
                report.get("sequences_used", 0), report.get("sequences_total", 47))
    logger.info("  Output dir:      %s", output_dir)
    logger.info("=" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="VIPER interaction-driven clip extraction pipeline",
    )
    parser.add_argument("--bb-dir", type=Path, default=None,
                        help=f"Bounding box directory (default: {cfg.BB_DIR})")
    parser.add_argument("--img-dir", type=Path, default=None,
                        help=f"Image directory (default: {cfg.IMG_DIR})")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help=f"Output directory (default: {cfg.OUTPUT_DIR})")
    parser.add_argument("--no-video", action="store_true",
                        help="Skip video export (metadata only)")
    parser.add_argument("--target-clips", type=int, default=None,
                        help=f"Target number of clips (default: {cfg.TARGET_CLIPS})")
    parser.add_argument("--max-per-seq", type=int, default=None,
                        help=f"Max clips per sequence (default: {cfg.MAX_CLIPS_PER_SEQ})")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Enable debug logging")

    args = parser.parse_args()

    output_dir = args.output_dir or cfg.OUTPUT_DIR
    setup_logging(output_dir, args.verbose)

    logger.info("VIPER Clip Extraction Pipeline")
    logger.info("  BB dir:      %s", args.bb_dir or cfg.BB_DIR)
    logger.info("  IMG dir:     %s", args.img_dir or cfg.IMG_DIR)
    logger.info("  Output dir:  %s", output_dir)
    logger.info("  Target:      %d clips", args.target_clips or cfg.TARGET_CLIPS)

    run_pipeline(
        bb_dir=args.bb_dir,
        img_dir=args.img_dir,
        output_dir=output_dir,
        export_video=not args.no_video,
        target_clips=args.target_clips,
        max_per_seq=args.max_per_seq,
    )


if __name__ == "__main__":
    main()
