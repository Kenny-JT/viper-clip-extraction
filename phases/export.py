"""
Phase 7: Export.

Two outputs:
  7a. Metadata JSON + summary CSV
  7b. Video files via ffmpeg (frames -> MP4)
"""

from __future__ import annotations

import csv
import json
import logging
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import config as cfg
from data_structures import CandidateClip
from phases.build_timelines import SeqTimelines

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────
# 7a. Metadata export
# ──────────────────────────────────────────────────────

def _serialize_clip(clip: CandidateClip, timelines: SeqTimelines) -> dict:
    """Serialize a single clip to JSON-friendly dict."""
    sig_interactions = []
    for ixn in clip.interactions:
        if ixn.is_significant:
            sig_interactions.append({
                "inst_a": ixn.inst_a,
                "class_a": cfg.THING_CLASSES.get(ixn.class_a, str(ixn.class_a)),
                "inst_b": ixn.inst_b,
                "class_b": cfg.THING_CLASSES.get(ixn.class_b, str(ixn.class_b)),
                "frames": [ixn.start_frame, ixn.end_frame],
                "motion_type": ixn.motion_type,
                "significance": round(ixn.significance, 3),
                "complete": (ixn.start_frame >= clip.start_frame
                             and ixn.end_frame <= clip.end_frame),
            })

    # Collect all visible instances
    all_instances = []
    seen_inst: set[int] = set()
    for ixn in clip.interactions:
        for inst_id in (ixn.inst_a, ixn.inst_b):
            if inst_id in seen_inst:
                continue
            seen_inst.add(inst_id)
            tl = timelines.get(inst_id)
            if tl:
                all_instances.append({
                    "inst_id": inst_id,
                    "class": cfg.THING_CLASSES.get(tl.class_id, str(tl.class_id)),
                    "present_frames": [tl.first_frame, tl.last_frame],
                    "lifecycle_complete": (tl.first_frame >= clip.start_frame
                                          and tl.last_frame <= clip.end_frame),
                })

    return {
        "clip_id": clip.clip_id,
        "sequence": clip.sequence,
        "start_frame": clip.start_frame,
        "end_frame": clip.end_frame,
        "duration_frames": clip.duration_frames,
        "duration_s": round(clip.duration_s, 2),
        "score": round(clip.score, 1),
        "score_breakdown": clip.score_breakdown,
        "significant_interactions": sig_interactions,
        "all_instances_visible": all_instances,
    }


def export_metadata(selected: list[CandidateClip],
                    report: dict,
                    timelines_by_seq: dict[str, SeqTimelines],
                    output_dir: Path | None = None) -> Path:
    """
    Export clip_selection.json and clip_selection_summary.csv.

    Returns path to the JSON file.
    """
    output_dir = output_dir or cfg.OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    # Gather all config params for reproducibility
    params = {
        k: v for k, v in vars(cfg).items()
        if k.isupper() and not k.startswith("_")
        and not callable(v) and not isinstance(v, type)
    }
    # Convert Path objects and sets to strings/lists for JSON
    serializable_params = {}
    for k, v in params.items():
        if isinstance(v, Path):
            serializable_params[k] = str(v)
        elif isinstance(v, set):
            serializable_params[k] = sorted(v)
        else:
            serializable_params[k] = v

    # Build clip list
    clips_data = []
    for clip in selected:
        tl = timelines_by_seq.get(clip.sequence, {})
        clips_data.append(_serialize_clip(clip, tl))

    output = {
        "version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "parameters": serializable_params,
        "summary": report,
        "clips": clips_data,
    }

    json_path = output_dir / "clip_selection.json"
    with open(json_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    logger.info("Wrote metadata to %s", json_path)

    # Summary CSV
    csv_path = output_dir / "clip_selection_summary.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["clip_id", "sequence", "start_frame", "end_frame",
                         "duration_s", "score"])
        for clip in selected:
            writer.writerow([clip.clip_id, clip.sequence, clip.start_frame,
                             clip.end_frame, round(clip.duration_s, 2),
                             round(clip.score, 1)])
    logger.info("Wrote summary CSV to %s", csv_path)

    return json_path


# ──────────────────────────────────────────────────────
# 7b. Video export
# ──────────────────────────────────────────────────────

def _collect_frame_paths(clip: CandidateClip,
                         img_dir: Path | None = None) -> list[Path]:
    """
    Collect actual frame file paths for a clip.

    VIPER frames may not be perfectly sequential, so we list actual files
    and filter to [start, end].
    """
    img_dir = img_dir or cfg.IMG_DIR
    seq_dir = img_dir / clip.sequence

    if not seq_dir.is_dir():
        logger.warning("Image directory %s not found", seq_dir)
        return []

    # List all frame files and filter to clip range
    frame_paths: list[tuple[int, Path]] = []
    for p in seq_dir.iterdir():
        if p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        try:
            frame_num = int(p.stem.split("_")[-1])
        except ValueError:
            continue
        if clip.start_frame <= frame_num <= clip.end_frame:
            frame_paths.append((frame_num, p))

    frame_paths.sort(key=lambda x: x[0])
    return [p for _, p in frame_paths]


def export_clip_video(clip: CandidateClip,
                      output_dir: Path | None = None,
                      img_dir: Path | None = None) -> Path | None:
    """
    Encode a single clip as MP4 using ffmpeg concat demuxer.

    Returns path to the output MP4, or None on failure.
    """
    output_dir = output_dir or cfg.OUTPUT_DIR
    video_dir = output_dir / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)

    frame_paths = _collect_frame_paths(clip, img_dir)
    if not frame_paths:
        logger.error("No frames found for clip %s", clip.clip_id)
        return None

    output_path = video_dir / f"{clip.clip_id}.mp4"
    frame_duration = 1.0 / cfg.FPS

    # Write temporary frame list for ffmpeg concat demuxer
    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False)
    list_path = tmp.name
    try:
        with tmp:
            for fp in frame_paths:
                # Use forward slashes for ffmpeg compatibility
                tmp.write(f"file '{fp.as_posix()}'\n")
                tmp.write(f"duration {frame_duration:.4f}\n")
            # Repeat last frame (ffmpeg concat needs it for last duration)
            tmp.write(f"file '{frame_paths[-1].as_posix()}'\n")

        cmd = [
            "ffmpeg", "-y",
            "-f", "concat", "-safe", "0",
            "-i", list_path,
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", "18",
            "-pix_fmt", "yuv420p",
            "-r", str(cfg.FPS),
            "-movflags", "+faststart",
            str(output_path),
        ]

        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if result.returncode != 0:
            logger.error("ffmpeg failed for %s: %s", clip.clip_id, result.stderr[:500])
            return None

        logger.info("Exported video: %s (%d frames)", output_path.name, len(frame_paths))
        return output_path

    except subprocess.TimeoutExpired:
        logger.error("ffmpeg timed out for clip %s", clip.clip_id)
        return None
    except FileNotFoundError:
        logger.error("ffmpeg not found. Install ffmpeg to export videos.")
        return None
    finally:
        try:
            Path(list_path).unlink(missing_ok=True)
        except Exception:
            pass


def export_all_videos(selected: list[CandidateClip],
                      output_dir: Path | None = None,
                      img_dir: Path | None = None) -> int:
    """
    Export all selected clips as MP4 videos.

    Returns count of successfully exported videos.
    """
    success = 0
    failed = 0

    for i, clip in enumerate(selected, 1):
        logger.info("Exporting video %d/%d: %s", i, len(selected), clip.clip_id)
        result = export_clip_video(clip, output_dir, img_dir)
        if result is not None:
            success += 1
        else:
            failed += 1

    logger.info("Video export complete: %d success, %d failed", success, failed)
    return success
