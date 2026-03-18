# VIPER Clip Extraction

Interaction-driven clip extraction pipeline for the VIPER val split (47 sequences, ~55 min). Selects ~138 short clips (5-10s) where object-object spatial and motion relationships are richest, for downstream SGG annotation.

## Prerequisites

- Python 3.10+
- `numpy`
- `ffmpeg` on PATH (only needed for video export)

```bash
pip install numpy
```

## Data Layout

The script expects the standard VIPER extracted directory structure:

```
{VIPER_ROOT}/
├── img/          # {seq:03d}/{seq}_{frame:05d}.jpg
├── bb/           # {seq:03d}/{seq}_{frame:05d}.csv  (bounding boxes)
├── inst/         # instance masks (not used by this pipeline)
└── cls/          # class masks (not used by this pipeline)
```

Default root: `/u/jtu9/scratch/sgg/datasets/viper/val/extracted/val`

## Usage

Run from the `viper/` directory:

```bash
# Full pipeline (metadata + videos)
python extract_clips.py

# Metadata only (skip ffmpeg encoding — much faster)
python extract_clips.py --no-video

# Custom paths
python extract_clips.py \
  --bb-dir /path/to/bb \
  --img-dir /path/to/img \
  --output-dir ./my_output

# Adjust selection targets
python extract_clips.py --target-clips 100 --max-per-seq 3

# Debug logging
python extract_clips.py --verbose
```

### CLI Options

| Flag | Default | Description |
|------|---------|-------------|
| `--bb-dir` | `config.BB_DIR` | Bounding box CSV directory |
| `--img-dir` | `config.IMG_DIR` | Frame image directory (for video export) |
| `--output-dir` | `./output` | Where to write results |
| `--no-video` | off | Skip MP4 export, produce metadata only |
| `--target-clips` | 138 | Target number of clips to select |
| `--max-per-seq` | 5 | Max clips per sequence (diversity) |
| `--verbose` / `-v` | off | Enable debug-level logging |

## Output

```
output/
├── clip_selection.json         # Full metadata (parameters, scores, interactions per clip)
├── clip_selection_summary.csv  # Quick reference: clip_id, seq, start, end, duration, score
├── videos/                     # One MP4 per selected clip (if --no-video not set)
│   ├── 039_00450_00590.mp4
│   └── ...
└── logs/
    └── extraction.log          # Per-phase timing, warnings, stats
```

### `clip_selection.json` structure

```jsonc
{
  "version": "1.0",
  "generated_at": "2026-03-15T...",
  "parameters": { /* all config constants for reproducibility */ },
  "summary": {
    "total_clips": 138,
    "total_duration_s": 1120.5,
    "avg_score": 68.3,
    "sequences_used": 42,
    "thing_class_coverage": { "car": 280, "person": 245, ... },
    "rare_class_coverage": { "motorcycle": 12, "van": 8, ... },
    "motion_type_distribution": { "approaching": 95, ... }
  },
  "clips": [
    {
      "clip_id": "039_00450_00590",
      "sequence": "039",
      "start_frame": 450, "end_frame": 590,
      "duration_s": 9.33,
      "score": 78.5,
      "score_breakdown": { "richness": 75.0, "completeness": 88.0, ... },
      "significant_interactions": [ ... ],
      "all_instances_visible": [ ... ]
    }
  ]
}
```

## Pipeline Phases

| Phase | Module | What it does |
|-------|--------|-------------|
| 0 | `phases/parse_bb.py` | Parse bbox CSVs — L1 scan every 5th frame (~10K frames total) |
| 1 | `phases/build_timelines.py` | Group bboxes into per-instance trajectories, compute speed |
| 2 | `phases/detect_interactions.py` | Pairwise proximity, span merging, motion classification (5 types), significance scoring |
| 3 | `phases/cluster_events.py` | Merge overlapping interactions into temporal events |
| 4 | `phases/generate_clips.py` | Cut clips around events (3 cases: fits / too short / too long), refine boundaries |
| 5 | `phases/score_clips.py` | 7-dimensional scoring + rare class bonus |
| 6 | `phases/select_clips.py` | Greedy selection: rare-class coverage first, then score-ranked fill |
| 7 | `phases/export.py` | Write JSON + CSV + encode MP4s via ffmpeg |

## Tuning Parameters

All constants live in `config.py`. Key ones to adjust:

| Parameter | Default | Effect |
|-----------|---------|--------|
| `PROXIMITY_THRESHOLD_PX` | 100 | Larger = more interactions detected (looser pairing) |
| `SIGNIFICANCE_THRESHOLD` | 0.5 | Lower = more interactions pass filter |
| `TARGET_CLIPS` | 138 | Total clips to select |
| `MAX_CLIPS_PER_SEQ` | 5 | Caps per-sequence clips for diversity |
| `SCAN_STEP` | 5 | L1 sampling rate. Lower = more accurate but slower |

## Estimated Runtime

15-30 min on cluster (phases 0+2 are I/O and CPU bound; phase 7 video export ~7 min).  
With `--no-video`: under 10 min.
