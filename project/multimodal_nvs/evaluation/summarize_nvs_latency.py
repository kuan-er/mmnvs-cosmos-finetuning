#!/usr/bin/env python3
"""Summarize measured 121-frame generation followed by timeline sampling."""
import argparse
import json
from pathlib import Path
import statistics


def summarize(path, warmup):
    rows = json.loads(path.read_text())
    if any(row.get("resumed_from_checkpoints") for row in rows):
        raise ValueError("A benchmark must not reuse generated-frame checkpoints")
    if any(
        row.get("model_frames") != 121
        or row["conditioning_mode"] != "chunked-sensor-fusion"
        for row in rows
    ):
        raise ValueError("Expected actual 121-frame chunked sensor-fusion generation")
    for row in rows:
        selected = row["selected_model_indices"]
        if selected[0] != 0 or selected[-1] != 120 or len(selected) != row["useful_frames"]:
            raise ValueError("Unexpected interpolation/sampling indices")
    measured = rows[warmup:]
    if not measured:
        raise ValueError("No measured segments after warmup")
    requests = sum(row["inference_seconds"] for row in measured)
    wall = sum(row["segment_wall_seconds"] for row in measured)
    timeline = sum(row["new_timeline_frames"] for row in measured)
    generated = sum(row["retained_generated_frames"] for row in measured)
    return dict(source=str(path.resolve()), warmup_segments=warmup, measured_segments=len(measured),
        model_frames_per_request=121, new_timeline_frames=timeline, retained_generated_frames=generated,
        total_request_seconds=requests, total_segment_seconds=wall,
        mean_request_seconds=requests / len(measured),
        median_request_seconds=statistics.median(row["inference_seconds"] for row in measured),
        request_seconds_per_model_frame=requests / (121 * len(measured)),
        request_seconds_per_new_timeline_frame=requests / timeline,
        segment_seconds_per_new_timeline_frame=wall / timeline,
        request_seconds_per_retained_generated_frame=requests / generated,
        segment_seconds_per_retained_generated_frame=wall / generated,
        timing_scope=measured[0]["timing_scope"], segments=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("metadata", nargs="+", type=Path)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    report = [summarize(path, args.warmup) for path in args.metadata]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    for result in report:
        print(json.dumps({k: v for k, v in result.items() if k != "segments"}, indent=2))


if __name__ == "__main__":
    main()
