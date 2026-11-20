#!/usr/bin/env python3
"""Recover complete multi-car sequences from a ZIP, including a truncated ZIP.

The published 2026_10_20.zip has no central directory, but 7-Zip can scan its
local file headers.  This tool only extracts sequences whose listing contains
enough RGB, LiDAR, and pose files, then verifies every listed member on disk.
An incomplete tail sequence is never silently admitted to training.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import zipfile


SEQUENCE_RE = re.compile(r"^sequence_\d{4}$")


def seven_zip_listing(archive: Path) -> tuple[list[str], int, str]:
    executable = shutil.which("7z")
    if executable is None:
        raise RuntimeError("7z is required to recover/list this archive")
    result = subprocess.run(
        [executable, "l", "-ba", str(archive)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    members = []
    for line in result.stdout.splitlines():
        # -ba emits: date, time, attributes, size, packed-size, path.
        fields = line.split(maxsplit=5)
        if len(fields) != 6:
            continue
        member = fields[5]
        parts = PurePosixPath(member).parts
        if not parts or not SEQUENCE_RE.fullmatch(parts[0]):
            continue
        if any(part in ("", ".", "..") for part in parts):
            raise ValueError(f"Unsafe archive member: {member!r}")
        members.append(member)
    if not members:
        raise RuntimeError(
            f"7z found no sequence members in {archive}; stderr={result.stderr.strip()!r}"
        )
    return members, result.returncode, result.stderr.strip()


def sequence_inventory(members: list[str]) -> dict[str, dict[str, list[str]]]:
    inventory: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for member in members:
        parts = PurePosixPath(member).parts
        if len(parts) != 3:
            continue
        sequence, category, filename = parts
        if category == "images" and filename.endswith(".npz"):
            inventory[sequence]["images"].append(member)
        elif category == "points" and filename.endswith(".bin"):
            inventory[sequence]["points"].append(member)
        elif category == "poses" and filename.endswith(".npz"):
            inventory[sequence]["poses"].append(member)
        elif category in {"calib", "intrinsics"}:
            inventory[sequence][category].append(member)
    return {
        sequence: {category: sorted(paths) for category, paths in categories.items()}
        for sequence, categories in sorted(inventory.items())
    }


def archive_has_central_directory(archive: Path) -> bool:
    try:
        with zipfile.ZipFile(archive) as handle:
            handle.infolist()
        return True
    except zipfile.BadZipFile:
        return False


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--min-frames", type=int, default=121)
    parser.add_argument("--sequence", action="append", default=[])
    parser.add_argument("--list-only", action="store_true")
    parser.add_argument("--compute-sha256", action="store_true")
    args = parser.parse_args(argv)

    archive = args.archive.resolve()
    if not archive.is_file():
        parser.error(f"archive does not exist: {archive}")
    if args.min_frames < 1:
        parser.error("--min-frames must be positive")
    if not args.list_only and args.output_root is None:
        parser.error("--output-root is required unless --list-only is used")

    members, listing_returncode, listing_warning = seven_zip_listing(archive)
    inventory = sequence_inventory(members)
    requested = set(args.sequence)
    unknown = sorted(requested - set(inventory))
    if unknown:
        raise ValueError(f"Requested sequences are absent from the recoverable listing: {unknown}")

    counts = {
        sequence: {
            category: len(categories.get(category, []))
            for category in ("images", "points", "poses", "calib", "intrinsics")
        }
        for sequence, categories in inventory.items()
    }
    recoverable = [
        sequence
        for sequence, row in counts.items()
        if min(row["images"], row["points"], row["poses"]) >= args.min_frames
        and (not requested or sequence in requested)
    ]
    skipped = {
        sequence: row
        for sequence, row in counts.items()
        if sequence not in recoverable and (not requested or sequence in requested)
    }
    cached_sha256 = None
    if args.output_root is not None:
        previous_report = args.output_root.resolve() / "extraction_report.json"
        if previous_report.is_file():
            try:
                previous = json.loads(previous_report.read_text(encoding="utf-8"))
                if (
                    previous.get("archive") == str(archive)
                    and previous.get("archive_size_bytes") == archive.stat().st_size
                ):
                    cached_sha256 = previous.get("archive_sha256")
            except (OSError, ValueError):
                pass
    report = {
        "archive": str(archive),
        "archive_size_bytes": archive.stat().st_size,
        "archive_sha256": sha256(archive) if args.compute_sha256 else cached_sha256,
        "central_directory_readable": archive_has_central_directory(archive),
        "seven_zip_listing_returncode": listing_returncode,
        "seven_zip_listing_warning": listing_warning or None,
        "minimum_frames": args.min_frames,
        "recoverable_sequences": recoverable,
        "skipped_sequences": skipped,
        "counts": counts,
    }
    print(json.dumps(report, indent=2), flush=True)
    if args.list_only:
        return
    if not recoverable:
        raise RuntimeError(f"No sequence has at least {args.min_frames} RGB/LiDAR/pose frames")

    output = args.output_root.resolve()
    output.mkdir(parents=True, exist_ok=True)
    executable = shutil.which("7z")
    patterns = [f"{sequence}/*" for sequence in recoverable]
    expected_members = [
        member
        for member in members
        if PurePosixPath(member).parts[0] in recoverable and PurePosixPath(member).suffix
    ]
    reused = all((output / PurePosixPath(member)).is_file() for member in expected_members)
    result = None
    if not reused:
        result = subprocess.run(
            [executable, "x", "-y", f"-o{output}", str(archive), *patterns],
            check=False,
        )

    missing: dict[str, list[str]] = {}
    for sequence in recoverable:
        expected = [
            member
            for member in expected_members
            if PurePosixPath(member).parts[0] == sequence
        ]
        absent = [member for member in expected if not (output / PurePosixPath(member)).is_file()]
        if absent:
            missing[sequence] = absent
    if missing:
        preview = {key: value[:5] for key, value in missing.items()}
        raise RuntimeError(f"Extraction verification failed; missing archive members: {preview}")

    report.update(
        {
            "output_root": str(output),
            "reused_verified_extraction": reused,
            "seven_zip_extract_returncode": None if result is None else result.returncode,
            "verification": "all listed files for every selected sequence exist",
        }
    )
    (output / "extraction_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    message = f"{'Reused' if reused else 'Recovered'} and verified {len(recoverable)} sequences under {output}."
    if result is not None:
        message += (
            f" 7z return code {result.returncode} is expected when the source ZIP "
            "lacks its central directory."
        )
    print(message, flush=True)


if __name__ == "__main__":
    main()
