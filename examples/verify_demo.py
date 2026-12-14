"""Verify the transcript and subtitle timeline for a synthetic demo clip."""

import argparse
from decimal import Decimal
from pathlib import Path
import re
import subprocess


TIMECODE = r"\d{2,}:[0-5]\d:[0-5]\d,\d{3}"
CUE_RANGE = re.compile(rf"({TIMECODE}) --> ({TIMECODE})")


def words(text: str) -> list[str]:
    """Normalize capitalization, punctuation, and line breaks for comparison."""
    return re.findall(r"[a-z0-9]+", text.casefold())


def seconds(timecode: str) -> Decimal:
    """Convert an SRT timecode to decimal seconds."""
    hours, minutes, remainder = timecode.replace(",", ".").split(":")
    return Decimal(hours) * 3600 + Decimal(minutes) * 60 + Decimal(remainder)


def verify(video: Path, expected: str) -> None:
    """Check both output files against the spoken text and the media duration."""
    duration = Decimal(subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(video),
        ],
        text=True,
    ).strip())
    transcript = video.with_suffix(".txt").read_text(encoding="utf-8")
    subtitle_file = video.with_suffix(".srt").read_text(encoding="utf-8").strip()
    expected_words = words(expected)
    if not expected_words or words(transcript) != expected_words:
        raise SystemExit(f"Unexpected transcript: {transcript!r}")

    previous_end = Decimal(0)
    subtitle_words = []
    for index, cue in enumerate(re.split(r"\n\s*\n", subtitle_file), start=1):
        lines = cue.splitlines()
        if len(lines) < 3 or lines[0] != str(index):
            raise SystemExit(f"Malformed subtitle cue {index}")
        match = CUE_RANGE.fullmatch(lines[1])
        if match is None:
            raise SystemExit(f"Malformed timecode in cue {index}: {lines[1]!r}")
        start, end = map(seconds, match.groups())
        if not previous_end <= start < end <= duration:
            raise SystemExit(f"Out-of-order or out-of-bounds cue {index}: {lines[1]}")
        previous_end = end
        subtitle_words.extend(words(" ".join(lines[2:])))

    if subtitle_words != expected_words:
        raise SystemExit(f"Unexpected subtitle text: {' '.join(subtitle_words)!r}")
    print(f"{video.name}: verified plain text and ordered SRT cues within {duration:.3f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("expected")
    args = parser.parse_args()
    verify(args.video, args.expected)
