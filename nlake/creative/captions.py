"""Caption generation: word timings → SRT.

Uses the per-word timestamps from the TTS result so captions are exactly in
sync with the narration track, grouped into readable 3-6 word cues.
"""
from __future__ import annotations

import re
from pathlib import Path

from nlake.creative.tts import NarrationResult, WordTiming


def _srt_time(seconds: float) -> str:
    ms = int(round(seconds * 1000))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _clean(word: str) -> str:
    return re.sub(r"[^\w’'%$€£.,!?-]", "", word)


def group_cues(words: list[WordTiming], max_words: int = 5,
               max_gap_s: float = 0.55) -> list[tuple[float, float, str]]:
    """Group word timings into caption cues."""
    cues: list[tuple[float, float, str]] = []
    current: list[WordTiming] = []

    def flush() -> None:
        if not current:
            return
        text = " ".join(_clean(w.word) for w in current).strip()
        if text:
            cues.append((current[0].start_s, current[-1].end_s, text))
        current.clear()

    for w in words:
        if current:
            gap = w.start_s - current[-1].end_s
            if gap > max_gap_s or len(current) >= max_words:
                flush()
        current.append(w)
    flush()
    return cues


def write_srt(narration: NarrationResult, out_path: Path,
              time_offset_s: float = 0.0) -> int:
    """Write an SRT file from narration timings. Returns cue count."""
    cues = group_cues(narration.words)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for i, (start, end, text) in enumerate(cues, start=1):
        lines += [
            str(i),
            f"{_srt_time(start + time_offset_s)} --> {_srt_time(end + time_offset_s)}",
            text,
            "",
        ]
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return len(cues)
