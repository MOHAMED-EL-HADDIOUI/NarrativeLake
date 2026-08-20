"""Frame → video encoding.

Primary path: ffmpeg (MP4, H.264 + AAC), used when the binary is on PATH.
Fallback path: a dependency-free MJPEG-AVI muxer written in pure Python —
interleaved video ('00dc' JPEG chunks) + PCM audio ('01wb' chunks) with a
proper AVI 1.0 header and idx1 index, so the episode is a single playable
file with narration even on machines without ffmpeg, or when an ffmpeg
encode fails mid-flight.
"""
from __future__ import annotations

import io
import logging
import shutil
import struct
import subprocess
import wave
from pathlib import Path

from PIL import Image

log = logging.getLogger(__name__)


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


# ----------------------------------------------------------------------
# pure-python MJPEG AVI (video + interleaved PCM audio)
# ----------------------------------------------------------------------
class MjpegAviWriter:
    """Minimal AVI 1.0 muxer: MJPG video stream + PCM 16-bit audio stream."""

    def __init__(self, path: Path, width: int, height: int, fps: int,
                 audio_rate: int | None = None, jpeg_quality: int = 85):
        self.path = Path(path)
        self.w, self.h, self.fps = width, height, fps
        self.audio_rate = audio_rate
        self.quality = jpeg_quality
        self.video_chunks: list[bytes] = []
        self.audio_chunks: list[bytes] = []
        self.frames = 0

    def add_video_frame(self, img: Image.Image, audio_pcm: bytes = b"") -> None:
        buf = io.BytesIO()
        img.convert("RGB").save(buf, "JPEG", quality=self.quality)
        self.video_chunks.append(buf.getvalue())
        if audio_pcm:
            self.audio_chunks.append(audio_pcm)
        self.frames += 1

    def close(self) -> None:
        has_audio = self.audio_rate is not None and bool(self.audio_chunks)
        n_streams = 2 if has_audio else 1
        max_frame = max((len(c) for c in self.video_chunks), default=1)
        us_per_frame = int(1_000_000 / self.fps)

        # ---- hdrl -------------------------------------------------------
        avih = struct.pack(
            "<14I", us_per_frame, max_frame * self.fps, 0,
            0x10,                     # AVIF_HASINDEX
            self.frames, 0, n_streams,
            max_frame, self.w, self.h, 0, 0, 0, 0)
        strh_v = struct.pack(
            "<4s4sIHHIIIIII", b"vids", b"MJPG", 0, 0, 0, 0,
            1, self.fps, 0, self.frames, max_frame) + \
            struct.pack("<Ii", 0xFFFFFFFF, 0) + \
            struct.pack("<4h", 0, 0, self.w, self.h)
        strf_v = struct.pack(
            "<IiiHHIIiiII", 40, self.w, self.h, 1, 24,
            int.from_bytes(b"MJPG", "little"), self.w * self.h * 3, 0, 0, 0, 0)
        strl = _list(b"strl", _chunk(b"strh", strh_v) + _chunk(b"strf", strf_v))

        audio_bytes = b"".join(self.audio_chunks) if has_audio else b""
        if has_audio:
            sr = self.audio_rate
            block = 2
            strh_a = struct.pack(
                "<4s4sIHHIIIIII", b"auds", b"\x00\x00\x00\x00", 0, 0, 0, 0,
                block, sr * block, 0,
                len(audio_bytes) // block, block) + \
                struct.pack("<Ii", 0xFFFFFFFF, block) + \
                struct.pack("<4h", 0, 0, 0, 0)
            strf_a = struct.pack("<HHIIHH", 1, 1, sr, sr * block, block, 16)
            strl += _list(b"strl", _chunk(b"strh", strh_a) + _chunk(b"strf", strf_a))

        hdrl = _list(b"hdrl", _chunk(b"avih", avih) + strl)

        # ---- movi --------------------------------------------------------
        movi_body = bytearray()
        idx_entries = bytearray()
        for i in range(self.frames):
            off = len(movi_body)
            v = self.video_chunks[i]
            if len(v) % 2:
                v += b"\x00"
            movi_body += _chunk(b"00dc", v)
            idx_entries += struct.pack("<4sIII", b"00dc", 0x10, off, len(v))
            if has_audio and i < len(self.audio_chunks):
                off = len(movi_body)
                a = self.audio_chunks[i]
                if len(a) % 2:
                    a += b"\x00"
                movi_body += _chunk(b"01wb", a)
                idx_entries += struct.pack("<4sIII", b"01wb", 0x10, off, len(a))
        movi = _list(b"movi", bytes(movi_body))
        idx1 = _chunk(b"idx1", bytes(idx_entries))

        body = b"AVI " + hdrl + movi + idx1
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("wb") as fh:
            fh.write(b"RIFF" + struct.pack("<I", len(body)) + body)
        log.info("wrote %s (%d frames, %d bytes)", self.path.name,
                 self.frames, self.path.stat().st_size)


def _chunk(fourcc: bytes, data: bytes) -> bytes:
    pad = b"\x00" if len(data) % 2 else b""
    return fourcc + struct.pack("<I", len(data)) + data + pad


def _list(list_type: bytes, body: bytes) -> bytes:
    return b"LIST" + struct.pack("<I", len(body) + 4) + list_type + body


# ----------------------------------------------------------------------
# public API
# ----------------------------------------------------------------------
def encode_video(frames: list[Image.Image], audio_wav: Path | None,
                 out_path: Path, width: int, height: int, fps: int) -> dict:
    """Encode frames (+ optional narration wav) to the best available format.

    Returns metadata: {path, format, frames, ffmpeg: bool}.
    """
    out_path = Path(out_path)
    if ffmpeg_available():
        try:
            return _encode_ffmpeg(frames, audio_wav, out_path, width, height, fps)
        except (RuntimeError, OSError) as exc:
            # a failing ffmpeg (bad input, missing codec, crashed mid-encode)
            # must degrade the pipeline, never break it
            log.warning("ffmpeg failed (%s) — falling back to the pure-Python "
                        "MJPEG-AVI encoder", str(exc)[:200])
            out_path.with_suffix(".mp4").unlink(missing_ok=True)
    else:
        log.info("ffmpeg not found — using the pure-Python MJPEG-AVI fallback")
    return _encode_mjpeg(frames, audio_wav, out_path.with_suffix(".avi"),
                         width, height, fps)


def _encode_ffmpeg(frames, audio_wav, out_path, width, height, fps) -> dict:
    out_path = out_path.with_suffix(".mp4")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
    ]
    if audio_wav and Path(audio_wav).exists():
        cmd += ["-i", str(audio_wav), "-c:a", "aac", "-shortest"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-crf", "23", "-preset", "fast", str(out_path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    for img in frames:
        proc.stdin.write(img.convert("RGB").tobytes())
    proc.stdin.close()
    err = proc.communicate()[1]
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {err.decode(errors='replace')[:500]}")
    return {"path": str(out_path), "format": "mp4", "frames": len(frames),
            "ffmpeg": True}


def _encode_mjpeg(frames, audio_wav, out_path, width, height, fps) -> dict:
    audio_rate = audio_pcm = None
    if audio_wav and Path(audio_wav).exists():
        with wave.open(str(audio_wav), "rb") as wf:
            audio_rate = wf.getframerate()
            audio_pcm = wf.readframes(wf.getnframes())
            channels = wf.getnchannels()
            if channels != 1:  # average to mono
                import array
                samples = array.array("h", audio_pcm)
                audio_pcm = array.array(
                    "h", [sum(samples[i:i + channels]) // channels
                          for i in range(0, len(samples), channels)]).tobytes()

    bytes_per_frame = (2 * audio_rate // fps) if audio_rate else 0
    writer = MjpegAviWriter(out_path, width, height, fps,
                            audio_rate=audio_rate)
    cursor = 0
    for img in frames:
        chunk = audio_pcm[cursor:cursor + bytes_per_frame] if audio_pcm else b""
        cursor += bytes_per_frame
        writer.add_video_frame(img, chunk)
    writer.close()
    return {"path": str(out_path), "format": "avi-mjpeg", "frames": len(frames),
            "ffmpeg": False}
