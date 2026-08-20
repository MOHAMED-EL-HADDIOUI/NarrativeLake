"""Text-to-speech adapters.

  * LocalTTS       — offline, deterministic narration synthesizer. It is not
                     a voice model: it produces a *timed narration track* —
                     per-word amplitude envelopes shaped into speech-like
                     bursts on a soft carrier — so episodes always have a
                     real, audible, caption-synced audio track with zero
                     dependencies or keys. Swap in a real TTS by pointing
                     config at elevenlabs (or any provider) — the interface
                     (synthesize(text) → wav path + word timings) is the same.
  * ElevenLabsTTS  — calls the ElevenLabs API when `elevenlabs` + key exist.

Both return a NarrationResult with per-word timestamps, which the caption
generator and the video compositor consume for exact sync.
"""
from __future__ import annotations

import logging
import math
import os
import re
import struct
import wave
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)


@dataclass
class WordTiming:
    word: str
    start_s: float
    end_s: float


@dataclass
class NarrationResult:
    wav_path: Path
    duration_s: float
    words: list[WordTiming] = field(default_factory=list)
    provider: str = "local"

    def to_dict(self) -> dict:
        return {
            "wav_path": str(self.wav_path),
            "duration_s": round(self.duration_s, 2),
            "provider": self.provider,
            "words": [
                {"word": w.word, "start_s": round(w.start_s, 3),
                 "end_s": round(w.end_s, 3)}
                for w in self.words
            ],
        }


def _tokenize(text: str) -> list[str]:
    return [w for w in re.split(r"\s+", text.strip()) if w]


class LocalTTS:
    """Deterministic speech-like synthesizer (stdlib-only).

    Model per word: a voiced carrier (two detuned sinusoids) shaped by an
    attack/decay envelope, with a per-syllable amplitude ripple, plus a
    breath-noise floor. Pitch contour falls gently across the sentence —
    enough structure that it reads as narration cadence, not a beep.
    """

    name = "local"

    def __init__(self, sample_rate: int = 22050, words_per_minute: int = 150,
                 base_pitch: float = 175.0, seed: int = 7):
        self.sr = sample_rate
        self.wpm = words_per_minute
        self.base_pitch = base_pitch
        self._rng_state = seed

    def _rand(self) -> float:
        # tiny LCG so runs are deterministic without touching random state
        self._rng_state = (self._rng_state * 1103515245 + 12345) & 0x7FFFFFFF
        return self._rng_state / 0x7FFFFFFF

    def _word_duration(self, word: str) -> float:
        seconds_per_word = 60.0 / self.wpm
        syllables = max(1, len(re.findall(r"[aeiouy]", word.lower())))
        return seconds_per_word * (0.72 + 0.22 * min(syllables, 3)) * (
            1.15 if word[-1] in ".!?" else 1.0)

    def _render_word(self, word: str, pitch: float, dur: float) -> list[float]:
        n = int(dur * self.sr)
        out = [0.0] * n
        syll = max(1, len(re.findall(r"[aeiouy]", word.lower())))
        ripple_hz = 3.5 + syll  # syllabic ripple
        for i in range(n):
            t = i / self.sr
            # attack/decay envelope with a mid-word swell
            attack = min(1.0, i / max(1, int(0.02 * self.sr)))
            release = min(1.0, (n - i) / max(1, int(0.03 * self.sr)))
            env = attack * release * (0.75 + 0.25 * math.sin(
                2 * math.pi * ripple_hz * t - math.pi / 2))
            carrier = (
                0.62 * math.sin(2 * math.pi * pitch * t)
                + 0.28 * math.sin(2 * math.pi * pitch * 2.01 * t)
                + 0.10 * math.sin(2 * math.pi * pitch * 3.02 * t)
            )
            breath = (self._rand() * 2 - 1) * 0.02
            out[i] = (carrier * env * 0.5) + breath
        return out

    def synthesize(self, text: str, out_path: Path) -> NarrationResult:
        words = _tokenize(text)
        timings: list[WordTiming] = []
        samples: list[float] = []
        cursor = 0.0
        n_words = len(words)
        for idx, word in enumerate(words):
            dur = self._word_duration(word)
            # gentle falling contour across the sentence
            pitch = self.base_pitch * (1.08 - 0.10 * (idx / max(1, n_words - 1)))
            samples.extend(self._render_word(word, pitch, dur))
            timings.append(WordTiming(word=word, start_s=cursor,
                                      end_s=cursor + dur))
            cursor += dur
            # inter-word gap, longer after punctuation
            gap = 0.10 + (0.22 if word[-1] in ",;:" else 0.06) + (
                0.12 if word[-1] in ".!?" else 0.0)
            samples.extend([0.0] * int(gap * self.sr))
            cursor += gap

        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        frames = bytearray()
        for s in samples:
            v = max(-1.0, min(1.0, s))
            frames += struct.pack("<h", int(v * 32767))
        with wave.open(str(out_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.sr)
            wf.writeframes(bytes(frames))

        return NarrationResult(wav_path=out_path, duration_s=cursor,
                               words=timings, provider="local")


class ElevenLabsTTS:
    """Real neural TTS via ElevenLabs (requires SDK + key)."""

    name = "elevenlabs"

    def __init__(self, voice_id: str, sample_rate: int = 22050,
                 words_per_minute: int = 150):
        from elevenlabs.client import ElevenLabs
        self._client = ElevenLabs(api_key=os.environ.get("ELEVENLABS_API_KEY"))
        self.voice_id = voice_id
        self.sr = sample_rate
        self.wpm = words_per_minute

    def synthesize(self, text: str, out_path: Path) -> NarrationResult:
        audio = self._client.text_to_speech.convert(
            voice_id=self.voice_id, text=text,
            model_id="eleven_multilingual_v2",
            output_format="pcm_22050",
        )
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        data = b"".join(chunk if isinstance(chunk, bytes) else bytes(chunk)
                        for chunk in audio)
        with wave.open(str(out_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.sr)
            wf.writeframes(data)
        duration = len(data) / 2 / self.sr
        # timing: distribute words evenly (API alignment not used)
        words = _tokenize(text)
        step = duration / max(1, len(words))
        timings = [WordTiming(w, i * step, (i + 1) * step)
                   for i, w in enumerate(words)]
        return NarrationResult(wav_path=out_path, duration_s=duration,
                               words=timings, provider="elevenlabs")


def build_tts(provider: str, sample_rate: int = 22050, wpm: int = 150,
              voice_id: str = ""):
    if (provider or "local").lower() == "elevenlabs":
        if not os.environ.get("ELEVENLABS_API_KEY"):
            log.warning("tts.provider=elevenlabs but no ELEVENLABS_API_KEY; "
                        "using the local narration synth")
            return LocalTTS(sample_rate=sample_rate, words_per_minute=wpm)
        try:
            return ElevenLabsTTS(voice_id=voice_id, sample_rate=sample_rate,
                                 words_per_minute=wpm)
        except Exception as exc:
            log.warning("elevenlabs unavailable (%s); using local synth", exc)
            return LocalTTS(sample_rate=sample_rate, words_per_minute=wpm)
    return LocalTTS(sample_rate=sample_rate, words_per_minute=wpm)
