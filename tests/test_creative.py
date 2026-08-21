"""Creative layer: script, TTS, and the episode producer."""
from __future__ import annotations

import json
import wave


from nlake.creative.script import MAX_NARRATION_CHARS, write_script
from nlake.creative.tts import LocalTTS
from nlake.rag.report import Claim, Report, Section


def _report() -> Report:
    sec = Section(
        title="machine learning: demand rising",
        story="machine learning",
        claims=[
            Claim(text="Demand for machine learning doubled over the window.",
                  citations=["E1"], verified=True),
            Claim(text="The trend is consistent, not noisy.",
                  citations=["E1"], verified=True),
        ],
    )
    return Report(title="AI & Jobs Weekly", generated_at="2026-08-18T00:00:00",
                  period="2026-01-05 → 2026-02-23", sections=[sec])


def test_script_structure():
    script = write_script(_report(), max_stories=5)
    kinds = [s.kind for s in script.scenes]
    assert kinds[0] == "cold_open"
    assert kinds[-1] == "sign_off"
    assert any(s.kind == "story" for s in script.scenes)
    for s in script.scenes:
        assert len(s.narration) <= MAX_NARRATION_CHARS
    assert script.total_words > 20
    assert script.est_duration_s > 10


def test_local_tts_writes_valid_wav(tmp_path):
    tts = LocalTTS(sample_rate=22050, words_per_minute=150)
    out = tmp_path / "narration.wav"
    result = tts.synthesize("Demand for machine learning is rising fast.", out)
    assert out.exists()
    with wave.open(str(out), "rb") as w:
        assert w.getnchannels() == 1
        assert w.getframerate() == 22050
        assert w.getnframes() > 1000
    assert result.duration_s > 0.5
    assert result.words, "expected word timings"
    # word timings must be monotonically increasing and fit the duration
    starts = [w.start_s for w in result.words]
    assert starts == sorted(starts)
    assert result.words[-1].end_s <= result.duration_s + 1e-6


def test_episode_producer_end_to_end(tmp_path, gold_weeks):
    from nlake.creative.episode import EpisodeProducer

    producer = EpisodeProducer(
        episodes_root=tmp_path,
        width=320, height=180, fps=8,          # tiny for speed
        seconds_per_scene=1.5,
        tts_provider="local", sample_rate=22050, wpm=170,
    )
    result = producer.produce(_report(), gold_weeks, episode_id="test-ep")
    ep_dir = tmp_path / result.episode_id
    assert ep_dir.exists()
    for fname in ("manifest.json", "script.json", "narration.wav",
                  "captions.srt", "report.md"):
        assert (ep_dir / fname).exists(), f"missing {fname}"
    # video file present and non-trivial
    video = next(ep_dir.glob("video.*"), None)
    assert video is not None and video.stat().st_size > 1000

    manifest = json.loads((ep_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["episode_id"] == result.episode_id
    assert manifest["duration_s"] > 1
    assert manifest["video"]["path"] == video.name
    assert "C:\\\\" not in json.dumps(manifest)
    stage_detail = result.to_dict()
    assert stage_detail["out_dir"] == result.episode_id
    assert "C:\\\\" not in json.dumps(stage_detail)
    prov = manifest["provenance"]
    assert "grounding_coverage" in prov

    srt = (ep_dir / "captions.srt").read_text(encoding="utf-8")
    assert "-->" in srt
    assert "1" in srt.splitlines()[0]
