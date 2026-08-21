"""Episode producer: script → narration → frames → video → bundle.

Assembles one episode directory:

    data/episodes/<episode_id>/
        video.mp4 (or .avi fallback)   — narrated motion graphics
        narration.wav                  — full narration track
        captions.srt                   — synced captions
        script.json                    — the broadcast script
        report.md / report.json        — the grounded report it was cut from
        manifest.json                  — provenance: config, inputs, checksums

Scene durations are driven by the narration so picture and voice never drift.
"""
from __future__ import annotations

import json
import logging
import wave
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from nlake.creative.script import Scene, Script, write_script
from nlake.creative.tts import NarrationResult, build_tts
from nlake.creative.video import encode_video
from nlake.creative.visuals import SceneRenderer, SeriesData
from nlake.rag.report import Report

log = logging.getLogger(__name__)


@dataclass
class EpisodeResult:
    episode_id: str
    out_dir: Path
    video_path: Path | None = None
    narration_path: Path | None = None
    captions_path: Path | None = None
    script: Script | None = None
    n_scenes: int = 0
    duration_s: float = 0.0
    video_format: str = ""

    def to_dict(self) -> dict:
        # Bundle-relative names keep the pipeline manifest portable.
        return {
            "episode_id": self.episode_id,
            "out_dir": self.episode_id,
            "video": self.video_path.name if self.video_path else None,
            "narration": self.narration_path.name if self.narration_path else None,
            "captions": self.captions_path.name if self.captions_path else None,
            "n_scenes": self.n_scenes,
            "duration_s": round(self.duration_s, 1),
            "video_format": self.video_format,
        }


class EpisodeProducer:
    def __init__(self, episodes_root: Path, width: int = 1280, height: int = 720,
                 fps: int = 24, seconds_per_scene: float = 6.0,
                 tts_provider: str = "local", sample_rate: int = 22050,
                 wpm: int = 150, voice_id: str = ""):
        self.root = Path(episodes_root)
        self.renderer = SceneRenderer(width=width, height=height, fps=fps)
        self.fps = fps
        self.seconds_per_scene = seconds_per_scene
        self.tts = build_tts(tts_provider, sample_rate=sample_rate, wpm=wpm,
                             voice_id=voice_id)

    # ------------------------------------------------------------------
    def _series_for_scene(self, scene: Scene, gold: dict[str, pd.DataFrame]) -> SeriesData | None:
        entity = scene.visual_directive.get("entity", "")
        table_map = {
            "skill": ("skill_demand_weekly", "skill"),
            "role": ("role_demand_weekly", "role_family"),
            "topic": ("topic_heat_weekly", "topic_label"),
        }
        # infer kind from which gold table contains the entity
        for table, col in table_map.values():
            df = gold.get(table)
            if df is not None and not df.empty and entity in set(df[col].astype(str)):
                rows = (df[df[col].astype(str) == entity]
                        .sort_values("week"))
                return SeriesData(
                    label=entity,
                    weeks=[str(w)[:10] for w in rows["week"]],
                    values=[float(v) for v in rows["n_postings" if "n_postings" in rows
                                                    else "heat"]],
                )
        return None

    # ------------------------------------------------------------------
    def produce(self, report: Report, gold: dict[str, pd.DataFrame],
                episode_id: str | None = None) -> EpisodeResult:
        now = datetime.now(timezone.utc)
        if episode_id is None:
            episode_id = f"ep-{now.strftime('%Y%m%d-%H%M%S')}"
            out_dir = self.root / episode_id
            n = 2
            # second-resolution ids: never clobber an episode that landed in
            # the same second — pick a fresh suffix instead
            while out_dir.exists() and any(out_dir.iterdir()):
                episode_id = f"ep-{now.strftime('%Y%m%d-%H%M%S')}-{n}"
                out_dir = self.root / episode_id
                n += 1
        else:
            out_dir = self.root / episode_id
            if out_dir.exists() and any(out_dir.iterdir()):
                raise FileExistsError(
                    f"episode directory {out_dir} already has artifacts — "
                    "refusing to clobber; pass a unique episode_id")
        out_dir.mkdir(parents=True, exist_ok=True)

        script = write_script(report, max_stories=5)
        result = EpisodeResult(episode_id=episode_id, out_dir=out_dir,
                               script=script)

        # ---- per-scene narration ---------------------------------------
        narrations: list[NarrationResult] = []
        for scene in script.scenes:
            narr = self.tts.synthesize(scene.narration,
                                       out_dir / f"narration_scene_{scene.scene_id}.wav")
            narrations.append(narr)

        full_wav = out_dir / "narration.wav"
        _concat_wavs([n.wav_path for n in narrations], full_wav)
        total_duration = sum(n.duration_s for n in narrations)
        result.narration_path = full_wav
        result.duration_s = total_duration

        # ---- captions over the full track -------------------------------
        offset = 0.0
        full_cues: list[str] = []
        cue_index = 1
        for narr in narrations:
            from nlake.creative.captions import group_cues, _srt_time
            for start, end, text in group_cues(narr.words):
                full_cues += [str(cue_index),
                              f"{_srt_time(start + offset)} --> {_srt_time(end + offset)}",
                              text, ""]
                cue_index += 1
            offset += narr.duration_s
        captions_path = out_dir / "captions.srt"
        captions_path.write_text("\n".join(full_cues), encoding="utf-8")
        result.captions_path = captions_path

        # ---- frames ------------------------------------------------------
        frames = []
        for scene, narr in zip(script.scenes, narrations):
            seconds = max(2.5, narr.duration_s + 0.4)   # small tail per scene
            series = self._series_for_scene(scene, gold) if scene.kind == "story" else None
            frames.extend(self.renderer.render_scene(scene, series, seconds))

        # ---- encode --------------------------------------------------------
        video_meta = encode_video(frames, full_wav, out_dir / "video",
                                  self.renderer.w, self.renderer.h, self.fps)
        result.video_path = Path(video_meta["path"])
        result.video_format = video_meta["format"]

        # ---- bundle artifacts ----------------------------------------------
        (out_dir / "script.json").write_text(
            json.dumps(script.to_dict(), indent=2, default=str), encoding="utf-8")
        (out_dir / "report.md").write_text(report.markdown(), encoding="utf-8")
        (out_dir / "report.json").write_text(
            json.dumps(report.to_dict(), indent=2, default=str), encoding="utf-8")

        # The manifest travels with the episode bundle, so artifact paths must
        # remain valid after the bundle moves to another machine.
        bundle_video_meta = {**video_meta, "path": result.video_path.name}
        manifest = {
            "episode_id": episode_id,
            "generated_at": now.isoformat(timespec="seconds"),
            "pipeline": "narrativelake",
            "script": script.to_dict(),
            "video": bundle_video_meta,
            "narration_provider": getattr(self.tts, "name", "local"),
            "duration_s": round(total_duration, 1),
            "provenance": {
                "report_generated_at": report.generated_at,
                "period": report.period,
                "grounding_coverage": report.grounding.coverage if report.grounding else 1.0,
                "n_sections": len(report.sections),
                "usage": getattr(report, "usage", {}),
            },
            "files": {
                "video": result.video_path.name,
                "narration": full_wav.name,
                "captions": captions_path.name,
                "script": "script.json",
                "report_md": "report.md",
                "report_json": "report.json",
            },
        }
        (out_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, default=str), encoding="utf-8")

        # clean intermediate scene wavs
        for scene in script.scenes:
            (out_dir / f"narration_scene_{scene.scene_id}.wav").unlink(missing_ok=True)

        result.n_scenes = len(script.scenes)
        log.info("episode %s ready: %s (%.1fs, %d scenes)", episode_id,
                 video_meta["path"], total_duration, result.n_scenes)
        return result


# ----------------------------------------------------------------------
def _concat_wavs(paths: list[Path], out_path: Path) -> None:
    """Concatenate mono 16-bit wavs into one file."""
    if not paths:
        raise ValueError("no narration segments to concatenate")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    first = wave.open(str(paths[0]), "rb")
    params = first.getparams()
    first.close()
    with wave.open(str(out_path), "wb") as out:
        out.setparams(params)
        for p in paths:
            with wave.open(str(p), "rb") as wf:
                out.writeframes(wf.readframes(wf.getnframes()))
