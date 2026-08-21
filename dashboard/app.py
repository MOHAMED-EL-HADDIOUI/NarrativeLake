"""NarrativeLake dashboard — trends, series, episode archive, provenance.

Run with:  streamlit run dashboard/app.py
Works against the local lakehouse; read-only, no config needed.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from nlake.config import load_config                    # noqa: E402
from nlake.lakehouse.gold import GoldLayer               # noqa: E402
from nlake.lakehouse.storage import Lakehouse            # noqa: E402

st.set_page_config(page_title="NarrativeLake", page_icon="🎬", layout="wide")


@st.cache_resource
def _config():
    return load_config(ROOT / "config.yaml")


def _cache_seconds() -> int:
    """Query-cache TTL (UX-05): with the default `dashboard.cache_ttl: 0`
    every rerun reads the lake live — so the dashboard can never go stale
    after a pipeline run; set it > 0 to serve hot queries from cache."""
    try:
        return max(0, int(_config().get("dashboard.cache_ttl", 0)))
    except Exception:
        return 0


@st.cache_data(ttl=_cache_seconds, show_spinner=False)
def _gold_tables() -> dict[str, pd.DataFrame]:
    cfg = _config()
    try:
        lh = Lakehouse(cfg.path("storage.silver"),
                       warehouse_path=cfg.path("storage.warehouse"))
        gold = GoldLayer(lh).read_all()
        lh.close()
        return gold
    except Exception as exc:
        return {"_error": pd.DataFrame([{"error": str(exc)}])}


def _read_artifact(path: Path):
    if not path.exists():
        return None
    return path.read_text(encoding="utf-8")


# ----------------------------------------------------------------------
cfg = _config()
st.title("🎬 NarrativeLake")
st.caption(f"Topic: **{cfg.get('project.topic', '—')}** · ingestion mode: "
           f"`{cfg.ingestion_mode}`")

gold = _gold_tables()

tab_trends, tab_series, tab_skills, tab_episodes, tab_provenance = st.tabs(
    ["📈 Headline trends", "📊 Weekly series", "🧠 Skills & topics",
     "🎞️ Episode archive", "🔍 Provenance"])

# ----------------------------------------------------------------------
with tab_trends:
    if "_error" in gold:
        st.error(f"Lakehouse not readable yet: {gold['_error'].iloc[0]['error']}")
        st.info("Run the pipeline first: `python -m nlake run all`")
    else:
        demand = gold.get("demand_weekly")
        if demand is None or demand.empty:
            st.warning("No demand_weekly mart yet — run `python -m nlake run all`.")
        else:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Postings (latest wk)", f"{int(demand['n_postings'].iloc[-1]):,}")
            c2.metric("AI mention share", f"{demand['ai_mention_pct'].iloc[-1]:.1f}%",
                      f"{demand['ai_mention_pct'].iloc[-1] - demand['ai_mention_pct'].iloc[0]:+.1f} pts")
            c3.metric("Automation language", f"{demand['automation_mention_pct'].iloc[-1]:.1f}%")
            c4.metric("Avg salary mid",
                      f"£{demand['avg_salary_mid'].dropna().iloc[-1]:,.0f}"
                      if demand['avg_salary_mid'].notna().any() else "—")
            st.line_chart(demand.set_index("week")["ai_mention_pct"],
                          use_container_width=True)

        # "This week" summary — deep-link to the latest grounded report
        report_md = cfg.path("storage.root") / "report" / "report.md"
        latest_report = _read_artifact(report_md)
        if latest_report:
            with st.expander("📄 This week's report", expanded=False):
                st.code(latest_report, language="markdown")

# ----------------------------------------------------------------------
with tab_series:
    if "_error" not in gold:
        choice = st.selectbox("Series", list(gold.keys()))
        df = gold.get(choice)
        if df is not None and not df.empty:
            st.dataframe(df, use_container_width=True)
            numeric = df.select_dtypes("number").columns
            if "week" in df.columns and len(numeric):
                view = df.set_index("week")[list(numeric)]
                st.line_chart(view, use_container_width=True)

# ----------------------------------------------------------------------
with tab_skills:
    if "_error" not in gold:
        skills = gold.get("skill_demand_weekly")
        topics = gold.get("topic_heat_weekly")
        if skills is not None and not skills.empty:
            top = (skills.groupby("skill")["n_postings"].sum()
                   .sort_values(ascending=False).head(20))
            st.bar_chart(top, use_container_width=True)
        if topics is not None and not topics.empty:
            st.subheader("Topic heat")
            heat = (topics.pivot_table(index="week", columns="topic_label",
                                       values="heat", aggfunc="sum")
                    .fillna(0))
            st.area_chart(heat, use_container_width=True)

# ----------------------------------------------------------------------
with tab_episodes:
    ep_root = cfg.path("storage.episodes")
    episodes = sorted(ep_root.glob("*/manifest.json"), reverse=True) \
        if ep_root.exists() else []
    if not episodes:
        st.info("No episodes yet — run `python -m nlake run episode`.")
    # Shareable deep-link (UX-02): `?episode=<id>` auto-opens that bundle;
    # without it only the newest episode starts open, so the archive of
    # videos no longer buries the evidence probes below a wall of players.
    focused = st.query_params.get("episode")
    first = True
    for idx, manifest_path in enumerate(episodes):
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        ep_dir = manifest_path.parent
        ep_id = manifest.get("episode_id", "episode")
        open_it = (ep_id == focused) if focused else first
        first = False
        with st.expander(f"🎞️ {ep_id} — "
                         f"{manifest.get('duration_s', 0):.0f}s, "
                         f"{manifest.get('video', {}).get('format', '?')}",
                         expanded=open_it):
            if focused and ep_id == focused:
                st.caption(f"🔗 Deep-linked to **{ep_id}**")

            # Staleness indicator (UX-06): flag the newest episode when it
            # is older than the weekly cadence — the "this week" framing
            # should not silently survive a dormant pipeline.
            gen = manifest.get("generated_at", "")
            if idx == 0 and gen:
                try:
                    gen_dt = datetime.fromisoformat(gen)
                except ValueError:
                    gen_dt = None
                if gen_dt is not None:
                    days = (datetime.now(timezone.utc) - gen_dt).total_seconds() / 86400
                    if days > 7.0:
                        st.warning(f"⚠️ This episode is **{days:.0f} days old** — the "
                                   f"pipeline hasn't produced a fresh one this week.")
                    else:
                        st.caption(f"Fresh — produced {days:.1f} days ago.")
            # staleness indicator (UX-06): how old is this episode relative to now
            gen = manifest.get("generated_at", "")
            if gen:
                try:
                    gen_dt = datetime.fromisoformat(gen)
                    days = (datetime.now(timezone.utc) - gen_dt).total_seconds() / 86400
                except ValueError:
                    days = None
                if days is not None and days >= 7:
                    st.warning(f"⚠️ Stale — last generated {days:.0f} days ago.")
                elif days is not None:
                    st.caption(f"Generated {days:.1f} days ago")

            files = manifest.get("files", {})

            # ---- media playback (UX-01/UX-02) ---------------------------
            video_file = ep_dir / files.get("video", "")
            narration_file = ep_dir / files.get("narration", "")
            if video_file.name and video_file.exists():
                st.video(str(video_file))
            video_name = video_file.name
            if video_name and video_file.exists():
                mime = "video/mp4" if video_file.suffix == ".mp4" else "video/x-msvideo"
                st.download_button(
                    "Download video",
                    data=video_file.read_bytes(),
                    file_name=video_file.name,
                    mime=mime,
                    key=f"vid-{manifest.get('episode_id')}",
                )
            elif video_name:
                st.warning(f"Video file missing: {video_name}")
            if narration_file.name and narration_file.exists():
                st.audio(str(narration_file))

            cols = st.columns([2, 1])
            with cols[0]:
                script = manifest.get("script", {})
                for scene in script.get("scenes", []):
                    st.markdown(f"**{scene['title']}**")
                    st.write(scene["narration"])
            with cols[1]:
                prov = manifest.get("provenance", {})
                st.caption(
                    f"Grounding coverage: **{prov.get('grounding_coverage', 0):.0%}**")
                st.caption(f"Period: {prov.get('period', '?')}")
                st.caption(f"Narration: {manifest.get('narration_provider', 'local')}")
                usage = prov.get("usage", {})
                if usage:
                    st.caption(
                        f"LLM tokens: {usage.get('input_tokens', 0):,} in / "
                        f"{usage.get('output_tokens', 0):,} out "
                        f"({usage.get('model', '?')})")
                # captions + report downloads
                captions = ep_dir / files.get("captions", "")
                if captions.name and captions.exists():
                    st.download_button(
                        "Download captions (.srt)",
                        data=captions.read_bytes(),
                        file_name=captions.name,
                        key=f"caps-{manifest.get('episode_id')}",
                    )
                report_md = ep_dir / "report.md"
                if report_md.exists():
                    st.download_button(
                        "Download report.md",
                        data=report_md.read_bytes(),
                        file_name=f"{manifest.get('episode_id')}-report.md",
                        key=f"dl-{manifest.get('episode_id')}",
                    )
                report_json = ep_dir / "report.json"
                if report_json.exists():
                    st.download_button(
                        "Download report.json",
                        data=report_json.read_bytes(),
                        file_name=f"{manifest.get('episode_id')}-report.json",
                        key=f"dljson-{manifest.get('episode_id')}",
                    )
                # peek + persist the deep-link for this episode
                st.caption("Share link")

                def _share(ep_id=ep_id):
                    st.query_params["episode"] = ep_id

                st.button(f"🔗 {ep_id}", key=f"share-{ep_id}", on_click=_share,
                          help="Pins ?episode=<id> into the address bar — "
                               "share that URL to open this bundle directly.")

# ----------------------------------------------------------------------
with tab_provenance:
    manifest_path = cfg.path("storage.root") / "manifest.json"
    if manifest_path.exists():
        state = json.loads(manifest_path.read_text(encoding="utf-8"))
        runs = state.get("runs", [])
        if runs:
            last = runs[-1]
            st.subheader(f"Last run: {last['at']}")
            rows = [{"stage": s["stage"], "ok": "✅" if s["ok"] else "❌",
                     "duration_s": s["duration_s"],
                     "detail": json.dumps(s.get("detail", {}))[:200]}
                    for s in last["stages"]]
            st.dataframe(pd.DataFrame(rows), use_container_width=True)
    trends_csv = cfg.path("storage.root") / "trends" / "trends.csv"
    if trends_csv.exists():
        st.subheader("Scored trends (latest)")
        st.dataframe(pd.read_csv(trends_csv).head(30), use_container_width=True)
