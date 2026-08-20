"""Programmatic motion graphics → video frames.

Renders each scene as animated data-visualization frames with PIL
(dark broadcast style, consistent palette). The compositor then
encodes frames to video (see video.py). Scene types:

  * intro   — title card with animated rule
  * trend   — animated line/bar of the story's weekly series + big numbers
  * outro   — sign-off card with provenance line

Frames are deterministic given (scene, series, seed) so episodes reproduce.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw

from nlake.creative.script import Scene

log = logging.getLogger(__name__)

# broadcast palette
BG = (13, 17, 28)
BG_SOFT = (22, 28, 46)
ACCENT = (96, 165, 250)      # blue   (data layer)
ACCENT2 = (167, 139, 250)    # purple (AI layer)
CORAL = (251, 146, 120)      # coral  (creative layer)
TEXT = (238, 242, 248)
MUTED = (148, 158, 178)
GRID = (44, 52, 74)
UP = (74, 222, 128)
DOWN = (248, 113, 113)

def _font(size: int, bold: bool = False):
    """Load a TTF if one is reachable, else PIL's bitmap default."""
    import os
    import sys

    from PIL import ImageFont as IF
    try:
        candidates = []
        if sys.platform.startswith("win"):
            windir = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
            candidates += [windir / ("arialbd.ttf" if bold else "arial.ttf"),
                           windir / ("segoeuib.ttf" if bold else "segoeui.ttf")]
        candidates += [
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold
                 else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        ]
        for cand in candidates:
            if cand.exists():
                return IF.truetype(str(cand), size)
        return IF.load_default(size)
    except Exception:
        return IF.load_default(size)


@dataclass
class SeriesData:
    """Weekly numbers to animate for a story scene."""
    label: str
    weeks: list[str]
    values: list[float]

    @property
    def direction_up(self) -> bool:
        if len(self.values) < 2:
            return True
        return self.values[-1] >= self.values[0]


class SceneRenderer:
    def __init__(self, width: int = 1280, height: int = 720, fps: int = 24):
        self.w, self.h, self.fps = width, height, fps

    # ------------------------------------------------------------------
    def render_scene(self, scene: Scene, series: SeriesData | None,
                     seconds: float) -> list[Image.Image]:
        n_frames = max(1, int(seconds * self.fps))
        kind = scene.visual_directive.get("chart", "title")
        frames = []
        for i in range(n_frames):
            t = i / max(1, n_frames - 1)   # 0..1 scene progress
            if kind == "trend" and series is not None:
                img = self._trend_frame(scene, series, t)
            elif kind in ("title",):
                img = self._title_frame(scene, t)
            elif kind in ("outro",):
                img = self._outro_frame(scene, t)
            else:
                img = self._title_frame(scene, t)
            frames.append(img)
        return frames

    # ------------------------------------------------------------------
    def _base(self) -> tuple[Image.Image, ImageDraw.ImageDraw]:
        img = Image.new("RGB", (self.w, self.h), BG)
        d = ImageDraw.Draw(img)
        # subtle gradient band at top
        for y in range(0, 90):
            alpha = 1 - y / 90
            c = tuple(int(BG_SOFT[i] * alpha + BG[i] * (1 - alpha)) for i in range(3))
            d.line([(0, y), (self.w, y)], fill=c)
        # brand mark
        f_brand = _font(22, bold=True)
        d.text((28, 24), "NARRATIVELAKE", font=f_brand, fill=ACCENT)
        d.text((245, 28), "AI × JOBS  ·  WEEKLY", font=_font(18), fill=MUTED)
        return img, d

    def _title_frame(self, scene: Scene, t: float) -> Image.Image:
        img, d = self._base()
        reveal = min(1.0, t * 2.2)          # eased text reveal
        ease = 1 - (1 - reveal) ** 3
        cx = self.w // 2
        f_big = _font(64, bold=True)
        f_sub = _font(28)
        title = scene.title
        sub = "Big data in, documentary out"
        # animated rule
        rule_w = int((self.w - 320) * ease)
        d.line([(cx - rule_w // 2, 250), (cx + rule_w // 2, 250)],
               fill=ACCENT, width=4)
        if ease > 0.15:
            d.text((cx, 300), title.upper(), font=f_big, fill=TEXT, anchor="mt")
        if ease > 0.45:
            d.text((cx, 400), sub, font=f_sub, fill=MUTED, anchor="mt")
        # period badge
        d.rounded_rectangle([cx - 160, 480, cx + 160, 530], radius=25,
                            outline=ACCENT2, width=2)
        d.text((cx, 505), scene.visual_directive.get("style", "weekly"),
               font=_font(20), fill=ACCENT2, anchor="mm")
        return img

    def _outro_frame(self, scene: Scene, t: float) -> Image.Image:
        img, d = self._base()
        ease = 1 - (1 - min(1.0, t * 1.8)) ** 3
        cx = self.w // 2
        d.text((cx, 280), scene.title.upper(), font=_font(52, bold=True),
               fill=TEXT, anchor="mt")
        if ease > 0.35:
            d.text((cx, 370), "Every claim traceable to the data.",
                   font=_font(28), fill=ACCENT2, anchor="mt")
        if ease > 0.6:
            d.text((cx, 440), "narrativelake · weekly episode",
                   font=_font(22), fill=MUTED, anchor="mt")
        return img

    def _trend_frame(self, scene: Scene, series: SeriesData, t: float) -> Image.Image:
        img, d = self._base()
        margin_l, margin_r = 90, 60
        plot_top, plot_bot = 130, 560
        plot_w = self.w - margin_l - margin_r
        plot_h = plot_bot - plot_top

        vals = series.values
        n = len(vals)
        vmax = max(vals) if vals else 1.0
        vmin = min(vals) if vals else 0.0
        span = (vmax - vmin) or 1.0

        # grid
        for g in range(5):
            gy = plot_top + int(plot_h * g / 4)
            d.line([(margin_l, gy), (self.w - margin_r, gy)], fill=GRID, width=1)
            val = vmax - span * g / 4
            d.text((margin_l - 12, gy), f"{val:,.0f}", font=_font(18),
                   fill=MUTED, anchor="rm")

        # animated draw-on of the line
        reveal = min(1.0, 0.25 + t * 0.9)
        shown = max(2, int(n * reveal))
        pts = []
        for i in range(shown):
            x = margin_l + int(plot_w * i / max(1, n - 1))
            y = plot_top + int(plot_h * (1 - (vals[i] - vmin) / span))
            pts.append((x, y))

        line_color = UP if series.direction_up else DOWN
        if len(pts) >= 2:
            d.line(pts, fill=line_color, width=5)
            # area fill
            area = pts + [(pts[-1][0], plot_bot), (pts[0][0], plot_bot)]
            d.polygon(area, fill=tuple(c // 6 for c in line_color))
            # marker + value on the latest point
            hx, hy = pts[-1]
            d.ellipse([hx - 7, hy - 7, hx + 7, hy + 7], fill=TEXT,
                      outline=line_color, width=3)
            d.text((hx - 10, hy - 26), f"{vals[shown - 1]:,.0f}",
                   font=_font(24, bold=True), fill=TEXT, anchor="rb")

        # labels
        d.text((margin_l, 90), series.label.upper(), font=_font(34, bold=True),
               fill=TEXT)
        growth = (vals[-1] - vals[0]) / vals[0] * 100 if vals and vals[0] else 0.0
        delta_color = UP if growth >= 0 else DOWN
        arrow = "▲" if growth >= 0 else "▼"
        d.text((self.w - margin_r, 96), f"{arrow} {growth:+.0f}%",
               font=_font(30, bold=True), fill=delta_color, anchor="rt")

        # x labels (sparse)
        if series.weeks:
            step = max(1, n // 5)
            for i in range(0, n, step):
                x = margin_l + int(plot_w * i / max(1, n - 1))
                d.text((x, plot_bot + 14), series.weeks[i], font=_font(16),
                       fill=MUTED, anchor="mt")

        # scene headline
        d.text((margin_l, plot_bot + 54), scene.title, font=_font(26, bold=True),
               fill=ACCENT)
        return img
