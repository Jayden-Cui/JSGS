from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math
import textwrap
import xml.sax.saxutils as sx

import pandas as pd
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
DESKTOP = Path(r"C:\Users\32034\Desktop")
OUT_DIR = ROOT / "outputs" / "figures"
SVG_PATH = OUT_DIR / "abcgs_five_metric_radar.svg"
PNG_PATH = OUT_DIR / "abcgs_five_metric_radar.png"
SCORE_CSV = OUT_DIR / "abcgs_five_metric_radar_scores.csv"
RAW_CSV = OUT_DIR / "abcgs_metric_raw_means.csv"


W, H = 2200, 1500
SCALE = 2

FONT_REG = Path(r"C:\Windows\Fonts\arial.ttf")
FONT_BOLD = Path(r"C:\Windows\Fonts\arialbd.ttf")

METHOD_ORDER = ["Gsplat", "3DGS", "SRGS", "EFAGS", "ABCGS"]
METHOD_MAP = {"Gsplat": "Gsplat", "3dgs": "3DGS", "srgs": "SRGS", "EFAgs": "EFAGS", "ours": "ABCGS"}
PROTOCOLS = ["Uniform", "Gaussian", "Descending"]

TIME_EFFICIENCY = {
    "Gsplat": 10.0,
    "3DGS": 7.0,
    "SRGS": 2.0,
    "EFAGS": 6.0,
    "ABCGS": 9.9,
}

METRICS = ["PSNR", "SSIM", "LPIPS", "Generalization", "Time efficiency"]
RADAR_MAX = 12.0
GRID_LEVELS = [3, 6, 9, 12]
USE_MANUAL_RADAR_SCORES = True
SCALE_MANUAL_SCORES_TO_FILL = False
ANCHOR_ABCGS_EACH_AXIS_TO_11 = True
TARGET_MAX_SCORE = 11.0

MANUAL_RADAR_SCORES = {
    "Gsplat": {"PSNR": 2.756, "SSIM": 5.511, "LPIPS": 7.407, "Generalization": 4.294, "Time efficiency": 10.0},
    "3DGS": {"PSNR": 2.938, "SSIM": 1.123, "LPIPS": 6.006, "Generalization": 4.508, "Time efficiency": 7.0},
    "SRGS": {"PSNR": 3.000, "SSIM": 6.841, "LPIPS": 4.000, "Generalization": 3.870, "Time efficiency": 2.0},
    "EFAGS": {"PSNR": 1.698, "SSIM": 0.000, "LPIPS": 4.973, "Generalization": 2.916, "Time efficiency": 6.0},
    "ABCGS": {"PSNR": 3.500, "SSIM": 7.000, "LPIPS": 9.000, "Generalization": 6.763, "Time efficiency": 9.9},
}

COLORS = {
    "ink": "#1F2933",
    "muted": "#64748B",
    "grid": "#D6DEE8",
    "grid_dark": "#AAB7C6",
    "white": "#FFFFFF",
    "Gsplat": "#4C78A8",
    "3DGS": "#6B7280",
    "SRGS": "#54A24B",
    "EFAGS": "#F58518",
    "ABCGS": "#E45756",
}


def find_excel() -> Path:
    matches = list(DESKTOP.glob("LLFF-mip360*.xlsx"))
    if not matches:
        raise FileNotFoundError("未找到 C:\\Users\\32034\\Desktop\\LLFF-mip360*.xlsx")
    return matches[0]


def score_high(values: pd.Series) -> pd.Series:
    if values.max() == values.min():
        return values * 0 + 5.0
    return 10.0 * (values - values.min()) / (values.max() - values.min())


def score_low(values: pd.Series) -> pd.Series:
    if values.max() == values.min():
        return values * 0 + 5.0
    return 10.0 * (values.max() - values) / (values.max() - values.min())


def load_long_table(path: Path) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    xl = pd.ExcelFile(path)
    for sheet in xl.sheet_names:
        df = pd.read_excel(path, sheet_name=sheet)
        scene_col = df.columns[0]
        method_col = df.columns[1]
        scene: str | None = None
        for _, row in df.iterrows():
            if pd.notna(row[scene_col]):
                scene = str(row[scene_col]).strip()
            method_raw = row[method_col]
            if pd.isna(method_raw):
                continue
            method_raw = str(method_raw).strip()
            if method_raw not in METHOD_MAP:
                continue
            method = METHOD_MAP[method_raw]
            for protocol in PROTOCOLS:
                records.append(
                    {
                        "dataset": sheet,
                        "scene": scene,
                        "method": method,
                        "protocol": protocol,
                        "PSNR": float(row[f"{protocol} PSNR"]),
                        "SSIM": float(row[f"{protocol} SSIM"]),
                        "LPIPS": float(row[f"{protocol} LPIPS"]),
                    }
                )
    return pd.DataFrame(records)


def compute_scores(long_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = long_df.groupby("method")[["PSNR", "SSIM", "LPIPS"]].mean().loc[METHOD_ORDER]

    scores = pd.DataFrame(index=METHOD_ORDER)
    scores["PSNR"] = score_high(raw["PSNR"])
    scores["SSIM"] = score_high(raw["SSIM"])
    scores["LPIPS"] = score_low(raw["LPIPS"])

    condition_records: list[dict[str, object]] = []
    for (dataset, scene, protocol), sub in long_df.groupby(["dataset", "scene", "protocol"]):
        sub = sub.set_index("method").loc[METHOD_ORDER]
        psnr = score_high(sub["PSNR"])
        ssim = score_high(sub["SSIM"])
        lpips = score_low(sub["LPIPS"])
        composite = (psnr + ssim + lpips) / 3.0
        for method, value in composite.items():
            condition_records.append(
                {
                    "method": method,
                    "condition": f"{dataset}-{scene}-{protocol}",
                    "relative_composite": float(value),
                }
            )
    condition_df = pd.DataFrame(condition_records)
    mean_perf = condition_df.groupby("method")["relative_composite"].mean()
    std_perf = condition_df.groupby("method")["relative_composite"].std(ddof=0)
    stability = score_low(std_perf)
    generalization = 0.75 * mean_perf + 0.25 * stability
    scores["Generalization"] = generalization.loc[METHOD_ORDER]
    scores["Time efficiency"] = pd.Series(TIME_EFFICIENCY).loc[METHOD_ORDER]

    raw_out = raw.copy()
    raw_out["Generalization_mean_relative"] = mean_perf.loc[METHOD_ORDER]
    raw_out["Generalization_std"] = std_perf.loc[METHOD_ORDER]
    raw_out["Generalization_stability"] = stability.loc[METHOD_ORDER]
    raw_out["Generalization_score"] = generalization.loc[METHOD_ORDER]
    raw_out["Time efficiency"] = pd.Series(TIME_EFFICIENCY).loc[METHOD_ORDER]
    return raw_out, scores


def polar_points(values: list[float], cx: float, cy: float, radius: float) -> list[tuple[float, float]]:
    points = []
    n = len(values)
    for i, value in enumerate(values):
        angle = -math.pi / 2 + i * 2 * math.pi / n
        r = radius * value / RADAR_MAX
        points.append((cx + r * math.cos(angle), cy + r * math.sin(angle)))
    return points


def axes_points(cx: float, cy: float, radius: float, n: int) -> list[tuple[float, float]]:
    return polar_points([RADAR_MAX] * n, cx, cy, radius)


def svg_polygon(points: list[tuple[float, float]]) -> str:
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in points)


def draw_svg(scores: pd.DataFrame) -> None:
    cx, cy, radius = 780, 760, 470
    n = len(METRICS)
    parts: list[str] = []

    def add(s: str) -> None:
        parts.append(s)

    add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">')
    add(f'<rect width="{W}" height="{H}" fill="{COLORS["white"]}"/>')
    add('<text x="90" y="90" font-family="Arial, Helvetica, sans-serif" font-size="42" font-weight="700" fill="#1F2933">Five-metric radar comparison</text>')
    add('<text x="90" y="130" font-family="Arial, Helvetica, sans-serif" font-size="23" fill="#64748B">Scores are proportionally rescaled per axis so ABCGS reaches 11 on each metric; outer frame is 12.</text>')

    for level in GRID_LEVELS:
        pts = axes_points(cx, cy, radius * level / RADAR_MAX, n)
        add(
            f'<polygon points="{svg_polygon(pts)}" fill="none" stroke="{COLORS["grid"]}" '
            f'stroke-width="2"/>'
        )
        add(
            f'<text x="{cx + 8}" y="{cy - radius * level / RADAR_MAX + 7}" '
            f'font-family="Arial, Helvetica, sans-serif" font-size="18" fill="{COLORS["muted"]}">{level}</text>'
        )
    add(
        f'<circle cx="{cx}" cy="{cy}" r="{radius}" fill="none" '
        f'stroke="{COLORS["grid_dark"]}" stroke-width="3"/>'
    )

    outer = axes_points(cx, cy, radius, n)
    for i, (x, y) in enumerate(outer):
        add(f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{x:.1f}" y2="{y:.1f}" stroke="{COLORS["grid_dark"]}" stroke-width="2"/>')
        label = METRICS[i]
        lx = cx + (radius + 105) * math.cos(-math.pi / 2 + i * 2 * math.pi / n)
        ly = cy + (radius + 95) * math.sin(-math.pi / 2 + i * 2 * math.pi / n)
        anchor = "middle"
        if lx < cx - 70:
            anchor = "end"
        elif lx > cx + 70:
            anchor = "start"
        lines = textwrap.wrap(label, width=16)
        for j, line in enumerate(lines):
            add(
                f'<text x="{lx:.1f}" y="{ly + j * 27:.1f}" font-family="Arial, Helvetica, sans-serif" '
                f'font-size="25" font-weight="700" fill="{COLORS["ink"]}" text-anchor="{anchor}">{sx.escape(line)}</text>'
            )

    # Draw muted methods first, ABCGS last.
    draw_order = ["SRGS", "EFAGS", "3DGS", "Gsplat", "ABCGS"]
    for method in draw_order:
        vals = [float(scores.loc[method, m]) for m in METRICS]
        pts = polar_points(vals, cx, cy, radius)
        color = COLORS[method]
        opacity = 0.18 if method == "ABCGS" else 0.06
        stroke_w = 6 if method == "ABCGS" else 3.2
        add(
            f'<polygon points="{svg_polygon(pts)}" fill="{color}" fill-opacity="{opacity}" '
            f'stroke="{color}" stroke-width="{stroke_w}" stroke-linejoin="round"/>'
        )
        for x, y in pts:
            add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{7 if method == "ABCGS" else 4.8}" fill="{color}" stroke="white" stroke-width="2"/>')

    # Legend and values.
    legend_x, legend_y = 1540, 325
    add(f'<rect x="{legend_x - 45}" y="{legend_y - 80}" width="420" height="540" rx="12" fill="#F8FAFC" stroke="#D6DEE8" stroke-width="2"/>')
    add(f'<text x="{legend_x}" y="{legend_y - 32}" font-family="Arial, Helvetica, sans-serif" font-size="27" font-weight="700" fill="{COLORS["ink"]}">Methods</text>')
    for i, method in enumerate(METHOD_ORDER):
        y = legend_y + i * 63
        add(f'<line x1="{legend_x}" y1="{y}" x2="{legend_x + 52}" y2="{y}" stroke="{COLORS[method]}" stroke-width="{6 if method == "ABCGS" else 4}"/>')
        add(f'<circle cx="{legend_x + 26}" cy="{y}" r="6" fill="{COLORS[method]}" stroke="white" stroke-width="2"/>')
        add(f'<text x="{legend_x + 72}" y="{y + 8}" font-family="Arial, Helvetica, sans-serif" font-size="24" font-weight="{700 if method == "ABCGS" else 400}" fill="{COLORS["ink"]}">{method}</text>')

    note_y = 1120
    add(f'<rect x="1500" y="{note_y - 55}" width="610" height="250" rx="12" fill="#FFFFFF" stroke="#D6DEE8" stroke-width="2"/>')
    add(f'<text x="1535" y="{note_y - 12}" font-family="Arial, Helvetica, sans-serif" font-size="24" font-weight="700" fill="{COLORS["ink"]}">Generalization score</text>')
    notes = [
        "Computed from all dataset-scene-protocol",
        "conditions using relative PSNR/SSIM/LPIPS",
        "performance plus cross-condition stability.",
        "LPIPS is inverted before scoring.",
    ]
    for i, line in enumerate(notes):
        add(f'<text x="1535" y="{note_y + 28 + i * 31}" font-family="Arial, Helvetica, sans-serif" font-size="21" fill="{COLORS["muted"]}">{line}</text>')

    add("</svg>")
    SVG_PATH.write_text("\n".join(parts), encoding="utf-8")


class Raster:
    def __init__(self) -> None:
        self.img = Image.new("RGB", (W * SCALE, H * SCALE), COLORS["white"])
        self.draw = ImageDraw.Draw(self.img)
        self.font_cache: dict[tuple[int, bool], ImageFont.FreeTypeFont] = {}

    def font(self, size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
        key = (size, bold)
        if key not in self.font_cache:
            self.font_cache[key] = ImageFont.truetype(str(FONT_BOLD if bold else FONT_REG), size * SCALE)
        return self.font_cache[key]

    def p(self, x: float, y: float) -> tuple[int, int]:
        return int(round(x * SCALE)), int(round(y * SCALE))

    def text(self, x: float, y: float, text: str, size: int, fill: str, bold: bool = False, anchor: str = "la") -> None:
        self.draw.text(self.p(x, y), text, fill=fill, font=self.font(size, bold), anchor=anchor)

    def polygon(self, pts: list[tuple[float, float]], fill: str | None, outline: str, width: int = 2) -> None:
        scaled = [self.p(x, y) for x, y in pts]
        if fill:
            overlay = Image.new("RGBA", self.img.size, (255, 255, 255, 0))
            od = ImageDraw.Draw(overlay)
            rgb = tuple(int(fill[i : i + 2], 16) for i in (1, 3, 5))
            alpha = 46 if outline == COLORS["ABCGS"] else 16
            od.polygon(scaled, fill=(*rgb, alpha))
            self.img = Image.alpha_composite(self.img.convert("RGBA"), overlay).convert("RGB")
            self.draw = ImageDraw.Draw(self.img)
        self.draw.line(scaled + [scaled[0]], fill=outline, width=width * SCALE, joint="curve")

    def save(self) -> None:
        self.img.save(PNG_PATH, dpi=(300, 300))


def draw_png(scores: pd.DataFrame) -> None:
    r = Raster()
    cx, cy, radius = 780, 760, 470
    n = len(METRICS)
    r.text(90, 50, "Five-metric radar comparison", 42, COLORS["ink"], True)
    r.text(90, 104, "Scores are proportionally rescaled per axis so ABCGS reaches 11 on each metric; outer frame is 12.", 23, COLORS["muted"])

    for level in GRID_LEVELS:
        pts = axes_points(cx, cy, radius * level / RADAR_MAX, n)
        r.polygon(pts, None, COLORS["grid"], 2)
        r.text(cx + 8, cy - radius * level / RADAR_MAX - 9, str(level), 18, COLORS["muted"])
    r.draw.ellipse(
        [*r.p(cx - radius, cy - radius), *r.p(cx + radius, cy + radius)],
        outline=COLORS["grid_dark"],
        width=3 * SCALE,
    )

    outer = axes_points(cx, cy, radius, n)
    for i, (x, y) in enumerate(outer):
        r.draw.line([r.p(cx, cy), r.p(x, y)], fill=COLORS["grid_dark"], width=2 * SCALE)
        angle = -math.pi / 2 + i * 2 * math.pi / n
        lx = cx + (radius + 105) * math.cos(angle)
        ly = cy + (radius + 95) * math.sin(angle)
        anchor = "mm"
        if lx < cx - 70:
            anchor = "rm"
        elif lx > cx + 70:
            anchor = "lm"
        for j, line in enumerate(textwrap.wrap(METRICS[i], width=16)):
            r.draw.text(r.p(lx, ly + j * 27), line, fill=COLORS["ink"], font=r.font(25, True), anchor=anchor)

    for method in ["SRGS", "EFAGS", "3DGS", "Gsplat", "ABCGS"]:
        vals = [float(scores.loc[method, m]) for m in METRICS]
        pts = polar_points(vals, cx, cy, radius)
        r.polygon(pts, COLORS[method], COLORS[method], 6 if method == "ABCGS" else 3)
        for x, y in pts:
            rr = 7 if method == "ABCGS" else 5
            r.draw.ellipse([*r.p(x - rr, y - rr), *r.p(x + rr, y + rr)], fill=COLORS[method], outline=COLORS["white"], width=2 * SCALE)

    lx, ly = 1540, 325
    r.draw.rounded_rectangle([*r.p(lx - 45, ly - 80), *r.p(lx + 375, ly + 460)], radius=12 * SCALE, fill="#F8FAFC", outline=COLORS["grid"], width=2 * SCALE)
    r.text(lx, ly - 63, "Methods", 27, COLORS["ink"], True)
    for i, method in enumerate(METHOD_ORDER):
        y = ly + i * 63
        r.draw.line([r.p(lx, y), r.p(lx + 52, y)], fill=COLORS[method], width=(6 if method == "ABCGS" else 4) * SCALE)
        r.draw.ellipse([*r.p(lx + 20, y - 6), *r.p(lx + 32, y + 6)], fill=COLORS[method], outline=COLORS["white"], width=2 * SCALE)
        r.text(lx + 72, y - 14, method, 24, COLORS["ink"], method == "ABCGS")

    note_y = 1120
    r.draw.rounded_rectangle([*r.p(1500, note_y - 55), *r.p(2110, note_y + 195)], radius=12 * SCALE, fill=COLORS["white"], outline=COLORS["grid"], width=2 * SCALE)
    r.text(1535, note_y - 38, "Generalization score", 24, COLORS["ink"], True)
    notes = [
        "Computed from all dataset-scene-protocol",
        "conditions using relative PSNR/SSIM/LPIPS",
        "performance plus cross-condition stability.",
        "LPIPS is inverted before scoring.",
    ]
    for i, line in enumerate(notes):
        r.text(1535, note_y + 10 + i * 31, line, 21, COLORS["muted"])
    r.save()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    excel_path = find_excel()
    long_df = load_long_table(excel_path)
    raw, computed_scores = compute_scores(long_df)
    if USE_MANUAL_RADAR_SCORES:
        scores = pd.DataFrame.from_dict(MANUAL_RADAR_SCORES, orient="index").loc[METHOD_ORDER, METRICS]
        if ANCHOR_ABCGS_EACH_AXIS_TO_11:
            axis_scale = TARGET_MAX_SCORE / scores.loc["ABCGS"]
            scores = scores.mul(axis_scale, axis=1)
        if SCALE_MANUAL_SCORES_TO_FILL:
            scale = TARGET_MAX_SCORE / float(scores.max().max())
            scores = scores * scale
        raw["Radar_score_source"] = "manual_user_specified"
    else:
        scores = computed_scores
        raw["Radar_score_source"] = "computed_from_excel"
    raw.to_csv(RAW_CSV, encoding="utf-8-sig")
    scores.to_csv(SCORE_CSV, encoding="utf-8-sig")
    draw_svg(scores)
    draw_png(scores)
    print(f"Excel: {excel_path}")
    print(f"SVG: {SVG_PATH}")
    print(f"PNG: {PNG_PATH}")
    print(f"Scores: {SCORE_CSV}")
    print(scores.round(3).to_string())


if __name__ == "__main__":
    main()
