from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle


plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["savefig.facecolor"] = "white"


OUT_DIR = Path(__file__).resolve().parents[1] / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

COLORS = {
    "ink": "#24313A",
    "muted": "#687780",
    "line": "#98A7AE",
    "blue": "#315D93",
    "blue_fill": "#E9EFF8",
    "teal": "#347E86",
    "teal_fill": "#E7F2F3",
    "gold": "#B8871B",
    "gold_fill": "#FFF3D3",
    "risk": "#B85E45",
    "risk_fill": "#F8ECE8",
    "safe": "#6B8F71",
    "safe_fill": "#EAF4EC",
    "neutral_fill": "#F5F7F8",
    "dark": "#29445F",
}

TEXT: Dict[str, Dict[str, str]] = {
    "en": {
        "dct_title": "Codec-domain DCT residual",
        "dct_formula": "Delta C_b\n= Csim,b\n- Cobs,b",
        "evidence_title": "Reliable frequency evidence",
        "evidence_1": "M_low: fixed low-band mask",
        "evidence_2": "M_ref * G_Q: Q-reliable mid band",
        "risk_title": "Local 8 x 8 block risk",
        "risk_formula": "R_b = gamma_low R_low,b\n+ gamma_ref R_ref,b",
        "detach": "Stop-gradient\nsg(R_b)",
        "gaussian_title": "Visible 3D Gaussians",
        "gaussian_sub": "projected centers pi(g_j) from rasterizer",
        "map_title": "Risk-to-Gaussian projection",
        "map_sub": "sample the risk map at each projected center",
        "sample_title": "Per-Gaussian risk",
        "sample_formula": "r_j = R_b(pi(g_j))",
        "attributes": "Gaussian attributes\nopacity alpha_j + scale s_j",
        "coupling_title": "Risk-aware capacity calibration",
        "coupling_formula": "r_j * alpha_j^2\n* exp(-s_j / sigma)",
        "coupling_sub": "large only for risky, tiny and opaque primitives",
        "loss_title": "FR-GEC loss",
        "loss_formula": "L_FR-GEC = mean_j[\nsg(r_j) * alpha_j^2\n* exp(-s_j/sigma)]",
        "update": "Update risky\nopacity / scale",
        "safe_note": "Reliable details:\nlittle or no penalty",
        "footer": "Stable path: fixed frequency masks + Q-table reliability; no relaxed-bin test and no learned adaptive gate.",
        "stage1": "1  BUILD LOCAL CODEC RISK",
        "stage2": "2  PROJECT RISK TO EXPLICIT PRIMITIVES",
        "stage3": "3  CALIBRATE GAUSSIAN CAPACITY",
    },
    "cn": {
        "dct_title": "压缩观测域 DCT 残差",
        "dct_formula": "Delta C_b\n= Csim,b\n- Cobs,b",
        "evidence_title": "可靠频率证据",
        "evidence_1": "M_low：固定低频结构掩码",
        "evidence_2": "M_ref * G_Q：量化可靠中低频",
        "risk_title": "局部 8 x 8 图块风险",
        "risk_formula": "R_b = gamma_low R_low,b\n+ gamma_ref R_ref,b",
        "detach": "停止梯度\nsg(R_b)",
        "gaussian_title": "当前视角可见的 3D Gaussian",
        "gaussian_sub": "由光栅化器获得投影中心 pi(g_j)",
        "map_title": "风险映射到 Gaussian",
        "map_sub": "在每个 Gaussian 投影中心采样二维风险",
        "sample_title": "每个 Gaussian 的风险",
        "sample_formula": "r_j = R_b(pi(g_j))",
        "attributes": "Gaussian 属性\n不透明度 alpha_j + 尺度 s_j",
        "coupling_title": "风险感知的表示容量校准",
        "coupling_formula": "r_j * alpha_j^2\n* exp(-s_j / sigma)",
        "coupling_sub": "只有高风险、很小且高不透明的 Gaussian 会受到明显惩罚",
        "loss_title": "FR-GEC 损失",
        "loss_formula": "L_FR-GEC = mean_j[\nsg(r_j) * alpha_j^2\n* exp(-s_j/sigma)]",
        "update": "更新高风险\nopacity / scale",
        "safe_note": "可靠细节区域：\n几乎不受惩罚",
        "footer": "稳定路径采用固定频带掩码与量化表可靠性，不使用 Relaxed-Bin 判断，也不使用可学习自适应 Gate。",
        "stage1": "1  构建局部压缩风险",
        "stage2": "2  将二维风险投影到显式 Gaussian",
        "stage3": "3  校准 Gaussian 表示容量",
    },
}


def get_chinese_font() -> FontProperties:
    for family in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Arial Unicode MS"):
        try:
            path = findfont(FontProperties(family=family), fallback_to_default=False)
        except ValueError:
            continue
        if Path(path).exists():
            return FontProperties(fname=path)
    return FontProperties(family="DejaVu Sans")


def box(
    ax: plt.Axes,
    xy: Tuple[float, float],
    wh: Tuple[float, float],
    *,
    face: str,
    edge: str,
    lw: float = 1.0,
    radius: float = 0.012,
    zorder: int = 2,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        xy,
        wh[0],
        wh[1],
        boxstyle=f"round,pad=0.006,rounding_size={radius}",
        facecolor=face,
        edgecolor=edge,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def arrow(
    ax: plt.Axes,
    start: Tuple[float, float],
    end: Tuple[float, float],
    *,
    color: str = COLORS["line"],
    lw: float = 1.15,
    dashed: bool = False,
    connectionstyle: str = "arc3",
    zorder: int = 1,
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=8.5,
            linewidth=lw,
            linestyle=(0, (3, 2)) if dashed else "solid",
            color=color,
            connectionstyle=connectionstyle,
            shrinkA=1.2,
            shrinkB=1.2,
            zorder=zorder,
        )
    )


def label(
    ax: plt.Axes,
    x: float,
    y: float,
    text: str,
    *,
    fontsize: float = 7,
    color: str = COLORS["ink"],
    weight: str = "normal",
    ha: str = "center",
    va: str = "center",
    font: FontProperties | None = None,
    zorder: int = 6,
) -> None:
    ax.text(
        x,
        y,
        text,
        ha=ha,
        va=va,
        fontsize=fontsize,
        color=color,
        fontweight=weight,
        fontproperties=font,
        linespacing=1.18,
        zorder=zorder,
    )


def draw_residual_grid(ax: plt.Axes, origin: Tuple[float, float], size: float) -> None:
    values = np.array(
        [
            [0.15, 0.10, -0.05, 0.03, 0.00, -0.02, 0.01, 0.00],
            [0.12, 0.08, -0.08, -0.03, 0.01, 0.00, 0.00, -0.01],
            [0.05, -0.06, -0.18, -0.10, 0.04, 0.02, 0.00, 0.00],
            [0.02, -0.04, -0.11, 0.16, 0.09, 0.01, -0.01, 0.00],
            [0.00, 0.01, 0.04, 0.10, 0.05, -0.02, -0.01, 0.00],
            [0.01, 0.00, 0.02, 0.03, -0.02, -0.01, 0.00, 0.00],
            [0.00, 0.00, 0.01, -0.01, 0.00, 0.00, 0.00, 0.00],
            [0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00],
        ]
    )
    cmap = LinearSegmentedColormap.from_list("residual", ["#5A82AA", "#FFFFFF", "#C26A55"])
    x0, y0 = origin
    cell = size / 8
    for v in range(8):
        for u in range(8):
            norm = (values[v, u] + 0.2) / 0.4
            ax.add_patch(
                Rectangle(
                    (x0 + u * cell, y0 + (7 - v) * cell),
                    cell,
                    cell,
                    facecolor=cmap(np.clip(norm, 0, 1)),
                    edgecolor="#D3DADC",
                    linewidth=0.25,
                    zorder=5,
                )
            )
    ax.add_patch(Rectangle((x0, y0), size, size, fill=False, edgecolor=COLORS["ink"], linewidth=0.65, zorder=6))


def risk_field(rows: int = 7, cols: int = 12) -> np.ndarray:
    yy, xx = np.mgrid[0:rows, 0:cols]
    field = (
        0.10
        + 0.78 * np.exp(-((xx - 3.0) ** 2 + (yy - 2.0) ** 2) / 3.0)
        + 0.62 * np.exp(-((xx - 9.0) ** 2 + (yy - 5.0) ** 2) / 4.0)
        + 0.28 * np.exp(-((xx - 7.0) ** 2 + (yy - 1.5) ** 2) / 2.0)
    )
    return np.clip(field, 0, 1)


def draw_risk_map(
    ax: plt.Axes,
    origin: Tuple[float, float],
    wh: Tuple[float, float],
    *,
    overlay_points: bool = False,
) -> None:
    values = risk_field()
    rows, cols = values.shape
    x0, y0 = origin
    cw, ch = wh[0] / cols, wh[1] / rows
    cmap = LinearSegmentedColormap.from_list("risk", ["#F3F6F7", "#E9C58E", "#B85E45"])
    for r in range(rows):
        for c in range(cols):
            ax.add_patch(
                Rectangle(
                    (x0 + c * cw, y0 + (rows - 1 - r) * ch),
                    cw,
                    ch,
                    facecolor=cmap(values[r, c]),
                    edgecolor="#D6DDDF",
                    linewidth=0.28,
                    zorder=4,
                )
            )
    ax.add_patch(Rectangle((x0, y0), wh[0], wh[1], fill=False, edgecolor=COLORS["ink"], linewidth=0.7, zorder=5))

    if overlay_points:
        points = [
            (1.5, 5.2, 0.10), (2.8, 4.6, 0.85), (4.0, 4.1, 0.72),
            (5.8, 2.1, 0.18), (7.4, 5.3, 0.30), (8.7, 1.6, 0.76),
            (9.8, 1.2, 0.88), (10.6, 4.0, 0.20),
        ]
        for px, py, risk in points:
            cx = x0 + (px / cols) * wh[0]
            cy = y0 + (py / rows) * wh[1]
            radius = 0.008 if risk > 0.65 else 0.011
            face = COLORS["risk"] if risk > 0.65 else COLORS["safe"]
            ax.add_patch(Circle((cx, cy), radius, facecolor=face, edgecolor="white", linewidth=0.8, zorder=8))
            ax.add_patch(Circle((cx, cy), radius + 0.003, fill=False, edgecolor=COLORS["ink"], linewidth=0.45, zorder=7))


def draw_gaussians(ax: plt.Axes, origin: Tuple[float, float]) -> None:
    x0, y0 = origin
    specs = [
        (0.02, 0.045, 0.045, 0.020, 20, COLORS["safe"], 0.38),
        (0.075, 0.085, 0.030, 0.014, -30, COLORS["blue"], 0.46),
        (0.125, 0.040, 0.018, 0.011, 12, COLORS["risk"], 0.92),
        (0.165, 0.085, 0.052, 0.018, -12, COLORS["teal"], 0.36),
        (0.215, 0.045, 0.016, 0.010, 38, COLORS["risk"], 0.95),
    ]
    for dx, dy, w, h, angle, color, alpha in specs:
        ax.add_patch(Ellipse((x0 + dx, y0 + dy), w, h, angle=angle,
                             facecolor=color, edgecolor=color, alpha=alpha, linewidth=1.0, zorder=6))


def draw_risk_bars(ax: plt.Axes, origin: Tuple[float, float]) -> None:
    x0, y0 = origin
    vals = [0.14, 0.82, 0.33, 0.91]
    for i, value in enumerate(vals):
        y = y0 + (3 - i) * 0.026
        label(ax, x0, y + 0.008, f"r_{i + 1}", fontsize=5.4, ha="left")
        ax.add_patch(Rectangle((x0 + 0.027, y), 0.083, 0.014, facecolor="#E2E7E9", edgecolor="none", zorder=4))
        color = COLORS["risk"] if value > 0.65 else COLORS["safe"]
        ax.add_patch(Rectangle((x0 + 0.027, y), 0.083 * value, 0.014, facecolor=color, edgecolor="none", zorder=5))


def render(language: str) -> None:
    t = TEXT[language]
    font = get_chinese_font() if language == "cn" else None
    fig = plt.figure(figsize=(7.2, 4.65), dpi=150)
    ax = fig.add_axes([0.012, 0.025, 0.976, 0.955])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    label(ax, 0.025, 0.953, t["stage1"], fontsize=6.1, color=COLORS["blue"], weight="bold", ha="left", font=font)
    label(ax, 0.025, 0.620, t["stage2"], fontsize=6.1, color=COLORS["teal"], weight="bold", ha="left", font=font)
    label(ax, 0.025, 0.302, t["stage3"], fontsize=6.1, color=COLORS["risk"], weight="bold", ha="left", font=font)

    # Stage 1: build stable block risk from the already-computed codec DCT residual.
    box(ax, (0.025, 0.725), (0.185, 0.185), face=COLORS["blue_fill"], edge=COLORS["blue"], lw=1.15)
    label(ax, 0.118, 0.882, t["dct_title"], fontsize=7.0, color=COLORS["blue"], weight="bold", font=font)
    draw_residual_grid(ax, (0.045, 0.748), 0.095)
    label(ax, 0.145, 0.795, t["dct_formula"], fontsize=4.9, ha="left", font=font)

    box(ax, (0.245, 0.725), (0.220, 0.185), face=COLORS["gold_fill"], edge=COLORS["gold"], lw=1.15)
    label(ax, 0.355, 0.882, t["evidence_title"], fontsize=7.3, color=COLORS["gold"], weight="bold", font=font)
    label(ax, 0.267, 0.824, t["evidence_1"], fontsize=6.2, ha="left", font=font)
    label(ax, 0.267, 0.776, t["evidence_2"], fontsize=6.2, ha="left", font=font)
    ax.add_patch(Rectangle((0.267, 0.846), 0.070, 0.010, facecolor=COLORS["safe"], edgecolor="none", zorder=5))
    ax.add_patch(Rectangle((0.347, 0.846), 0.095, 0.010, facecolor=COLORS["teal"], edgecolor="none", zorder=5))

    box(ax, (0.505, 0.705), (0.235, 0.225), face=COLORS["risk_fill"], edge=COLORS["risk"], lw=1.25)
    label(ax, 0.622, 0.902, t["risk_title"], fontsize=7.5, color=COLORS["risk"], weight="bold", font=font)
    draw_risk_map(ax, (0.528, 0.755), (0.190, 0.110))
    label(ax, 0.622, 0.729, t["risk_formula"], fontsize=5.35, font=font)

    box(ax, (0.790, 0.760), (0.145, 0.112), face=COLORS["neutral_fill"], edge=COLORS["line"], lw=1.0)
    label(ax, 0.862, 0.816, t["detach"], fontsize=7.2, color=COLORS["muted"], weight="bold", font=font)
    arrow(ax, (0.210, 0.817), (0.245, 0.817), color=COLORS["blue"])
    arrow(ax, (0.465, 0.817), (0.505, 0.817), color=COLORS["gold"])
    arrow(ax, (0.740, 0.817), (0.790, 0.817), color=COLORS["risk"])

    # Stage 2: map local risk to visible explicit primitives.
    box(ax, (0.045, 0.405), (0.250, 0.165), face=COLORS["neutral_fill"], edge=COLORS["line"], lw=1.0)
    label(ax, 0.170, 0.542, t["gaussian_title"], fontsize=7.4, color=COLORS["ink"], weight="bold", font=font)
    draw_gaussians(ax, (0.061, 0.418))
    label(ax, 0.170, 0.423, t["gaussian_sub"], fontsize=5.7, color=COLORS["muted"], font=font)

    box(ax, (0.360, 0.375), (0.320, 0.225), face=COLORS["teal_fill"], edge=COLORS["teal"], lw=1.3)
    label(ax, 0.520, 0.568, t["map_title"], fontsize=7.7, color=COLORS["teal"], weight="bold", font=font)
    draw_risk_map(ax, (0.390, 0.425), (0.260, 0.105), overlay_points=True)
    label(ax, 0.520, 0.399, t["map_sub"], fontsize=5.8, color=COLORS["muted"], font=font)

    box(ax, (0.745, 0.392), (0.205, 0.173), face=COLORS["risk_fill"], edge=COLORS["risk"], lw=1.15)
    label(ax, 0.848, 0.540, t["sample_title"], fontsize=7.0, color=COLORS["risk"], weight="bold", font=font)
    draw_risk_bars(ax, (0.770, 0.415))
    label(ax, 0.848, 0.402, t["sample_formula"], fontsize=5.25, font=font)

    arrow(ax, (0.862, 0.760), (0.610, 0.600), color=COLORS["risk"], dashed=True,
          connectionstyle="angle3,angleA=-90,angleB=0")
    arrow(ax, (0.295, 0.487), (0.360, 0.487), color=COLORS["teal"])
    arrow(ax, (0.680, 0.487), (0.745, 0.487), color=COLORS["risk"])

    # Stage 3: use detached risk to calibrate opacity/scale, not image colors.
    box(ax, (0.045, 0.105), (0.210, 0.135), face=COLORS["neutral_fill"], edge=COLORS["line"], lw=1.0)
    label(ax, 0.150, 0.173, t["attributes"], fontsize=7.0, color=COLORS["ink"], weight="bold", font=font)

    box(ax, (0.310, 0.075), (0.300, 0.195), face=COLORS["risk_fill"], edge=COLORS["risk"], lw=1.3)
    label(ax, 0.460, 0.242, t["coupling_title"], fontsize=7.4, color=COLORS["risk"], weight="bold", font=font)
    ax.add_patch(Ellipse((0.355, 0.160), 0.046, 0.020, angle=15, facecolor=COLORS["safe"], edgecolor=COLORS["safe"], alpha=0.35, zorder=5))
    ax.add_patch(Ellipse((0.392, 0.160), 0.018, 0.010, angle=-15, facecolor=COLORS["risk"], edgecolor=COLORS["risk"], alpha=0.95, zorder=5))
    label(ax, 0.425, 0.170, t["coupling_formula"], fontsize=6.0, ha="left", weight="bold", font=font)
    label(ax, 0.460, 0.107, t["coupling_sub"], fontsize=5.65, color=COLORS["muted"], font=font)

    box(ax, (0.665, 0.095), (0.195, 0.155), face=COLORS["blue_fill"], edge=COLORS["blue"], lw=1.25)
    label(ax, 0.762, 0.220, t["loss_title"], fontsize=7.5, color=COLORS["blue"], weight="bold", font=font)
    label(ax, 0.762, 0.165, t["loss_formula"], fontsize=4.85, font=font)
    label(ax, 0.762, 0.113, t["safe_note"], fontsize=4.85, color=COLORS["safe"], font=font)

    box(ax, (0.900, 0.110), (0.085, 0.125), face=COLORS["dark"], edge=COLORS["dark"], lw=1.0)
    label(ax, 0.942, 0.172, t["update"], fontsize=6.4, color="white", weight="bold", font=font)

    arrow(ax, (0.170, 0.405), (0.150, 0.240), color=COLORS["line"], dashed=True)
    arrow(ax, (0.255, 0.173), (0.310, 0.173), color=COLORS["line"])
    arrow(ax, (0.848, 0.392), (0.555, 0.270), color=COLORS["risk"],
          connectionstyle="angle3,angleA=-90,angleB=0")
    arrow(ax, (0.610, 0.173), (0.665, 0.173), color=COLORS["risk"])
    arrow(ax, (0.860, 0.173), (0.900, 0.173), color=COLORS["blue"])

    label(ax, 0.500, 0.025, t["footer"], fontsize=5.7, color=COLORS["muted"], font=font)

    base = OUT_DIR / f"ABCGS_FR_GEC_mechanism_{language}"
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.035)
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.035)
    fig.savefig(base.with_suffix(".png"), dpi=400, bbox_inches="tight", pad_inches=0.035)
    fig.savefig(base.with_suffix(".tiff"), dpi=600, bbox_inches="tight", pad_inches=0.035,
                pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


if __name__ == "__main__":
    render("en")
    render("cn")
    print(f"Exported FR-GEC figure bundle to: {OUT_DIR}")
