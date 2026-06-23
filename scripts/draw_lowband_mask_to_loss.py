from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle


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
    "ink": "#26343D",
    "muted": "#6C7A82",
    "line": "#98A7AE",
    "blue": "#315D93",
    "blue_fill": "#E9EFF8",
    "green": "#4E8A5A",
    "green_fill": "#E9F4EB",
    "gold": "#B8871B",
    "gold_fill": "#FFF3D5",
    "teal": "#347E86",
    "teal_fill": "#E7F2F3",
    "risk": "#B85E45",
    "risk_fill": "#F8ECE8",
    "neutral_fill": "#F5F7F8",
    "dark": "#29445F",
}

TEXT: Dict[str, Dict[str, str]] = {
    "en": {
        "res_title": "DCT residual",
        "res_formula": "Delta C_b = C_sim,b - C_obs,b",
        "charb_title": "Robust element-wise error",
        "charb_formula": "E_b = sqrt[(Delta C_b / 255)^2 + eps^2]",
        "mask_title": "Fixed low-band mask",
        "mask_formula": "M_low = 1[u + v <= 3]",
        "mask_count": "10 selected coefficients",
        "multiply": "element-wise\nselection",
        "masked_title": "Masked error matrix",
        "masked_formula": "E_low,b = M_low * E_b",
        "reduce_title": "Normalize and average",
        "reduce_formula": "sum(E_low) /\n[B * H_b * W_b * 10]",
        "scalar": "scalar\nL_low",
        "weighted": "lambda_low(t) * L_low",
        "total": "add to\nL_total",
        "gradient": "Mask = 1: gradient passes   |   Mask = 0: no low-band gradient",
        "footer": "Current configuration: eps = 1e-3, sum(M_low) = 10, cosine term weight = 0.",
        "step1": "1  COMPUTE NON-NEGATIVE ERROR",
        "step2": "2  SELECT LOW-FREQUENCY COEFFICIENTS",
        "step3": "3  REDUCE MATRIX TO ONE SCALAR",
    },
    "cn": {
        "res_title": "DCT 差值矩阵",
        "res_formula": "Delta C_b = C_sim,b - C_obs,b",
        "charb_title": "逐元素稳健误差",
        "charb_formula": "E_b = sqrt[(Delta C_b / 255)^2 + eps^2]",
        "mask_title": "固定低频 Mask",
        "mask_formula": "M_low = 1[u + v <= 3]",
        "mask_count": "选中10个低频系数",
        "multiply": "逐元素\n筛选",
        "masked_title": "Mask 后的误差矩阵",
        "masked_formula": "E_low,b = M_low * E_b",
        "reduce_title": "归一化并求平均",
        "reduce_formula": "sum(E_low) /\n[B * H_b * W_b * 10]",
        "scalar": "标量损失\nL_low",
        "weighted": "lambda_low(t) * L_low",
        "total": "加入\nL_total",
        "gradient": "Mask = 1：传递梯度   |   Mask = 0：不产生低频约束梯度",
        "footer": "当前配置：eps = 1e-3，sum(M_low) = 10，余弦项权重为0。",
        "step1": "1  计算非负逐元素误差",
        "step2": "2  选择低频系数",
        "step3": "3  将矩阵归约为一个标量",
    },
}


def chinese_font() -> FontProperties:
    for family in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Arial Unicode MS"):
        try:
            path = findfont(FontProperties(family=family), fallback_to_default=False)
        except ValueError:
            continue
        if Path(path).exists():
            return FontProperties(fname=path)
    return FontProperties(family="DejaVu Sans")


def add_box(
    ax: plt.Axes,
    xy: Tuple[float, float],
    wh: Tuple[float, float],
    *,
    face: str,
    edge: str,
    lw: float = 1.0,
    radius: float = 0.012,
    zorder: int = 2,
) -> None:
    ax.add_patch(
        FancyBboxPatch(
            xy,
            wh[0],
            wh[1],
            boxstyle=f"round,pad=0.006,rounding_size={radius}",
            facecolor=face,
            edgecolor=edge,
            linewidth=lw,
            zorder=zorder,
        )
    )


def add_arrow(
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


def text(
    ax: plt.Axes,
    x: float,
    y: float,
    value: str,
    *,
    fontsize: float = 7.0,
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
        value,
        ha=ha,
        va=va,
        fontsize=fontsize,
        color=color,
        fontweight=weight,
        fontproperties=font,
        linespacing=1.18,
        zorder=zorder,
    )


RESIDUAL = np.array(
    [
        [0.16, 0.10, -0.05, 0.03, 0.01, -0.02, 0.01, 0.00],
        [0.11, -0.09, -0.14, 0.05, 0.02, 0.00, -0.01, 0.00],
        [0.06, -0.07, 0.19, 0.10, -0.03, 0.01, 0.00, 0.00],
        [0.02, 0.04, 0.12, -0.16, 0.07, 0.02, -0.01, 0.00],
        [0.01, 0.02, -0.05, 0.08, 0.03, -0.02, 0.00, 0.00],
        [0.00, -0.01, 0.02, 0.03, -0.01, 0.00, 0.00, 0.00],
        [0.00, 0.00, 0.01, -0.01, 0.00, 0.00, 0.00, 0.00],
        [0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00],
    ],
    dtype=float,
)
CHARB = np.sqrt(RESIDUAL**2 + 0.001**2)
LOW_MASK = np.fromfunction(lambda v, u: (u + v) <= 3, (8, 8), dtype=int).astype(float)
MASKED = CHARB * LOW_MASK


def draw_matrix(
    ax: plt.Axes,
    origin: Tuple[float, float],
    size: float,
    values: np.ndarray,
    mode: str,
) -> None:
    x0, y0 = origin
    cell = size / 8
    if mode == "residual":
        cmap = LinearSegmentedColormap.from_list("res", ["#5A82AA", "#FFFFFF", "#C26A55"])
        normalized = np.clip((values + 0.20) / 0.40, 0, 1)
    elif mode == "mask":
        cmap = LinearSegmentedColormap.from_list("mask", ["#FFFFFF", COLORS["green"]])
        normalized = values
    else:
        cmap = LinearSegmentedColormap.from_list("err", ["#FFFFFF", "#F0C47D", COLORS["risk"]])
        vmax = max(float(values.max()), 1e-8)
        normalized = values / vmax

    for v in range(8):
        for u in range(8):
            if mode == "masked" and LOW_MASK[v, u] == 0:
                face = "#FFFFFF"
            else:
                face = cmap(float(normalized[v, u]))
            ax.add_patch(
                Rectangle(
                    (x0 + u * cell, y0 + (7 - v) * cell),
                    cell,
                    cell,
                    facecolor=face,
                    edgecolor="#D3DADD",
                    linewidth=0.28,
                    zorder=5,
                )
            )
    ax.add_patch(Rectangle((x0, y0), size, size, fill=False, edgecolor=COLORS["ink"], linewidth=0.68, zorder=6))


def render(language: str) -> None:
    t = TEXT[language]
    font = chinese_font() if language == "cn" else None

    fig = plt.figure(figsize=(7.2, 3.25), dpi=150)
    ax = fig.add_axes([0.012, 0.035, 0.976, 0.94])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    text(ax, 0.020, 0.955, t["step1"], fontsize=6.0, color=COLORS["blue"], weight="bold", ha="left", font=font)
    text(ax, 0.405, 0.955, t["step2"], fontsize=6.0, color=COLORS["green"], weight="bold", ha="left", font=font)
    text(ax, 0.690, 0.955, t["step3"], fontsize=6.0, color=COLORS["teal"], weight="bold", ha="left", font=font)

    # Residual matrix.
    add_box(ax, (0.020, 0.510), (0.170, 0.370), face=COLORS["blue_fill"], edge=COLORS["blue"], lw=1.2)
    text(ax, 0.105, 0.845, t["res_title"], fontsize=7.5, color=COLORS["blue"], weight="bold", font=font)
    draw_matrix(ax, (0.052, 0.590), 0.106, RESIDUAL, "residual")
    text(ax, 0.105, 0.545, t["res_formula"], fontsize=5.35, font=font)

    # Normalize and convert signed differences to non-negative robust errors.
    add_box(ax, (0.230, 0.510), (0.205, 0.370), face=COLORS["gold_fill"], edge=COLORS["gold"], lw=1.2)
    text(ax, 0.333, 0.845, t["charb_title"], fontsize=7.2, color=COLORS["gold"], weight="bold", font=font)
    draw_matrix(ax, (0.280, 0.590), 0.106, CHARB, "error")
    text(ax, 0.333, 0.545, t["charb_formula"], fontsize=4.95, font=font)
    add_arrow(ax, (0.190, 0.695), (0.230, 0.695), color=COLORS["blue"])
    text(ax, 0.210, 0.735, "/255", fontsize=5.8, color=COLORS["muted"], weight="bold", font=font)

    # Fixed low-frequency selector.
    add_box(ax, (0.255, 0.080), (0.155, 0.310), face=COLORS["green_fill"], edge=COLORS["green"], lw=1.15)
    text(ax, 0.333, 0.360, t["mask_title"], fontsize=6.8, color=COLORS["green"], weight="bold", font=font)
    draw_matrix(ax, (0.282, 0.165), 0.090, LOW_MASK, "mask")
    text(ax, 0.333, 0.130, t["mask_formula"], fontsize=5.15, font=font)
    text(ax, 0.333, 0.098, t["mask_count"], fontsize=4.75, color=COLORS["green"], font=font)

    # Element-wise multiplication and masked error.
    add_box(ax, (0.470, 0.465), (0.165, 0.415), face=COLORS["risk_fill"], edge=COLORS["risk"], lw=1.25)
    text(ax, 0.553, 0.845, t["masked_title"], fontsize=7.1, color=COLORS["risk"], weight="bold", font=font)
    draw_matrix(ax, (0.500, 0.580), 0.106, MASKED, "masked")
    text(ax, 0.553, 0.525, t["masked_formula"], fontsize=5.5, font=font)
    add_arrow(ax, (0.435, 0.695), (0.470, 0.695), color=COLORS["gold"])
    add_arrow(ax, (0.410, 0.245), (0.500, 0.465), color=COLORS["green"], connectionstyle="arc3,rad=-0.12")
    text(ax, 0.448, 0.410, t["multiply"], fontsize=5.15, color=COLORS["green"], weight="bold", font=font)

    # Reduction turns all selected entries across batch/blocks into one scalar.
    add_box(ax, (0.675, 0.530), (0.175, 0.290), face=COLORS["teal_fill"], edge=COLORS["teal"], lw=1.2)
    text(ax, 0.762, 0.785, t["reduce_title"], fontsize=7.0, color=COLORS["teal"], weight="bold", font=font)
    text(ax, 0.762, 0.680, "SUM", fontsize=13.0, color=COLORS["teal"], weight="bold", font=font)
    ax.plot([0.700, 0.825], [0.638, 0.638], color=COLORS["ink"], lw=0.9, zorder=5)
    text(ax, 0.762, 0.585, t["reduce_formula"], fontsize=5.15, font=font)
    add_arrow(ax, (0.635, 0.675), (0.675, 0.675), color=COLORS["risk"])

    add_box(ax, (0.885, 0.585), (0.090, 0.180), face=COLORS["dark"], edge=COLORS["dark"], lw=1.1)
    text(ax, 0.930, 0.675, t["scalar"], fontsize=7.0, color="white", weight="bold", font=font)
    add_arrow(ax, (0.850, 0.675), (0.885, 0.675), color=COLORS["teal"])

    # Scheduler weight and total objective.
    add_box(ax, (0.665, 0.175), (0.170, 0.125), face=COLORS["blue_fill"], edge=COLORS["blue"], lw=1.0)
    text(ax, 0.750, 0.238, t["weighted"], fontsize=6.1, color=COLORS["blue"], weight="bold", font=font)
    add_box(ax, (0.885, 0.175), (0.090, 0.125), face=COLORS["neutral_fill"], edge=COLORS["line"], lw=1.0)
    text(ax, 0.930, 0.238, t["total"], fontsize=6.0, color=COLORS["ink"], weight="bold", font=font)
    add_arrow(ax, (0.930, 0.585), (0.805, 0.300), color=COLORS["blue"], connectionstyle="arc3,rad=0.18")
    add_arrow(ax, (0.835, 0.238), (0.885, 0.238), color=COLORS["blue"])

    text(ax, 0.555, 0.330, t["gradient"], fontsize=5.5, color=COLORS["muted"], font=font)
    text(ax, 0.500, 0.035, t["footer"], fontsize=5.45, color=COLORS["muted"], font=font)

    base = OUT_DIR / f"ABCGS_lowband_mask_to_loss_{language}"
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.035)
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.035)
    fig.savefig(base.with_suffix(".png"), dpi=400, bbox_inches="tight", pad_inches=0.035)
    fig.savefig(base.with_suffix(".tiff"), dpi=600, bbox_inches="tight", pad_inches=0.035,
                pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


if __name__ == "__main__":
    render("en")
    render("cn")
    print(f"Exported low-band mask-to-loss figure bundle to: {OUT_DIR}")
