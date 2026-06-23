from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle


# Nature-style editable vector output.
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
    "line": "#9AA8AF",
    "neutral_fill": "#F5F7F8",
    "codec_fill": "#EAF1F7",
    "codec_edge": "#5E7E96",
    "q_fill": "#FFF4D6",
    "q_edge": "#B68A25",
    "low_fill": "#EAF5EC",
    "low_edge": "#4C8A5A",
    "low_cell": "#62A66E",
    "ref_fill": "#E9F4F5",
    "ref_edge": "#347E86",
    "ref_cell": "#3D929C",
    "loss_fill": "#E8EEF8",
    "loss_edge": "#315D93",
    "update_fill": "#273F58",
}


TEXT: Dict[str, Dict[str, str]] = {
    "en": {
        "clean": "3DGS clean render\nx_i = R_Theta(v_i)",
        "jpeg": "JPEG observation simulation\ncandidate quality + DiffJPEG",
        "sim": "Simulated compressed render\nx_i^sim = J_q(x_i)",
        "qtable": "JPEG header / candidate Q-tables",
        "obs": "Compressed observation\ny_i",
        "shared": "IDENTICAL JPEG-NATIVE TRANSFORM",
        "sim_lane": "simulated render",
        "obs_lane": "input JPEG",
        "y": "Y",
        "block": "8 x 8\nblocks",
        "dct": "DCT",
        "csim": "C_sim",
        "cobs": "C_obs",
        "residual": "DCT residual\nDelta C =\nC_sim - C_obs",
        "low_title": "Low-Band Structural Anchor",
        "low_mask": "Fixed mask:  u + v <= 3",
        "low_loss": "L_low = mean[M_low * rho(Delta C)]",
        "low_role": "Preserves luminance layout, contours and coarse geometry",
        "ref_title": "Quantization-Reliable Reference",
        "ref_mask": "Mid band:  3 < u + v <= 5",
        "ref_weight": "Q-derived reliability  G_Q(u,v)",
        "ref_loss": "L_ref = weighted mean[\nG_Q * M_ref * rho(Delta C)]",
        "ref_role": "Weights each frequency by codec reliability",
        "combine": "L_DCT = lambda_low L_low + lambda_ref L_ref",
        "update": "Update 3D\nGaussians",
        "note": "Main method: fixed frequency masks + Q-table-derived weights; no learned adaptive gate or relaxed-bin penalty.",
        "q_to_ref": "reliability",
        "q_to_jpeg": "codec state",
    },
    "cn": {
        "clean": "3DGS 干净渲染图\nx_i = R_Theta(v_i)",
        "jpeg": "JPEG 观测模拟\n候选质量状态 + DiffJPEG",
        "sim": "模拟压缩渲染图\nx_i^sim = J_q(x_i)",
        "qtable": "JPEG 头信息 / 候选量化表 Q",
        "obs": "输入压缩图像\ny_i",
        "shared": "两幅图执行完全相同的 JPEG 原生变换",
        "sim_lane": "模拟压缩渲染图",
        "obs_lane": "输入 JPEG 图像",
        "y": "Y",
        "block": "8 x 8\n分块",
        "dct": "DCT",
        "csim": "C_sim",
        "cobs": "C_obs",
        "residual": "DCT 残差\nDelta C =\nC_sim - C_obs",
        "low_title": "低频结构锚点（Low-Band Anchor）",
        "low_mask": "固定掩码：u + v <= 3",
        "low_loss": "L_low = mean[M_low * rho(Delta C)]",
        "low_role": "稳定亮度布局、主体轮廓与粗尺度几何结构",
        "ref_title": "量化可靠参考（Quantization-Reliable）",
        "ref_mask": "中低频范围：3 < u + v <= 5",
        "ref_weight": "由量化表得到可靠性权重 G_Q(u,v)",
        "ref_loss": "L_ref = weighted mean[\nG_Q * M_ref * rho(Delta C)]",
        "ref_role": "按 JPEG 编解码可靠程度分配频率监督强度",
        "combine": "L_DCT = lambda_low L_low + lambda_ref L_ref",
        "update": "更新 3D\n高斯参数",
        "note": "主方法采用固定频带掩码和量化表可靠性权重，不使用可学习自适应 Gate，也不计算 Relaxed-Bin 损失。",
        "q_to_ref": "可靠性权重",
        "q_to_jpeg": "压缩状态",
    },
}


def chinese_font() -> FontProperties:
    candidates = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Arial Unicode MS"]
    for family in candidates:
        path = findfont(FontProperties(family=family), fallback_to_default=False)
        if Path(path).exists():
            return FontProperties(fname=path)
    return FontProperties(family="DejaVu Sans")


def add_box(
    ax: plt.Axes,
    xy: Tuple[float, float],
    width: float,
    height: float,
    text: str,
    *,
    face: str,
    edge: str,
    fontsize: float = 7.2,
    weight: str = "normal",
    text_color: str = COLORS["ink"],
    radius: float = 0.012,
    lw: float = 1.0,
    fontproperties: FontProperties | None = None,
    zorder: int = 3,
) -> FancyBboxPatch:
    x, y = xy
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle=f"round,pad=0.006,rounding_size={radius}",
        facecolor=face,
        edgecolor=edge,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(patch)
    ax.text(
        x + width / 2,
        y + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color=text_color,
        fontweight=weight,
        fontproperties=fontproperties,
        linespacing=1.18,
        zorder=zorder + 1,
    )
    return patch


def add_arrow(
    ax: plt.Axes,
    start: Tuple[float, float],
    end: Tuple[float, float],
    *,
    color: str = COLORS["line"],
    lw: float = 1.15,
    dashed: bool = False,
    connectionstyle: str = "arc3",
    mutation_scale: float = 9.0,
    zorder: int = 2,
) -> FancyArrowPatch:
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=mutation_scale,
        linewidth=lw,
        linestyle=(0, (3, 2)) if dashed else "solid",
        color=color,
        connectionstyle=connectionstyle,
        shrinkA=1.5,
        shrinkB=1.5,
        zorder=zorder,
    )
    ax.add_patch(arrow)
    return arrow


def draw_transform_lane(
    ax: plt.Axes,
    y: float,
    lane_label: str,
    output_label: str,
    font: FontProperties | None,
) -> None:
    ax.text(0.603, y + 0.027, lane_label, ha="left", va="center", fontsize=5.7,
            color=COLORS["muted"], fontproperties=font)
    specs = [
        (0.688, 0.034, TEXT_ACTIVE["y"]),
        (0.728, 0.064, TEXT_ACTIVE["block"]),
        (0.798, 0.055, f"{TEXT_ACTIVE['dct']}\n{output_label}"),
    ]
    for x, w, label in specs:
        add_box(
            ax, (x, y), w, 0.055, label,
            face="white", edge=COLORS["codec_edge"], fontsize=5.6,
            radius=0.006, lw=0.75, fontproperties=font,
        )
    add_arrow(ax, (0.722, y + 0.0275), (0.728, y + 0.0275), lw=0.8, mutation_scale=6)
    add_arrow(ax, (0.792, y + 0.0275), (0.798, y + 0.0275), lw=0.8, mutation_scale=6)


def draw_mask_grid(
    ax: plt.Axes,
    origin: Tuple[float, float],
    size: float,
    mode: str,
) -> None:
    x0, y0 = origin
    cell = size / 8
    ref_cmap = LinearSegmentedColormap.from_list("ref", ["#DCEFF1", COLORS["ref_cell"]])
    for v in range(8):
        for u in range(8):
            freq = u + v
            if mode == "low":
                active = freq <= 3
                face = COLORS["low_cell"] if active else "#FFFFFF"
                alpha = 0.95 if active else 1.0
            else:
                active = 3 < freq <= 5
                reliability = np.exp(-0.22 * freq)
                face = ref_cmap(0.25 + 0.75 * reliability) if active else "#FFFFFF"
                alpha = 1.0
            rect = Rectangle(
                (x0 + u * cell, y0 + (7 - v) * cell),
                cell,
                cell,
                facecolor=face,
                edgecolor="#CCD4D7",
                linewidth=0.28,
                alpha=alpha,
                zorder=5,
            )
            ax.add_patch(rect)
    ax.add_patch(Rectangle((x0, y0), size, size, fill=False,
                           edgecolor=COLORS["ink"], linewidth=0.65, zorder=6))
    ax.text(x0 - 0.004, y0 + size + 0.006, "v", ha="right", va="bottom",
            fontsize=5.0, color=COLORS["muted"])
    ax.text(x0 + size + 0.004, y0 - 0.002, "u", ha="left", va="top",
            fontsize=5.0, color=COLORS["muted"])


def draw_branch(
    ax: plt.Axes,
    xy: Tuple[float, float],
    width: float,
    mode: str,
    t: Dict[str, str],
    font: FontProperties | None,
) -> None:
    x, y = xy
    if mode == "low":
        face, edge = COLORS["low_fill"], COLORS["low_edge"]
        title, mask, loss, role = t["low_title"], t["low_mask"], t["low_loss"], t["low_role"]
    else:
        face, edge = COLORS["ref_fill"], COLORS["ref_edge"]
        title, mask, loss, role = t["ref_title"], t["ref_mask"], t["ref_loss"], t["ref_role"]

    patch = FancyBboxPatch(
        (x, y), width, 0.205,
        boxstyle="round,pad=0.008,rounding_size=0.014",
        facecolor=face, edgecolor=edge, linewidth=1.25, zorder=3,
    )
    ax.add_patch(patch)
    ax.text(x + 0.016, y + 0.177, title, ha="left", va="center", fontsize=8.1,
            fontweight="bold", color=edge, fontproperties=font, zorder=6)
    draw_mask_grid(ax, (x + 0.018, y + 0.047), 0.105, mode)

    text_x = x + 0.145
    ax.text(text_x, y + 0.132, mask, ha="left", va="center", fontsize=6.5,
            color=COLORS["ink"], fontproperties=font, zorder=6)
    if mode == "ref":
        ax.text(text_x, y + 0.100, t["ref_weight"], ha="left", va="center", fontsize=6.4,
                color=edge, fontweight="bold", fontproperties=font, zorder=6)
        loss_y = y + 0.067
    else:
        loss_y = y + 0.094
    ax.text(text_x, loss_y, loss, ha="left", va="center", fontsize=6.15,
            color=COLORS["ink"], fontproperties=font, linespacing=1.2, zorder=6)
    ax.text(text_x, y + 0.030, role, ha="left", va="center", fontsize=5.85,
            color=COLORS["muted"], fontproperties=font, zorder=6)


def render(language: str) -> None:
    global TEXT_ACTIVE
    TEXT_ACTIVE = TEXT[language]
    t = TEXT_ACTIVE
    font = chinese_font() if language == "cn" else None

    fig = plt.figure(figsize=(7.2, 4.7), dpi=150)
    ax = fig.add_axes([0.012, 0.025, 0.976, 0.955])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Codec-domain observation path.
    add_box(ax, (0.025, 0.800), 0.155, 0.092, t["clean"],
            face=COLORS["neutral_fill"], edge=COLORS["line"], fontsize=7.0,
            fontproperties=font)
    add_box(ax, (0.220, 0.800), 0.175, 0.092, t["jpeg"],
            face=COLORS["codec_fill"], edge=COLORS["codec_edge"], fontsize=6.7,
            fontproperties=font)
    add_box(ax, (0.435, 0.800), 0.145, 0.092, t["sim"],
            face=COLORS["codec_fill"], edge=COLORS["codec_edge"], fontsize=6.7,
            fontproperties=font)
    add_arrow(ax, (0.180, 0.846), (0.220, 0.846), color=COLORS["codec_edge"])
    add_arrow(ax, (0.395, 0.846), (0.435, 0.846), color=COLORS["codec_edge"])

    add_box(ax, (0.220, 0.647), 0.175, 0.075, t["qtable"],
            face=COLORS["q_fill"], edge=COLORS["q_edge"], fontsize=6.35,
            fontproperties=font)
    add_box(ax, (0.435, 0.638), 0.145, 0.092, t["obs"],
            face=COLORS["neutral_fill"], edge=COLORS["line"], fontsize=7.0,
            fontproperties=font)
    add_arrow(ax, (0.307, 0.722), (0.307, 0.800), color=COLORS["q_edge"], dashed=True)
    ax.text(0.314, 0.759, t["q_to_jpeg"], ha="left", va="center", fontsize=5.2,
            color=COLORS["q_edge"], fontproperties=font)

    # Shared transform group with two explicit lanes.
    group = FancyBboxPatch(
        (0.596, 0.630), 0.264, 0.270,
        boxstyle="round,pad=0.008,rounding_size=0.014",
        facecolor="#FAFCFD", edgecolor=COLORS["codec_edge"], linewidth=0.95,
        linestyle=(0, (3, 2)), zorder=1,
    )
    ax.add_patch(group)
    ax.text(0.728, 0.875, t["shared"], ha="center", va="center", fontsize=5.7,
            fontweight="bold", color=COLORS["codec_edge"], fontproperties=font)
    draw_transform_lane(ax, 0.787, t["sim_lane"], t["csim"], font)
    draw_transform_lane(ax, 0.665, t["obs_lane"], t["cobs"], font)
    add_arrow(ax, (0.580, 0.846), (0.596, 0.815), color=COLORS["codec_edge"], mutation_scale=7)
    add_arrow(ax, (0.580, 0.684), (0.596, 0.693), color=COLORS["codec_edge"], mutation_scale=7)

    add_box(ax, (0.878, 0.680), 0.105, 0.156, t["residual"],
            face="#F8F1EF", edge="#9C6559", fontsize=7.0, weight="bold",
            fontproperties=font)
    add_arrow(ax, (0.860, 0.815), (0.878, 0.792), color="#9C6559", mutation_scale=7)
    add_arrow(ax, (0.860, 0.693), (0.878, 0.724), color="#9C6559", mutation_scale=7)

    # Complementary DCT-domain constraints.
    draw_branch(ax, (0.050, 0.342), 0.420, "low", t, font)
    draw_branch(ax, (0.530, 0.342), 0.420, "ref", t, font)
    add_arrow(ax, (0.931, 0.680), (0.260, 0.547), color=COLORS["low_edge"],
              connectionstyle="angle3,angleA=-90,angleB=0")
    add_arrow(ax, (0.931, 0.680), (0.740, 0.547), color=COLORS["ref_edge"],
              connectionstyle="angle3,angleA=-90,angleB=0")

    # Q-tables control reliability only; this is not a learned gate.
    add_arrow(ax, (0.395, 0.684), (0.720, 0.547), color=COLORS["q_edge"], dashed=True,
              connectionstyle="angle3,angleA=0,angleB=90", zorder=2)
    ax.text(0.504, 0.602, t["q_to_ref"], ha="center", va="center", fontsize=5.3,
            color=COLORS["q_edge"], fontproperties=font,
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.95))

    add_box(ax, (0.290, 0.132), 0.410, 0.092, t["combine"],
            face=COLORS["loss_fill"], edge=COLORS["loss_edge"], fontsize=8.2,
            weight="bold", fontproperties=font)
    add_box(ax, (0.770, 0.132), 0.180, 0.092, t["update"],
            face=COLORS["update_fill"], edge=COLORS["update_fill"], fontsize=7.2,
            weight="bold", text_color="white", fontproperties=font)
    add_arrow(ax, (0.260, 0.342), (0.410, 0.224), color=COLORS["low_edge"])
    add_arrow(ax, (0.740, 0.342), (0.580, 0.224), color=COLORS["ref_edge"])
    add_arrow(ax, (0.700, 0.178), (0.770, 0.178), color=COLORS["loss_edge"], lw=1.4)

    ax.text(0.500, 0.055, t["note"], ha="center", va="center", fontsize=5.7,
            color=COLORS["muted"], fontproperties=font)

    base = OUT_DIR / f"ABCGS_DCT_constraint_mechanism_{language}"
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.035)
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.035)
    fig.savefig(base.with_suffix(".png"), dpi=400, bbox_inches="tight", pad_inches=0.035)
    fig.savefig(base.with_suffix(".tiff"), dpi=600, bbox_inches="tight", pad_inches=0.035,
                pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


if __name__ == "__main__":
    render("en")
    render("cn")
    print(f"Exported figure bundle to: {OUT_DIR}")
