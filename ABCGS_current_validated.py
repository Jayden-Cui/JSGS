import json
import math
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from collections import deque

import imageio
import numpy as np
import torch
import torch.nn.functional as F
import tqdm

# -----------------------------------------------------------------------------
# ABCGS stable codec-domain DCT configuration.
# Default training path = quality interval blending + codec-domain DCT low/ref
# anchors + late ultra-weak opacity-size FR-GEC. The relaxed-bin adaptive gate
# is retained for ablation only and is disabled by default.
# -----------------------------------------------------------------------------
import tyro
import viser
import nerfview
from datasets.traj import generate_interpolated_path
from torch import Tensor
from PIL import Image
from torch.utils.tensorboard import SummaryWriter
from torch.utils.tensorboard import SummaryWriter
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from utils import (
    AppearanceOptModule,
    CameraOptModule,
    knn,
    normalized_quat_to_rotmat,
    rgb_to_sh,
    set_random_seed,
)
import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
gsplat_path = os.path.abspath(os.path.join(current_dir, '..', 'gsplat'))
basicsr_path = os.path.abspath(os.path.join(current_dir, '..', '..', 'BasicSR'))
basicsr_utils_path = os.path.join(basicsr_path, 'basicsr', 'utils')

sys.path.append(gsplat_path)
sys.path.append(basicsr_utils_path)

from rendering import rasterization
from diffjpeg import DiffJPEG

ZIGZAG_ORDER = [
    0, 1, 5, 6, 14, 15, 27, 28,
    2, 4, 7, 13, 16, 26, 29, 42,
    3, 8, 12, 17, 25, 30, 41, 43,
    9, 11, 18, 24, 31, 40, 44, 53,
    10, 19, 23, 32, 39, 45, 52, 54,
    20, 22, 33, 38, 46, 51, 55, 60,
    21, 34, 37, 47, 50, 56, 59, 61,
    35, 36, 48, 49, 57, 58, 62, 63,
]

JPEG_BASE_LUMA = np.array(
    [
        [16, 11, 10, 16, 24, 40, 51, 61],
        [12, 12, 14, 19, 26, 58, 60, 55],
        [14, 13, 16, 24, 40, 57, 69, 56],
        [14, 17, 22, 29, 51, 87, 80, 62],
        [18, 22, 37, 56, 68, 109, 103, 77],
        [24, 35, 55, 64, 81, 104, 113, 92],
        [49, 64, 78, 87, 103, 121, 120, 101],
        [72, 92, 95, 98, 112, 100, 103, 99],
    ],
    dtype=np.float32,
)

JPEG_BASE_CHROMA = np.array(
    [
        [17, 18, 24, 47, 99, 99, 99, 99],
        [18, 21, 26, 66, 99, 99, 99, 99],
        [24, 26, 56, 99, 99, 99, 99, 99],
        [47, 66, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
    ],
    dtype=np.float32,
)

def _jpeg_table_for_quality(base: np.ndarray, quality: int) -> np.ndarray:
    q = max(1, min(100, int(quality)))
    if q < 50:
        scale = 5000 / q
    else:
        scale = 200 - 2 * q
    table = np.floor((base * scale + 50) / 100).astype(np.int32)
    table = np.clip(table, 1, 255)
    return table

def _to_zigzag(table: np.ndarray) -> np.ndarray:
    flat = table.reshape(-1)
    return flat[np.array(ZIGZAG_ORDER, dtype=np.int32)]

def _estimate_quality_from_qtables(
    y_qtable: np.ndarray,
    c_qtable: Optional[np.ndarray],
    quality_tables: List[Tuple[int, np.ndarray, np.ndarray]],
) -> Optional[int]:
    if y_qtable is None:
        return None
    y_q = np.array(y_qtable, dtype=np.int32).reshape(-1)
    c_q = None
    if c_qtable is not None:
        c_q = np.array(c_qtable, dtype=np.int32).reshape(-1)
    best_q = None
    best_err = None
    for q, y_ref, c_ref in quality_tables:
        err = float(np.mean(np.abs(y_ref - y_q)))
        if c_q is not None:
            err += 0.5 * float(np.mean(np.abs(c_ref - c_q)))
        if best_err is None or err < best_err:
            best_err = err
            best_q = q
    return best_q



def _quality_to_float(quality) -> float:
    """Convert a scalar/tensor JPEG quality estimate to a Python float.

    The original code uses a single estimated JPEG quality factor.  For the
    interval experiment we keep this nominal value, but use it only as the
    center of a small plausible quality interval.
    """
    if isinstance(quality, torch.Tensor):
        return float(quality.detach().float().mean().item())
    return float(quality)


def _clamp_quality_value(q: float, q_min: int = 1, q_max: int = 100) -> int:
    return int(max(q_min, min(q_max, round(float(q)))))


def _frequency_loss(images: Tensor, cutoff: float, power: float) -> Tensor:
    if images.dim() == 4 and images.shape[-1] == 3:
        gray = images[..., 0] * 0.299 + images[..., 1] * 0.587 + images[..., 2] * 0.114
    else:
        gray = images.squeeze(-1)
    fft = torch.fft.rfft2(gray, norm="ortho")
    mag = torch.abs(fft)
    h, w = gray.shape[-2], gray.shape[-1]
    fy = torch.fft.fftfreq(h, device=gray.device).abs().view(-1, 1)
    fx = torch.fft.rfftfreq(w, device=gray.device).abs().view(1, -1)
    freq = torch.sqrt(fx ** 2 + fy ** 2)
    max_freq = freq.max().clamp_min(1e-6)
    weight = ((freq - cutoff) / (max_freq - cutoff)).clamp(0.0, 1.0) ** power
    return (mag * weight).mean()

def _block_artifact_loss(images: Tensor, block: int = 8, weight: float = 1.0) -> Tensor:
    if images.dim() == 4 and images.shape[-1] == 3:
        gray = images[..., 0] * 0.299 + images[..., 1] * 0.587 + images[..., 2] * 0.114
    else:
        gray = images.squeeze(-1)
    h, w = gray.shape[-2], gray.shape[-1]
    h_crop = (h // block) * block
    w_crop = (w // block) * block
    gray = gray[..., :h_crop, :w_crop]
    # compute boundary differences at block grid lines
    v_lines = gray[..., block - 1 : h_crop - 1 : block, :] - gray[..., block : h_crop : block, :]
    h_lines = gray[..., :, block - 1 : w_crop - 1 : block] - gray[..., :, block : w_crop : block]
    return weight * (v_lines.abs().mean() + h_lines.abs().mean())


def _dct_ortho_matrix(n: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    """Create an orthonormal DCT-II transform matrix of size n x n."""
    k = torch.arange(n, device=device, dtype=dtype).view(n, 1)
    x = torch.arange(n, device=device, dtype=dtype).view(1, n)
    mat = torch.cos(math.pi / float(n) * (x + 0.5) * k)
    mat[0, :] *= math.sqrt(1.0 / float(n))
    if n > 1:
        mat[1:, :] *= math.sqrt(2.0 / float(n))
    return mat


def _block_dct_luma(images: Tensor, block: int = 8) -> Tensor:
    """Differentiable JPEG-style 8x8 block DCT on luminance.

    Args:
        images: [B, H, W, 3] RGB tensor in [0, 1].
        block: JPEG block size, default 8.

    Returns:
        DCT coefficients with shape [B, Hb, Wb, 8, 8].  The input is converted
        to luma, scaled to [0,255], and shifted by 128 to mimic JPEG's DCT
        convention. Diagnostics call this function under ``torch.no_grad()``,
        while the low/reference losses keep its gradient path active.
    """
    if images.dim() != 4 or images.shape[-1] != 3:
        raise ValueError("_block_dct_luma expects [B, H, W, 3] RGB images")
    images = images.clamp(0.0, 1.0)
    y = images[..., 0] * 0.299 + images[..., 1] * 0.587 + images[..., 2] * 0.114
    y = y * 255.0 - 128.0
    h, w = y.shape[-2], y.shape[-1]
    h_crop = (h // block) * block
    w_crop = (w // block) * block
    y = y[..., :h_crop, :w_crop]
    # [B, Hb, Wb, 8, 8]
    blocks = y.unfold(1, block, block).unfold(2, block, block).contiguous()
    C = _dct_ortho_matrix(block, y.device, y.dtype)
    return torch.einsum("ux,bhwxy,vy->bhwuv", C, blocks, C)


def _mask_mean(values: Tensor, mask: Tensor, eps: float = 1e-8) -> Tensor:
    """Mean over block DCT coefficients selected by an 8x8 mask."""
    m = mask.to(device=values.device, dtype=values.dtype)
    while m.dim() < values.dim():
        m = m.unsqueeze(0)
    denom = m.sum().clamp_min(eps) * values.shape[0] * values.shape[1] * values.shape[2]
    return (values * m).sum() / denom

def _low_band_mask(device: torch.device, dtype: torch.dtype, kmax: int) -> Tensor:
    """Create an 8x8 JPEG DCT low-band mask with u+v <= kmax."""
    u = torch.arange(8, device=device, dtype=dtype).view(8, 1)
    v = torch.arange(8, device=device, dtype=dtype).view(1, 8)
    return ((u + v) <= float(kmax)).to(dtype)


def _charbonnier(x: Tensor, eps: float = 1e-3) -> Tensor:
    """Robust Charbonnier penalty."""
    return torch.sqrt(x * x + float(eps) * float(eps))

class JPEGResidualNet(torch.nn.Module):
    """
    极轻量级3层CNN，专用于在3DGS联合优化中提取并吸收JPEG离散高频伪影残差。
    参数量极小（约10K），不会拖慢 3DGS 的渲染帧率。
    """
    def __init__(self, in_channels=3, mid_channels=32):
        super(JPEGResidualNet, self).__init__()
        # 3层 3x3 卷积，感受野刚好覆盖 7x7，完美匹配 JPEG 的 8x8 DCT 块级伪影特征
        self.net = torch.nn.Sequential(
            torch.nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, padding_mode='reflect'),
            torch.nn.LeakyReLU(0.2, inplace=True),
            torch.nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1, padding_mode='reflect'),
            torch.nn.LeakyReLU(0.2, inplace=True),
            torch.nn.Conv2d(mid_channels, 3, kernel_size=3, padding=1, padding_mode='reflect')
        )
        
        # 【极其重要】：零初始化策略
        # 确保训练初期 CNN 输出的残差完全为 0，防止破坏 3DGS 初期的几何建立
        torch.nn.init.zeros_(self.net[4].weight)
        torch.nn.init.zeros_(self.net[4].bias)

    def forward(self, x):
        # 输入 x: 纯净渲染图
        # 输出: 3通道的高频伪影残差图
        return self.net(x)

@dataclass
class Config:
    # Disable viewer
    disable_viewer: bool = True
    # Path to the .pt file. If provide, it will skip training and render a video
    ckpt: Optional[str] = None

    # Path to the Mip-NeRF 360 dataset
    data_dir: str = "../data/NeRF_360/bicycle"
    # Low-light Input or Enhancement Comparision Methods
    exp_name: str = "variance"
    # exp_name: str = "low"
    # Downsample factor for the dataset
    data_factor: int = 8
    # Directory to save results
    result_dir: str = "results/garden"
    # Every N images there is a test image
    test_every: int = 8
    # Random crop size for training  (experimental)
    patch_size: Optional[int] = None
    # A global scaler that applies to the scene size related parameters
    global_scale: float = 1.0

    # Port for the viewer server
    port: int = 8080

    # Batch size for training. Learning rates are scaled automatically
    batch_size: int = 1
    # A global factor to scale the number of training steps
    steps_scaler: float = 1.0

    # Number of training steps
    max_steps: int = 10_000
    # Steps to evaluate the model
    eval_steps: List[int] = field(default_factory=lambda: [5_000, 7_000, 10_000])
    # Steps to save the model
    save_steps: List[int] = field(default_factory=lambda: [5_000, 8_000, 10_000])
    
    # Degree of spherical harmonics
    sh_degree: int = 3
    # Turn on another SH degree every this steps
    sh_degree_interval: int = 1000
    # Initial opacity of GS
    init_opa: float = 0.1
    # Weight for SSIM loss
    ssim_lambda: float = 0.2
    use_diffjpeg: bool =True
    jpeg_quality: int = 10
    jpeg_lambda: float = 1.0
    jpeg_mix_ratio: Optional[float] = None

    # ------------------------------------------------------------------
    # Step-1 blind-relaxed interval experiment.
    # Instead of treating the estimated JPEG quality as an exact compression
    # factor, use it as the center of a plausible quality interval.  This is a
    # minimal change toward the paper's blind-relaxed candidate-state view while
    # preserving the original high-metric training objective.
    #
    # quality_interval_mode:
    #   center      : identical to the original single-quality behavior.
    #   image_mean  : average DiffJPEG images over interval candidates.
    #   mean        : average candidate observation losses.
    #   worst       : use the worst candidate loss.
    #   blend_mean  : (1-w)*center_loss + w*mean(candidate_losses). Recommended.
    #   blend_worst : (1-w)*center_loss + w*worst(candidate_losses).
    # ------------------------------------------------------------------
    use_quality_interval: bool = True
    quality_interval_radius: int = 8
    quality_interval_min: int = 1
    quality_interval_max: int = 100
    quality_interval_mode: str = "blend_mean"
    quality_interval_weight: float = 0.25
    # Stage-1.2: weak adversarial/top-k interval aggregation.
    # topk=1 gives a max/worst candidate; topk=2 averages the two worst candidates.
    quality_interval_topk: int = 1
    # Stage-1.3: dynamic radius. Low-quality images are assigned wider intervals,
    # high-quality images narrower intervals. This is disabled by default so the
    # previous interval_blend result is exactly reproducible unless enabled.
    quality_interval_dynamic_radius: bool = False
    quality_interval_low_q: float = 30.0
    quality_interval_high_q: float = 70.0
    quality_interval_low_radius: int = 10
    quality_interval_mid_radius: int = 6
    quality_interval_high_radius: int = 4
    # Log individual candidate observation losses to TensorBoard / terminal.
    quality_interval_log_losses: bool = True

    # ------------------------------------------------------------------
    # Stage-2 diagnostic-only JPEG block-DCT statistics.
    # These metrics do NOT enter the training loss.  They are used to verify
    # whether the quality interval candidates induce meaningful DCT-domain
    # reliability and quantization-feasibility signals before adding any DCT
    # supervision in later stages.
    # ------------------------------------------------------------------
    use_dct_diagnostics: bool = False
    # Stage-2.1: pure no-op diagnostics. Compute infrequently, after optimizer/densification,
    # and on CPU by default so diagnostics do not perturb CUDA memory or growth decisions.
    dct_diag_every: int = 500
    dct_diag_start_step: int = 5000
    dct_diag_post_step_only: bool = True
    dct_diag_on_cpu: bool = True
    dct_diag_block: int = 8
    dct_diag_coeff_scale: float = 255.0
    dct_diag_low_band: int = 3
    dct_diag_ref_band: int = 6
    dct_diag_high_band: int = 8
    dct_diag_reliability_beta: float = 2.0
    dct_diag_reliability_eta: float = 1.0
    dct_diag_use_interval_candidates: bool = True
    # Stage-2.2: compute DCT diagnostics only after training from a checkpoint.
    # This is the cleanest no-op mode: diagnostics never run inside the training loop.
    dct_diag_eval_only: bool = False
    dct_diag_eval_split: str = "train"  # train: compressed observations; val: current validation split
    dct_diag_eval_max_batches: int = 0  # 0 = all batches

    # ------------------------------------------------------------------
    # Stage-4: post-hoc Gaussian-level diagnostics for FR-GEC/D module.
    # These diagnostics do NOT enter training loss. They project quality/DCT
    # reliability to visible Gaussian primitives after a checkpoint is trained,
    # then measure whether low-reliability Gaussians are tiny, opaque, or
    # over-anisotropic. This validates the representation-level motivation
    # before adding any FR-GEC regularizer.
    # ------------------------------------------------------------------
    gaussian_diag_eval_only: bool = False
    gaussian_diag_eval_split: str = "train"
    gaussian_diag_eval_max_batches: int = 0
    gaussian_diag_use_interval_candidates: bool = True
    gaussian_diag_reliability_beta: float = 2.0
    gaussian_diag_reliability_eta: float = 1.0
    gaussian_diag_low_rel_quantile: float = 0.30
    gaussian_diag_high_rel_quantile: float = 0.70
    gaussian_diag_tiny_scale_quantile: float = 0.10
    gaussian_diag_opaque_threshold: float = 0.50
    gaussian_diag_aniso_threshold: float = 10.0
    gaussian_diag_weight_by_radius: bool = True
    gaussian_diag_compute_bbe: bool = True

    # ------------------------------------------------------------------
    # Stage-5: late ultra-weak opacity-size coupling for FR-GEC.
    # This is the safest representation-level term after Gaussian diagnostics:
    # it only discourages low-reliability visible Gaussians from becoming
    # simultaneously tiny and opaque.  It does NOT suppress anisotropy and does
    # NOT directly enlarge all small Gaussians, avoiding damage to real details.
    # ------------------------------------------------------------------
    use_fr_gec_opa_size_loss: bool = False
    fr_gec_opa_weight: float = 3e-6
    fr_gec_opa_start_step: int = 9000
    fr_gec_opa_full_step: int = 9800
    fr_gec_opa_tiny_scale_quantile: float = 0.10
    fr_gec_opa_sigma_factor: float = 4.0
    fr_gec_opa_opaque_power: float = 2.0
    fr_gec_opa_loss_clip: float = 1.0
    fr_gec_opa_use_dct_gate: bool = True
    fr_gec_opa_use_view_reliability: bool = True
    fr_gec_opa_reliability_low: float = 0.40
    fr_gec_opa_reliability_high: float = 0.55
    fr_gec_opa_max_visible_gaussians: int = 0  # 0 = all visible Gaussians

    # ------------------------------------------------------------------
    # Redesigned FR-GEC: Quality-DCT guided local Gaussian capacity control.
    # Instead of using only a scalar view reliability, this module combines
    # (1) JPEG quality/quantization reliability and (2) block-DCT relaxed-bin
    # violation maps. The resulting local DCT-risk map is sampled at projected
    # Gaussian positions and used to calibrate only risky visible Gaussians.
    # Inspired by HQGS-style degradation guidance (explicitly guiding Gaussian
    # primitives with reliable structural cues) and Mip-Splatting-style
    # frequency-to-Gaussian-capacity reasoning, but specialized to JPEG DCT.
    # ------------------------------------------------------------------
    use_fr_gec_qd_loss: bool = False
    fr_gec_qd_start_step: int = 9000
    fr_gec_qd_full_step: int = 9800
    # Term weights are internal to this module and should remain very small.
    fr_gec_qd_opa_weight: float = 1e-6
    fr_gec_qd_scale_weight: float = 2e-7
    fr_gec_qd_aniso_weight: float = 0.0
    fr_gec_qd_block: int = 8
    fr_gec_qd_band: int = 8
    fr_gec_qd_base_delta: float = 0.10
    fr_gec_qd_q_delta: float = 0.15
    fr_gec_qd_freq_delta: float = 0.10
    fr_gec_qd_reliability_beta: float = 2.0
    fr_gec_qd_reliability_eta: float = 1.0
    fr_gec_qd_coeff_scale: float = 255.0
    fr_gec_qd_dct_risk_low: float = 0.04
    fr_gec_qd_dct_risk_high: float = 0.18
    fr_gec_qd_quality_risk_low: float = 0.35
    fr_gec_qd_quality_risk_high: float = 0.65
    fr_gec_qd_quality_weight: float = 0.35
    fr_gec_qd_dct_weight: float = 0.65
    fr_gec_qd_min_risk: float = 0.0
    fr_gec_qd_risk_power: float = 1.0
    fr_gec_qd_tiny_scale_quantile: float = 0.10
    fr_gec_qd_sigma_factor: float = 4.0
    fr_gec_qd_scale_floor_mult: float = 1.0
    fr_gec_qd_aniso_max: float = 50.0
    fr_gec_qd_loss_clip: float = 1.0
    fr_gec_qd_max_visible_gaussians: int = 0
    fr_gec_qd_use_interval_candidates: bool = True
    fr_gec_qd_use_dct_gate: bool = True

    # ------------------------------------------------------------------
    # Stage-3.1: late, ultra-weak DCT low-band anchor.
    # This is the first training loss that uses JPEG-native block-DCT signals.
    # It is deliberately small and late-started so it cannot override the
    # validated interval_blend objective from Stage-1/2.2.
    # ------------------------------------------------------------------
    use_dct_lowband_loss: bool = True
    dct_lowband_weight: float = 5e-4
    dct_lowband_start_step: int = 7000
    dct_lowband_full_step: int = 9500
    dct_lowband_band: int = 3
    dct_lowband_coeff_scale: float = 255.0
    dct_lowband_charb_eps: float = 1e-3
    dct_lowband_cos_weight: float = 0.0
    dct_lowband_loss_clip: float = 1.0

    # ------------------------------------------------------------------
    # Stage-3.2: late, ultra-weak reliable DCT reference.
    # This is added only after Stage-3.1 low-band anchor is validated.
    # It uses qtable/frequency-induced reliability to weight the mid-frequency
    # DCT coefficients.  Keep this much weaker than the validated low-band
    # anchor; relaxed bin loss is still post-hoc diagnostic only.
    # ------------------------------------------------------------------
    use_dct_ref_loss: bool = True
    dct_ref_weight: float = 2e-4
    dct_ref_start_step: int = 7500
    dct_ref_full_step: int = 9500
    dct_ref_band: int = 5
    dct_ref_coeff_scale: float = 255.0
    dct_ref_charb_eps: float = 1e-3
    dct_ref_loss_clip: float = 1.0
    dct_ref_reliability_beta: float = 2.0
    dct_ref_reliability_eta: float = 1.0
    dct_ref_use_interval_candidates: bool = True

    # ------------------------------------------------------------------
    # Stage-3.3 ablation only: adaptive gated DCT low/ref anchor.
    # Fixed DCT anchors help protocols with strong DCT inconsistency but can
    # over-regularize stable inputs. This gate estimates the current batch's
    # detached relaxed-bin violation and scales both low-band and reliable-ref
    # losses only when the violation is large.
    # ------------------------------------------------------------------
    use_dct_adaptive_gate: bool = False
    dct_gate_low: float = 0.08
    dct_gate_high: float = 0.20
    dct_gate_start_step: int = 7000
    dct_gate_full_step: int = 9000
    dct_gate_min: float = 0.0
    dct_gate_max: float = 1.0
    dct_gate_reliability_beta: float = 2.0
    dct_gate_reliability_eta: float = 1.0
    dct_gate_use_interval_candidates: bool = True
    dct_gate_use_ema: bool = True
    dct_gate_ema_alpha: float = 0.25

    use_dual_render: bool = False
    dual_low_weight: float = 0.2
    use_enh_loss: bool = True
    enh_loss_weight: float = 1.0
    enh_image_dir: Optional[str] = None
    use_enh_supervision: bool = True
    use_freq_loss: bool = True
    freq_loss_weight: float = 0.05
    freq_loss_cutoff: float = 0.1
    freq_loss_power: float = 2.0
    use_block_loss: bool = True
    block_loss_weight: float = 0.02
    block_size: int = 8
    use_enh_cycle: bool = True
    enh_cycle_weight: float = 0.1
    use_jpeg_table_quality: bool = True
    use_view_weighting: bool = True
    view_weight_eps: float = 0.1
    use_view_regularization: bool = True
    view_opa_weight: float = 1e-3
    view_scale_weight: float = 1e-3
    view_quality_min: float = 1.0
    view_quality_max: float = 100.0
    use_dynamic_quality_bins: bool = False
    qk_buffer_size: int = 5000
    qk_update_every: int = 200
    qk_ema_alpha: float = 0.05
    qk_quantile_low: float = 0.25
    qk_quantile_high: float = 0.75
    qk_min_range: float = 5.0
    low_loss_weight: float = 2.0
    mid_loss_weight: float = 1.0
    high_loss_weight: float = 0.7
    low_opa_mult: float = 1.35
    mid_opa_mult: float = 1.0
    high_opa_mult: float = 0.9
    low_scale_mult: float = 0.8
    mid_scale_mult: float = 1.0
    high_scale_mult: float = 1.2

    # Near plane clipping distance
    near_plane: float = 0.01
    # Far plane clipping distance
    far_plane: float = 1e10

    # GSs with opacity below this value will be pruned
    prune_opa: float = 0.005
    # GSs with image plane gradient above this value will be split/duplicated
    grow_grad2d: float = 0.0003
    # GSs with scale below this value will be duplicated. Above will be split
    grow_scale3d: float = 0.01
    # GSs with scale above this value will be pruned.
    prune_scale3d: float = 0.1

    # Start refining GSs after this iteration
    refine_start_iter: int = 500
    # Stop refining GSs after this iteration
    refine_stop_iter: int = 6_000
    # Reset opacities every this steps
    reset_every: int = 3000
    # Refine GSs every this steps
    refine_every: int = 100

    # Use packed mode for rasterization, this leads to less memory usage but slightly slower.
    packed: bool = False
    # Use sparse gradients for optimization. (experimental)
    sparse_grad: bool = False
    # Use absolute gradient for pruning. This typically requires larger --grow_grad2d, e.g., 0.0008 or 0.0006
    absgrad: bool = False
    # Anti-aliasing in rasterization. Might slightly hurt quantitative metrics.
    antialiased: bool = False

    # Use random background for training to discourage transparency
    random_bkgd: bool = False

    # Enable camera optimization.
    pose_opt: bool = False
    # Learning rate for camera optimization
    pose_opt_lr: float = 1e-5
    # Regularization for camera optimization as weight decay
    pose_opt_reg: float = 1e-6
    # Add noise to camera extrinsics. This is only to test the camera pose optimization.
    pose_noise: float = 0.0

    # Enable appearance optimization. (experimental)
    app_opt: bool = False
    # Appearance embedding dimension
    app_embed_dim: int = 16
    # Learning rate for appearance optimization
    app_opt_lr: float = 1e-3
    # Regularization for appearance optimization as weight decay
    app_opt_reg: float = 1e-6

    # Enable depth loss. (experimental)
    depth_loss: bool = False
    # Weight for depth loss
    depth_lambda: float = 1e-2

    # Dump information to tensorboard every this steps
    tb_every: int = 100
    # Save training images to tensorboard
    tb_save_image: bool = False

    def adjust_steps(self, factor: float):
        self.eval_steps = [int(i * factor) for i in self.eval_steps]
        self.save_steps = [int(i * factor) for i in self.save_steps]
        self.max_steps = int(self.max_steps * factor)
        self.sh_degree_interval = int(self.sh_degree_interval * factor)
        self.refine_start_iter = int(self.refine_start_iter * factor)
        self.refine_stop_iter = int(self.refine_stop_iter * factor)
        self.reset_every = int(self.reset_every * factor)
        self.refine_every = int(self.refine_every * factor)

cfg = tyro.cli(Config)

if cfg.exp_name in ["low", "over_exp"]:
    from datasets.colmap import Dataset, Parser
else:
    from datasets.colmap_mip360 import Dataset, Parser

def create_splats_with_optimizers(
    points: Tensor,  # [N, 3]
    rgbs: Tensor,  # [N, 3]
    frame_nums: int, # Training Frame Number
    scene_scale: float = 1.0,
    sh_degree: int = 3,
    init_opacity: float = 0.1,
    sparse_grad: bool = False,
    batch_size: int = 1,
    feature_dim: Optional[int] = None,
    device: str = "cuda",
) -> Tuple[torch.nn.ParameterDict, torch.optim.Optimizer]:
    N = points.shape[0]

    # Initialize the GS size to be the average dist of the 3 nearest neighbors
    dist2_avg = (knn(points, 4)[:, 1:] ** 2).mean(dim=-1)  # [N,]   
    dist_avg = torch.sqrt(dist2_avg)
    scales = torch.log(dist_avg).unsqueeze(-1).repeat(1, 3)  # [N, 3]
    quats = torch.rand((N, 4))  # [N, 4]
    opacities = torch.logit(torch.full((N,), init_opacity))  # [N,]
    print('opacities', opacities.shape)
    # print('quats', quats.shape)
    # print('scales', scales.shape)
    params = [
        # name, value, lr
        ("means3d", torch.nn.Parameter(points), 1.6e-4 * scene_scale),
        ("scales", torch.nn.Parameter(scales), 5e-3),
        ("quats", torch.nn.Parameter(quats), 1e-3),
        ("opacities", torch.nn.Parameter(opacities), 5e-2),
    ]

    if feature_dim is None:    # None      
        # color is SH coefficients.     
        colors = torch.zeros((N, (sh_degree + 1) ** 2, 3))  # [N, K, 3]
        colors[:, 0, :] = rgb_to_sh(rgbs)   # rgb to sh
        params.append(("sh0", torch.nn.Parameter(colors[:, :1, :]), 2.5e-3))
        params.append(("shN", torch.nn.Parameter(colors[:, 1:, :]), 2.5e-3 / 20))
        
    else:
        # features will be used for appearance and view-dependent shading
        features = torch.rand(N, feature_dim)  # [N, feature_dim]
        params.append(("features", torch.nn.Parameter(features), 2.5e-3))
        colors = torch.logit(rgbs)  # [N, 3]
        params.append(("colors", torch.nn.Parameter(colors), 2.5e-3))

    # Basic curve (1D look-up table)
    #LUT_t = torch.nn.Parameter(torch.linspace(0, 1, 200))   # An Learnable Curve
    #params.append(("curve", torch.nn.Parameter(LUT_t), 2.5e-3 / 10))

    splats = torch.nn.ParameterDict({n: v for n, v, _ in params}).to(device)    

    # Scale learning rate based on batch size, reference:
    # https://www.cs.princeton.edu/~smalladi/blog/2024/01/22/SDEs-ScalingRules/
    # Note that this would not make the training exactly equivalent, see
    # https://arxiv.org/pdf/2402.18824v1
    optimizers = [
        (torch.optim.SparseAdam if sparse_grad else torch.optim.Adam)(
            [{"params": splats[name], "lr": lr * math.sqrt(batch_size), "name": name}],
            eps=1e-15 / math.sqrt(batch_size),
            betas=(1 - batch_size * (1 - 0.9), 1 - batch_size * (1 - 0.999)),
        )
        for name, _, lr in params
    ]
    return splats, optimizers


class Runner:
    """Engine for training and testing."""

    def __init__(self, cfg: Config) -> None:
        set_random_seed(42)

        self.cfg = cfg
        self.device = "cuda"

        # Where to dump results.
        os.makedirs(cfg.result_dir, exist_ok=True)

        # Setup output directories.
        self.ckpt_dir = f"{cfg.result_dir}/ckpts"
        os.makedirs(self.ckpt_dir, exist_ok=True)
        self.stats_dir = f"{cfg.result_dir}/stats"
        os.makedirs(self.stats_dir, exist_ok=True)
        self.render_dir = f"{cfg.result_dir}/renders"
        os.makedirs(self.render_dir, exist_ok=True)
        self.render_dir_depth = f"{cfg.result_dir}/renders_depth"
        os.makedirs(self.render_dir_depth, exist_ok=True)

        # Tensorboard
        self.writer = SummaryWriter(log_dir=f"{cfg.result_dir}/tb")

        # Load data: Training data should contain initial points and colors.
        self.parser = Parser(
            data_dir=cfg.data_dir,
            exp_name = cfg.exp_name,
            factor=cfg.data_factor, # down scale ratio
            normalize=True,
            test_every=cfg.test_every,
        )
        self.trainset = Dataset(    # Training Set
            self.parser,
            split="train",
            patch_size=cfg.patch_size,
            load_depths=cfg.depth_loss,
        )
        self.valset = Dataset(self.parser, split="val") # Validation Set
        self.scene_scale = self.parser.scene_scale * 1.1 * cfg.global_scale
        print("Scene scale:", self.scene_scale)
        print("training set length", len(self.trainset))    # Training View Numbers
        # Model
        feature_dim = 32 if cfg.app_opt else None
        
        self.splats, self.optimizers = create_splats_with_optimizers(   
            torch.from_numpy(self.parser.points).float(),
            torch.from_numpy(self.parser.points_rgb / 255.0).float(),
            frame_nums = len(self.trainset),
            scene_scale=self.scene_scale,
            sh_degree=cfg.sh_degree,
            init_opacity=cfg.init_opa,
            sparse_grad=cfg.sparse_grad,
            batch_size=cfg.batch_size,
            feature_dim=feature_dim,
            device=self.device,
        )
        print("Model initialized. Number of GS:", len(self.splats["means3d"]))
        # print("The learnable curve dims", self.splats["curve"].shape[-1])

        self.pose_optimizers = []
        if cfg.pose_opt:
            self.pose_adjust = CameraOptModule(len(self.trainset)).to(self.device)
            self.pose_adjust.zero_init()
            self.pose_optimizers = [
                torch.optim.Adam(
                    self.pose_adjust.parameters(),
                    lr=cfg.pose_opt_lr * math.sqrt(cfg.batch_size),
                    weight_decay=cfg.pose_opt_reg,
                )
            ]

        if cfg.pose_noise > 0.0:
            self.pose_perturb = CameraOptModule(len(self.trainset)).to(self.device)
            self.pose_perturb.random_init(cfg.pose_noise)

        self.app_optimizers = []
        if cfg.app_opt:
            self.app_module = AppearanceOptModule(
                len(self.trainset), feature_dim, cfg.app_embed_dim, cfg.sh_degree
            ).to(self.device)
            # initialize the last layer to be zero so that the initial output is zero.
            torch.nn.init.zeros_(self.app_module.color_head[-1].weight)
            torch.nn.init.zeros_(self.app_module.color_head[-1].bias)
            self.app_optimizers = [
                torch.optim.Adam(
                    self.app_module.embeds.parameters(),
                    lr=cfg.app_opt_lr * math.sqrt(cfg.batch_size) * 10.0,
                    weight_decay=cfg.app_opt_reg,
                ),
                torch.optim.Adam(
                    self.app_module.color_head.parameters(),
                    lr=cfg.app_opt_lr * math.sqrt(cfg.batch_size),
                ),
            ]

        # Losses & Metrics.
        self.ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(self.device)
        self.psnr = PeakSignalNoiseRatio(data_range=1.0).to(self.device)
        self.lpips = LearnedPerceptualImagePatchSimilarity(normalize=True).to(
            self.device
        )
        self.diffjpeg = DiffJPEG(differentiable=True).to(self.device) if cfg.use_diffjpeg else None
        
        # 初始化残差网络和它的独立优化器
        self.residual_net = JPEGResidualNet(in_channels=3, mid_channels=32).to(self.device)
        self.residual_optimizer = torch.optim.Adam(
            self.residual_net.parameters(),
            lr=1e-3,
            weight_decay=1e-6
        )
        
        self.jpeg_quality_cache = {}
        self.jpeg_quality_tables = self._build_jpeg_quality_tables()
        self.qk_buffer = deque(maxlen=cfg.qk_buffer_size)
        self.qk_ema = None
        self.qk_range = (cfg.view_quality_min, cfg.view_quality_max)
        self.dct_gate_ema = None
        self.last_dct_gate_stats: Dict[str, float] = {}
        self.last_dct_diag_stats: Dict[str, float] = {}

        # Viewer
        if not self.cfg.disable_viewer:
            self.server = viser.ViserServer(port=cfg.port, verbose=False)
            self.viewer = nerfview.Viewer(
                server=self.server,
                render_fn=self._viewer_render_fn,
                mode="training",
            )

        # Running stats for prunning & growing.
        n_gauss = len(self.splats["means3d"])
        self.running_stats = {
            "grad2d": torch.zeros(n_gauss, device=self.device),  # norm of the gradient
            "count": torch.zeros(n_gauss, device=self.device, dtype=torch.int),
        }

    def rasterize_splats(
        self,
        camtoworlds: Tensor,
        Ks: Tensor,
        width: int,
        height: int,
        **kwargs,
    ) -> Tuple[Tensor, Tensor, Dict]:
        # 以下这下都是可以学习的parameters
        means = self.splats["means3d"]  # [N, 3]
        # quats = F.normalize(self.splats["quats"], dim=-1)  # [N, 4]
        # rasterization does normalization internally
        quats = self.splats["quats"]  # [N, 4]
        scales = torch.exp(self.splats["scales"])  # [N, 3]
        opacities = torch.sigmoid(self.splats["opacities"])  # [N,], sigmoid function

        image_ids = kwargs.pop("image_ids", None)
        if self.cfg.app_opt:
            colors = self.app_module(
                features=self.splats["features"],
                embed_ids=image_ids,
                dirs=means[None, :, :] - camtoworlds[:, None, :3, 3],
                sh_degree=kwargs.pop("sh_degree", self.cfg.sh_degree),
            )
            colors = colors + self.splats["colors"]
            colors = torch.sigmoid(colors)
        else:
            colors = torch.cat([self.splats["sh0"], self.splats["shN"]], 1)  # [N, K, 3]
        
        rasterize_mode = "antialiased" if self.cfg.antialiased else "classic"
        viewmats = torch.linalg.inv(camtoworlds)

        render_colors, render_alphas, info = rasterization(     
            means=means,
            quats=quats,
            scales=scales,
            opacities=opacities,    
            colors=colors,
            viewmats=viewmats,  # [C, 4, 4]
            Ks=Ks,  # [C, 3, 3]
            width=width,
            height=height,
            packed=self.cfg.packed,
            absgrad=self.cfg.absgrad,
            sparse_grad=self.cfg.sparse_grad,
            rasterize_mode=rasterize_mode,
            **kwargs,
        )
        
        return render_colors, render_alphas, info   # return colors and alphas

    def _build_jpeg_quality_tables(self) -> List[Tuple[int, np.ndarray, np.ndarray]]:
        tables = []
        for q in range(1, 101):
            y = _jpeg_table_for_quality(JPEG_BASE_LUMA, q)
            c = _jpeg_table_for_quality(JPEG_BASE_CHROMA, q)
            tables.append((q, y.reshape(-1), c.reshape(-1)))
        return tables

    def _get_jpeg_quality_from_path(self, image_path: str) -> Optional[int]:
        if image_path in self.jpeg_quality_cache:
            return self.jpeg_quality_cache[image_path]
        quality = None
        try:
            with Image.open(image_path) as img:
                qtables = getattr(img, "quantization", None)
            if qtables:
                y_q = qtables.get(0)
                c_q = qtables.get(1) if 1 in qtables else None
                quality = _estimate_quality_from_qtables(y_q, c_q, self.jpeg_quality_tables)
        except Exception:
            quality = None
        self.jpeg_quality_cache[image_path] = quality
        return quality

    def _update_quality_stats(self, q_values: List[float], step: int) -> None:
        if not q_values:
            return
        self.qk_buffer.extend(q_values)
        mean_q = float(np.mean(q_values))
        if self.qk_ema is None:
            self.qk_ema = mean_q
        else:
            self.qk_ema = (1.0 - self.cfg.qk_ema_alpha) * self.qk_ema + self.cfg.qk_ema_alpha * mean_q
        if step % max(1, self.cfg.qk_update_every) != 0:
            return
        if len(self.qk_buffer) == 0:
            return
        q_tensor = torch.tensor(list(self.qk_buffer), dtype=torch.float32)
        q_low = float(torch.quantile(q_tensor, self.cfg.qk_quantile_low).item())
        q_high = float(torch.quantile(q_tensor, self.cfg.qk_quantile_high).item())
        if q_high - q_low < self.cfg.qk_min_range:
            q_low = float(self.qk_ema - self.cfg.qk_min_range)
            q_high = float(self.qk_ema + self.cfg.qk_min_range)
        self.qk_range = (q_low, q_high)


    def _quality_interval_radius_for_quality(self, q0: int) -> int:
        """Return the interval radius for a nominal JPEG quality.

        Stage 1.3 uses a dynamic radius: low-quality images are more uncertain,
        high-quality images are more reliable.  When disabled, this reduces to
        the fixed `quality_interval_radius` used in the initial interval test.
        """
        cfg = self.cfg
        if not cfg.quality_interval_dynamic_radius:
            return max(0, int(cfg.quality_interval_radius))
        if q0 < float(cfg.quality_interval_low_q):
            return max(0, int(cfg.quality_interval_low_radius))
        if q0 >= float(cfg.quality_interval_high_q):
            return max(0, int(cfg.quality_interval_high_radius))
        return max(0, int(cfg.quality_interval_mid_radius))

    def _quality_interval_candidates(self, jpeg_quality) -> List[int]:
        """Return plausible JPEG quality candidates around nominal q.

        Stage 1 implements the lightest blind-relaxed approximation: instead of
        treating the estimated JPEG quality as an exact scalar, we use a small
        interval centered at the nominal estimate.  Later stages can replace this
        quality-centered interval by full compression states 
        (Q, offset, subsampling, rounding temperature, confidence).
        """
        cfg = self.cfg
        q0 = _clamp_quality_value(
            _quality_to_float(jpeg_quality),
            int(cfg.quality_interval_min),
            int(cfg.quality_interval_max),
        )
        if not cfg.use_quality_interval:
            return [q0]
        radius = self._quality_interval_radius_for_quality(q0)
        q_low = _clamp_quality_value(q0 - radius, int(cfg.quality_interval_min), int(cfg.quality_interval_max))
        q_high = _clamp_quality_value(q0 + radius, int(cfg.quality_interval_min), int(cfg.quality_interval_max))
        # Keep order stable: low, nominal, high, while removing duplicates.
        candidates = []
        for q in (q_low, q0, q_high):
            if q not in candidates:
                candidates.append(q)
        return candidates

    def _topk_worst_interval_loss(self, stacked_losses: Tensor) -> Tensor:
        """Mean of the top-k largest candidate losses.

        This is the Stage-1 adversarial component.  It is intentionally weak when
        used through `blend_topk`: the nominal single-quality loss remains the
        dominant term while the top-k worst candidates add robustness.
        """
        k = max(1, min(int(self.cfg.quality_interval_topk), int(stacked_losses.numel())))
        return torch.topk(stacked_losses, k=k, largest=True).values.mean()

    def _diffjpeg_with_quality_interval(self, degraded_pre: Tensor, jpeg_quality) -> Tuple[Tensor, List[int]]:
        """Apply DiffJPEG with either one quality or an interval of qualities.

        This returns an image tensor in NCHW format.  When interval mode is used,
        the returned observation image is the mean over candidate compression
        states.  Loss-specific robust aggregation is implemented separately in
        `_jpeg_interval_observation_loss`.
        """
        if self.diffjpeg is None:
            raise ValueError("DiffJPEG is required for quality-interval observation.")
        candidates = self._quality_interval_candidates(jpeg_quality)
        mode = str(self.cfg.quality_interval_mode).lower()
        if (not self.cfg.use_quality_interval) or mode == "center" or len(candidates) == 1:
            q0 = candidates[len(candidates) // 2]
            return self.diffjpeg(degraded_pre.clamp(0.0, 1.0), quality=int(q0)), [int(q0)]
        imgs = [self.diffjpeg(degraded_pre.clamp(0.0, 1.0), quality=int(q)) for q in candidates]
        return torch.stack(imgs, dim=0).mean(dim=0), candidates

    def _jpeg_interval_observation_loss(
        self,
        degraded_pre: Tensor,
        target_nhwc: Tensor,
        jpeg_quality,
    ) -> Tuple[Tensor, List[int], Dict[str, float], Tensor]:
        """Observation loss over a plausible JPEG quality interval.

        Stage 1.1 logs all candidate losses.  Stage 1.2 supports weak top-k
        adversarial aggregation.  Stage 1.3 optionally uses dynamic quality
        radii.  The default `blend_mean` remains close to the original scalar-q
        behavior, while `blend_topk` is the recommended weak adversarial version.
        """
        if self.diffjpeg is None:
            raise ValueError("DiffJPEG is required for JPEG observation loss.")
        cfg = self.cfg
        candidates = self._quality_interval_candidates(jpeg_quality)
        target_nchw = target_nhwc.permute(0, 3, 1, 2)
        losses = []
        observed_images = []
        for q in candidates:
            observed = self.diffjpeg(degraded_pre.clamp(0.0, 1.0), quality=int(q)).clamp(0.0, 1.0)
            observed_images.append(observed)
            observed_nhwc = observed.permute(0, 2, 3, 1)
            jpeg_l1loss = F.l1_loss(observed_nhwc, target_nhwc)
            jpeg_ssimloss = 1.0 - self.ssim(target_nchw, observed)
            losses.append(jpeg_l1loss * (1.0 - cfg.ssim_lambda) + jpeg_ssimloss * cfg.ssim_lambda)

        stacked = torch.stack(losses)
        mode = str(cfg.quality_interval_mode).lower()
        nominal_idx = len(candidates) // 2
        nominal_loss = stacked[nominal_idx]
        mean_loss = stacked.mean()
        topk_loss = self._topk_worst_interval_loss(stacked)
        worst_loss = stacked.max()
        w = max(0.0, min(1.0, float(cfg.quality_interval_weight)))

        if (not cfg.use_quality_interval) or mode == "center" or len(candidates) == 1:
            final_loss = nominal_loss
        elif mode in ("mean", "image_mean"):
            final_loss = mean_loss
        elif mode in ("worst", "topk"):
            final_loss = topk_loss
        elif mode in ("blend_worst", "blend_topk", "blend_adv", "adv"):
            final_loss = (1.0 - w) * nominal_loss + w * topk_loss
        elif mode == "blend_mean":
            final_loss = (1.0 - w) * nominal_loss + w * mean_loss
        else:
            raise ValueError(
                f"Unknown quality_interval_mode={cfg.quality_interval_mode}. "
                "Use center, mean, worst/topk, blend_mean, or blend_topk."
            )

        # Detached logging info.  The `loss_q*` keys preserve the candidate order
        # [low, nominal, high], enabling stage-1 verification without parsing logs.
        info: Dict[str, float] = {
            "nominal": float(nominal_loss.detach().item()),
            "mean": float(mean_loss.detach().item()),
            "topk": float(topk_loss.detach().item()),
            "worst": float(worst_loss.detach().item()),
            "final": float(final_loss.detach().item()),
            "radius": float(self._quality_interval_radius_for_quality(int(candidates[nominal_idx]))),
            "topk_k": float(max(1, min(int(cfg.quality_interval_topk), int(stacked.numel())))),
        }
        for idx, (q, loss_q) in enumerate(zip(candidates, losses)):
            info[f"q{idx}"] = float(q)
            info[f"loss{idx}"] = float(loss_q.detach().item())
        # Reuse the nominal codec observation for DCT supervision. Returning it
        # avoids a second DiffJPEG pass and keeps the DCT pair in one domain:
        # simulated compressed render versus observed compressed input.
        nominal_observation_nhwc = observed_images[nominal_idx].permute(0, 2, 3, 1)
        return final_loss, candidates, info, nominal_observation_nhwc

    @torch.no_grad()
    def _compute_dct_diagnostics(
        self,
        render_nhwc: Tensor,
        target_nhwc: Tensor,
        jpeg_quality,
    ) -> Dict[str, float]:
        """Compute Stage-2 DCT-domain diagnostics without affecting gradients.

        These statistics verify the paper's JPEG-native block-DCT hypothesis while
        keeping the current high-metric training objective unchanged.  They are
        deliberately diagnostic-only: no value returned here is added to the loss.
        """
        cfg = self.cfg
        # Strict no-op diagnostics: detach first, then optionally move to CPU so
        # diagnostic DCT statistics cannot change autograd graphs or CUDA memory pressure.
        render_in = render_nhwc.detach().float()
        target_in = target_nhwc.detach().float()
        if bool(getattr(cfg, "dct_diag_on_cpu", True)):
            render_in = render_in.cpu()
            target_in = target_in.cpu()
        try:
            render_dct = _block_dct_luma(render_in, block=int(cfg.dct_diag_block))
            target_dct = _block_dct_luma(target_in, block=int(cfg.dct_diag_block))
        except Exception as exc:
            return {"dct_diag_error": 1.0}

        if render_dct.numel() == 0 or target_dct.numel() == 0:
            return {"dct_diag_error": 1.0}

        device = render_dct.device
        dtype = render_dct.dtype
        u = torch.arange(8, device=device, dtype=dtype).view(8, 1)
        v = torch.arange(8, device=device, dtype=dtype).view(1, 8)
        freq = u + v
        low_mask = (freq <= float(cfg.dct_diag_low_band)).to(dtype)
        ref_mask = (freq <= float(cfg.dct_diag_ref_band)).to(dtype)
        high_mask = (freq >= float(cfg.dct_diag_high_band)).to(dtype)

        candidates = self._quality_interval_candidates(jpeg_quality)
        if (not cfg.dct_diag_use_interval_candidates) or len(candidates) == 0:
            candidates = [_clamp_quality_value(_quality_to_float(jpeg_quality), int(cfg.quality_interval_min), int(cfg.quality_interval_max))]

        per_q_stats: List[Dict[str, Tensor]] = []
        abs_diff = (render_dct - target_dct).abs() / max(1e-6, float(cfg.dct_diag_coeff_scale))

        for q in candidates:
            q_np = _jpeg_table_for_quality(JPEG_BASE_LUMA, int(q))
            q_table = torch.tensor(q_np, device=device, dtype=dtype)
            k_tilde = torch.round(target_dct / q_table)
            q_violation = torch.relu((render_dct / q_table - k_tilde).abs() - 0.5)
            reliability = torch.exp(-float(cfg.dct_diag_reliability_beta) * (q_table - 1.0) / 254.0) * torch.exp(
                -float(cfg.dct_diag_reliability_eta) * freq / 14.0
            )
            rel_ref = reliability * ref_mask
            per_q_stats.append(
                {
                    "bin_violation_mean": q_violation.mean(),
                    "bin_violation_rate": (q_violation > 0).to(dtype).mean(),
                    "low_bin_violation": _mask_mean(q_violation, low_mask),
                    "high_bin_violation": _mask_mean(q_violation, high_mask),
                    "dct_reliability_mean": reliability.mean(),
                    "dct_reliability_low": (reliability * low_mask).sum() / low_mask.sum().clamp_min(1e-8),
                    "dct_reliability_high": (reliability * high_mask).sum() / high_mask.sum().clamp_min(1e-8),
                    "dct_ref_error": _mask_mean(abs_diff, rel_ref),
                    "dct_low_error": _mask_mean(abs_diff, low_mask),
                    "dct_high_error": _mask_mean(abs_diff, high_mask),
                }
            )

        out: Dict[str, float] = {}
        keys = per_q_stats[0].keys()
        for key in keys:
            val = torch.stack([d[key] for d in per_q_stats]).mean()
            out[key] = float(val.detach().item())
        out["dct_num_candidates"] = float(len(candidates))
        out["dct_q_low"] = float(min(candidates))
        out["dct_q_high"] = float(max(candidates))
        return out

    def _dct_lowband_anchor_loss(
        self,
        render_nhwc: Tensor,
        target_nhwc: Tensor,
    ) -> Dict[str, Tensor]:
        """Differentiable late low-band DCT anchor used in Stage-3.1.

        This loss only compares low-band luminance block-DCT coefficients between
        the simulated codec-domain render and the compressed observation. It does
        not use relaxed bin feasibility yet; bin violation remains a post-hoc
        diagnostic until Stage-3 proves stable.
        """
        cfg = self.cfg
        render_in = render_nhwc.clamp(0.0, 1.0)
        target_in = target_nhwc.detach().clamp(0.0, 1.0)

        render_dct = _block_dct_luma(render_in, block=8)
        target_dct = _block_dct_luma(target_in, block=8)

        if render_dct.numel() == 0 or target_dct.numel() == 0:
            zero = render_nhwc.sum() * 0.0
            return {
                "loss": zero,
                "coef": zero.detach(),
                "cos": zero.detach(),
                "weight": torch.tensor(0.0, device=render_nhwc.device),
            }

        dtype = render_dct.dtype
        device = render_dct.device
        u = torch.arange(8, device=device, dtype=dtype).view(8, 1)
        v = torch.arange(8, device=device, dtype=dtype).view(1, 8)
        low_mask = ((u + v) <= float(cfg.dct_lowband_band)).to(dtype)

        diff = (render_dct - target_dct) / max(1e-6, float(cfg.dct_lowband_coeff_scale))
        charb = torch.sqrt(diff.pow(2) + float(cfg.dct_lowband_charb_eps) ** 2)
        coef = _mask_mean(charb, low_mask)

        if float(cfg.dct_lowband_cos_weight) > 0.0:
            rd = (render_dct / max(1e-6, float(cfg.dct_lowband_coeff_scale))) * low_mask
            td = (target_dct / max(1e-6, float(cfg.dct_lowband_coeff_scale))) * low_mask
            rd_flat = rd.reshape(rd.shape[0], -1)
            td_flat = td.reshape(td.shape[0], -1)
            cos = 1.0 - F.cosine_similarity(rd_flat, td_flat, dim=-1, eps=1e-6).mean()
        else:
            cos = coef.detach() * 0.0

        loss = coef + float(cfg.dct_lowband_cos_weight) * cos
        loss = torch.clamp(loss, max=float(cfg.dct_lowband_loss_clip))
        return {
            "loss": loss,
            "coef": coef.detach(),
            "cos": cos.detach(),
            "weight": torch.tensor(float(cfg.dct_lowband_weight), device=device, dtype=dtype),
        }

    def _scheduled_dct_lowband_weight(self, step: int) -> float:
        """Linear ramp for the Stage-3.1 low-band anchor."""
        cfg = self.cfg
        if not bool(getattr(cfg, "use_dct_lowband_loss", False)):
            return 0.0
        start = int(getattr(cfg, "dct_lowband_start_step", 7000))
        full = int(getattr(cfg, "dct_lowband_full_step", 9500))
        base = float(getattr(cfg, "dct_lowband_weight", 0.0))
        if step < start or base <= 0.0:
            return 0.0
        if full <= start:
            return base
        ratio = min(1.0, max(0.0, float(step - start) / float(full - start)))
        return base * ratio

    def _dct_reliable_reference_loss(
        self,
        render_nhwc: Tensor,
        target_nhwc: Tensor,
        jpeg_quality,
    ) -> Dict[str, Tensor]:
        """Stage-3.2 reliable low/mid-frequency DCT reference loss.

        This term is weaker and later than the low-band anchor. It compares
        simulated-compressed and observed luminance block-DCT coefficients in reliable
        low/mid-frequency positions, where reliability is induced by the JPEG
        qtable and frequency index.  It deliberately does not use relaxed bin
        feasibility as a loss yet; bin violation remains post-hoc diagnostic.
        """
        cfg = self.cfg
        render_in = render_nhwc.clamp(0.0, 1.0)
        target_in = target_nhwc.detach().clamp(0.0, 1.0)
        render_dct = _block_dct_luma(render_in, block=8)
        target_dct = _block_dct_luma(target_in, block=8)
        if render_dct.numel() == 0 or target_dct.numel() == 0:
            zero = render_nhwc.sum() * 0.0
            return {
                "loss": zero,
                "coef": zero.detach(),
                "mask_mean": zero.detach(),
                "weight": torch.tensor(0.0, device=render_nhwc.device),
            }

        dtype = render_dct.dtype
        device = render_dct.device
        u = torch.arange(8, device=device, dtype=dtype).view(8, 1)
        v = torch.arange(8, device=device, dtype=dtype).view(1, 8)
        freq = u + v
        # Keep the reliable-reference band disjoint from the fixed low-band
        # anchor so the same coefficients are not supervised twice.
        ref_band = (
            (freq > float(cfg.dct_lowband_band))
            & (freq <= float(cfg.dct_ref_band))
        ).to(dtype)

        candidates = self._quality_interval_candidates(jpeg_quality)
        if (not bool(getattr(cfg, "dct_ref_use_interval_candidates", True))) or len(candidates) == 0:
            candidates = [_clamp_quality_value(_quality_to_float(jpeg_quality), int(cfg.quality_interval_min), int(cfg.quality_interval_max))]

        reliability_acc = torch.zeros((8, 8), device=device, dtype=dtype)
        for q in candidates:
            q_np = _jpeg_table_for_quality(JPEG_BASE_LUMA, int(q))
            q_table = torch.tensor(q_np, device=device, dtype=dtype)
            reliability = torch.exp(-float(cfg.dct_ref_reliability_beta) * (q_table - 1.0) / 254.0) * torch.exp(
                -float(cfg.dct_ref_reliability_eta) * freq / 14.0
            )
            reliability_acc = reliability_acc + reliability
        reliability_mean = reliability_acc / max(1, len(candidates))
        ref_mask = reliability_mean * ref_band

        diff = (render_dct - target_dct) / max(1e-6, float(cfg.dct_ref_coeff_scale))
        charb = torch.sqrt(diff.pow(2) + float(cfg.dct_ref_charb_eps) ** 2)
        coef = _mask_mean(charb, ref_mask)
        loss = torch.clamp(coef, max=float(cfg.dct_ref_loss_clip))
        mask_mean = ref_mask.mean().detach()
        return {
            "loss": loss,
            "coef": coef.detach(),
            "mask_mean": mask_mean,
            "weight": torch.tensor(float(cfg.dct_ref_weight), device=device, dtype=dtype),
        }

    def _scheduled_dct_ref_weight(self, step: int) -> float:
        """Linear ramp for the Stage-3.2 reliable DCT reference."""
        cfg = self.cfg
        if not bool(getattr(cfg, "use_dct_ref_loss", False)):
            return 0.0
        start = int(getattr(cfg, "dct_ref_start_step", 7500))
        full = int(getattr(cfg, "dct_ref_full_step", 9500))
        base = float(getattr(cfg, "dct_ref_weight", 0.0))
        if step < start or base <= 0.0:
            return 0.0
        if full <= start:
            return base
        ratio = min(1.0, max(0.0, float(step - start) / float(full - start)))
        return base * ratio


    def _scheduled_dct_gate_factor(self, step: int) -> float:
        """Linear ramp for the Stage-3.3 adaptive gate itself."""
        cfg = self.cfg
        if not bool(getattr(cfg, "use_dct_adaptive_gate", False)):
            return 1.0
        start = int(getattr(cfg, "dct_gate_start_step", 7000))
        full = int(getattr(cfg, "dct_gate_full_step", 9000))
        if step < start:
            return 0.0
        if full <= start:
            return 1.0
        return min(1.0, max(0.0, float(step - start) / float(full - start)))

    @torch.no_grad()
    def _dct_adaptive_gate_value(
        self,
        render_nhwc: Tensor,
        target_nhwc: Tensor,
        jpeg_quality,
        step: int,
    ) -> Dict[str, float]:
        """Detached gate from relaxed-bin violation for Stage-3.3."""
        cfg = self.cfg
        if not bool(getattr(cfg, "use_dct_adaptive_gate", False)):
            return {"gate": 1.0, "gate_raw": 1.0, "gate_factor": 1.0, "bin_violation_mean": 0.0, "bin_violation_rate": 0.0, "dct_reliability_mean": 0.0}
        gate_factor = self._scheduled_dct_gate_factor(step)
        if gate_factor <= 0.0:
            return {"gate": 0.0, "gate_raw": 0.0, "gate_factor": 0.0, "bin_violation_mean": 0.0, "bin_violation_rate": 0.0, "dct_reliability_mean": 0.0}
        render_in = render_nhwc.detach().clamp(0.0, 1.0)
        target_in = target_nhwc.detach().clamp(0.0, 1.0)
        try:
            render_dct = _block_dct_luma(render_in, block=8)
            target_dct = _block_dct_luma(target_in, block=8)
        except Exception:
            return {"gate": 0.0, "gate_raw": 0.0, "gate_factor": gate_factor, "bin_violation_mean": 0.0, "bin_violation_rate": 0.0, "dct_reliability_mean": 0.0}
        if render_dct.numel() == 0 or target_dct.numel() == 0:
            return {"gate": 0.0, "gate_raw": 0.0, "gate_factor": gate_factor, "bin_violation_mean": 0.0, "bin_violation_rate": 0.0, "dct_reliability_mean": 0.0}
        device, dtype = render_dct.device, render_dct.dtype
        u = torch.arange(8, device=device, dtype=dtype).view(8, 1)
        v = torch.arange(8, device=device, dtype=dtype).view(1, 8)
        freq = u + v
        candidates = self._quality_interval_candidates(jpeg_quality)
        if (not bool(getattr(cfg, "dct_gate_use_interval_candidates", True))) or len(candidates) == 0:
            candidates = [_clamp_quality_value(_quality_to_float(jpeg_quality), int(cfg.quality_interval_min), int(cfg.quality_interval_max))]
        violations, rates, reliabilities = [], [], []
        for q in candidates:
            q_np = _jpeg_table_for_quality(JPEG_BASE_LUMA, int(q))
            q_table = torch.tensor(q_np, device=device, dtype=dtype).clamp_min(1.0)
            k_tilde = torch.round(target_dct / q_table)
            q_violation = torch.relu((render_dct / q_table - k_tilde).abs() - 0.5)
            violations.append(q_violation.mean())
            rates.append((q_violation > 0).to(dtype).mean())
            reliability = torch.exp(-float(cfg.dct_gate_reliability_beta) * (q_table - 1.0) / 254.0) * torch.exp(
                -float(cfg.dct_gate_reliability_eta) * freq / 14.0
            )
            reliabilities.append(reliability.mean())
        v_mean = torch.stack(violations).mean()
        v_rate = torch.stack(rates).mean()
        r_mean = torch.stack(reliabilities).mean()
        low = float(getattr(cfg, "dct_gate_low", 0.08))
        high = float(getattr(cfg, "dct_gate_high", 0.20))
        raw = (float(v_mean.detach().item()) - low) / max(1e-6, high - low)
        raw = max(0.0, min(1.0, raw))
        if bool(getattr(cfg, "dct_gate_use_ema", True)):
            alpha = float(getattr(cfg, "dct_gate_ema_alpha", 0.25))
            if self.dct_gate_ema is None:
                self.dct_gate_ema = raw
            else:
                self.dct_gate_ema = (1.0 - alpha) * float(self.dct_gate_ema) + alpha * raw
            raw_used = float(self.dct_gate_ema)
        else:
            raw_used = raw
        gate = raw_used * gate_factor
        gate = max(float(getattr(cfg, "dct_gate_min", 0.0)), min(float(getattr(cfg, "dct_gate_max", 1.0)), gate))
        return {
            "gate": float(gate),
            "gate_raw": float(raw),
            "gate_ema": float(self.dct_gate_ema if self.dct_gate_ema is not None else raw),
            "gate_factor": float(gate_factor),
            "bin_violation_mean": float(v_mean.detach().item()),
            "bin_violation_rate": float(v_rate.detach().item()),
            "dct_reliability_mean": float(r_mean.detach().item()),
        }

    def train(self):
        cfg = self.cfg
        device = self.device

        # curve = self.splats["curve"]    # [dims]

        # Dump cfg.
        with open(f"{cfg.result_dir}/cfg.json", "w") as f:
            json.dump(vars(cfg), f)

        max_steps = cfg.max_steps
        init_step = 0

        scheulers = [
            # means3d has a learning rate schedule, that end at 0.01 of the initial value
            torch.optim.lr_scheduler.ExponentialLR(
                self.optimizers[0], gamma=0.01 ** (1.0 / max_steps)
            ),
            # 残差网络的学习率调度器
            torch.optim.lr_scheduler.ExponentialLR(
                self.residual_optimizer, gamma=0.01 ** (1.0 / max_steps)
            ),
        ]
        if cfg.pose_opt:
            # pose optimization has a learning rate schedule
            scheulers.append(
                torch.optim.lr_scheduler.ExponentialLR(
                    self.pose_optimizers[0], gamma=0.01 ** (1.0 / max_steps)
                )
            )

        trainloader = torch.utils.data.DataLoader(
            self.trainset,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=4,
            persistent_workers=True,
            pin_memory=True,
        )
        #print('000 the length of iters', len(trainloader_iter))
        trainloader_iter = iter(trainloader)
        #print('111 the length of iters', len(trainloader_iter))

        # Training loop.
        global_tic = time.time()
        pbar = tqdm.tqdm(range(init_step, max_steps))
        for step in pbar:
            self._current_step = int(step)
            if not cfg.disable_viewer:
                while self.viewer.state.status == "paused":
                    time.sleep(0.01)
                self.viewer.lock.acquire()
                tic = time.time()

            try:
                data = next(trainloader_iter)
            except StopIteration:
                trainloader_iter = iter(trainloader)
                data = next(trainloader_iter)

            camtoworlds = camtoworlds_gt = data["camtoworld"].to(device)  # [1, 4, 4]
            Ks = data["K"].to(device)  # [1, 3, 3]
            pixels = data["image"].to(device) / 255.0  # [1, H, W, 3]
            enh_pixels = None
            if "image_enh" in data:
                enh_pixels = data["image_enh"].to(device) / 255.0
            if enh_pixels is not None and enh_pixels.shape[1:3] != pixels.shape[1:3]:
                enh_nchw = enh_pixels.permute(0, 3, 1, 2)
                enh_nchw = F.interpolate(
                    enh_nchw,
                    size=pixels.shape[1:3],
                    mode="bilinear",
                    align_corners=False,
                )
                enh_pixels = enh_nchw.permute(0, 2, 3, 1)
            num_train_rays_per_step = (
                pixels.shape[0] * pixels.shape[1] * pixels.shape[2]
            )
            image_ids = data["image_id"].to(device)
            #print('the image ids is', image_ids)
            height, width = pixels.shape[1:3]

            if cfg.pose_noise:
                camtoworlds = self.pose_perturb(camtoworlds, image_ids)

            if cfg.pose_opt:
                camtoworlds = self.pose_adjust(camtoworlds, image_ids)

            # sh schedule
            sh_degree_to_use = min(step // cfg.sh_degree_interval, cfg.sh_degree)

            renders, alphas, info = self.rasterize_splats(
                camtoworlds=camtoworlds,
                Ks=Ks,
                width=width,
                height=height,
                sh_degree=sh_degree_to_use,
                near_plane=cfg.near_plane,
                far_plane=cfg.far_plane,
                image_ids=image_ids,
                render_mode="RGB",
            )
            if renders.shape[-1] == 4:
                colors_enh, depths_enh = renders[..., 0:3], renders[..., 3:4]
            else:
                colors_enh, depths_enh = renders, None

            jpeg_quality = cfg.jpeg_quality
            if cfg.use_jpeg_table_quality:
                qualities = []
                for i in range(image_ids.shape[0]):
                    train_idx = int(image_ids[i].item())
                    parser_idx = self.trainset.indices[train_idx]
                    image_path = self.parser.image_paths[parser_idx]
                    q = self._get_jpeg_quality_from_path(image_path)
                    if q is None:
                        q = cfg.jpeg_quality
                    qualities.append(q)
                if len(qualities) == 1:
                    jpeg_quality = qualities[0]
                else:
                    jpeg_quality = torch.tensor(qualities, device=device, dtype=pixels.dtype)
            if cfg.use_dynamic_quality_bins:
                if isinstance(jpeg_quality, torch.Tensor):
                    q_vals = [float(x) for x in jpeg_quality.detach().cpu().view(-1).tolist()]
                else:
                    q_vals = [float(jpeg_quality)]
                self._update_quality_stats(q_vals, step)

            quality_interval_used = [int(round(_quality_to_float(jpeg_quality)))]
            quality_interval_info: Dict[str, float] = {}
            colors_low = colors_enh
            dct_codec_render = None
            artifact_residual = None # 用于记录残差，方便后续使用
            
            if cfg.use_dual_render:
                if self.diffjpeg is None:
                    raise ValueError("use_dual_render requires use_diffjpeg")
                
                # 1. 转换维度给CNN:
                clean_nchw = colors_enh.permute(0, 3, 1, 2)
                
                # 2. CNN预测高频伪影残差
                artifact_residual = self.residual_net(clean_nchw)
                
                # 3. 物理前向闭环：将 纯净图 + 伪影残差，一起送入 DiffJPEG
                degraded_pre = clean_nchw + artifact_residual
                colors_low, quality_interval_used = self._diffjpeg_with_quality_interval(degraded_pre, jpeg_quality)
                
                # 4. 转回 供后续 Loss 计算
                colors_low = colors_low.permute(0, 2, 3, 1)
                dct_codec_render = colors_low

            if cfg.random_bkgd:
                bkgd = torch.rand(1, 3, device=device)
                colors_enh = colors_enh + bkgd * (1.0 - alphas)
                colors_low = colors_low + bkgd * (1.0 - alphas)
                if cfg.use_dual_render:
                    dct_codec_render = colors_low

            info["means2d"].retain_grad()  # used for running stats
            # print('color shape', colors.shape)
            # print('pixels shape', pixels.shape) 
            # colors: predict result, pixels: GT

            l1loss = F.l1_loss(colors_low, pixels)
            ssimloss = 1.0 - self.ssim(
                pixels.permute(0, 3, 1, 2), colors_low.permute(0, 3, 1, 2)
            )
            base_loss = l1loss * (1.0 - cfg.ssim_lambda) + ssimloss * cfg.ssim_lambda
            loss = base_loss * cfg.dual_low_weight
            jpeg_loss = None
            enh_loss = None
            freq_loss = None
            block_loss = None
            enh_cycle_loss = None
            view_weight = None
            frame_confidence = None
            opa_reg = None
            scale_reg = None
            if not cfg.use_dual_render and self.diffjpeg is not None:
                # 1. 转换维度给CNN:
                clean_nchw = colors_enh.permute(0, 3, 1, 2)
                
                # 2. CNN预测高频伪影残差
                artifact_residual = self.residual_net(clean_nchw)
                
                # 3. 物理前向闭环：将 纯净图 + 伪影残差，一起送入 DiffJPEG。
                #    If enabled, use a quality interval around the estimated q instead of
                #    a single exact compression factor.
                degraded_pre = clean_nchw + artifact_residual
                (
                    jpeg_loss,
                    quality_interval_used,
                    quality_interval_info,
                    dct_codec_render,
                ) = self._jpeg_interval_observation_loss(degraded_pre, pixels, jpeg_quality)
                if cfg.jpeg_mix_ratio is None:
                    loss = loss + cfg.jpeg_lambda * jpeg_loss
                else:
                    mix_ratio = max(0.0, min(1.0, cfg.jpeg_mix_ratio))
                    loss = base_loss * (1.0 - mix_ratio) + jpeg_loss * mix_ratio
            if cfg.use_enh_loss:
                enh_target = pixels
                if cfg.use_enh_supervision and enh_pixels is not None:
                    enh_target = enh_pixels
                enh_l1 = F.l1_loss(colors_enh, enh_target)
                enh_ssim = 1.0 - self.ssim(
                    enh_target.permute(0, 3, 1, 2), colors_enh.permute(0, 3, 1, 2)
                )
                enh_loss = enh_l1 * (1.0 - cfg.ssim_lambda) + enh_ssim * cfg.ssim_lambda
                loss = loss + cfg.enh_loss_weight * enh_loss
            if cfg.use_freq_loss:
                freq_loss = _frequency_loss(colors_enh, cfg.freq_loss_cutoff, cfg.freq_loss_power)
                loss = loss + cfg.freq_loss_weight * freq_loss
            if cfg.use_block_loss:
                block_loss = _block_artifact_loss(colors_enh, cfg.block_size, 1.0)
                loss = loss + cfg.block_loss_weight * block_loss
            if cfg.use_enh_cycle:
                if self.diffjpeg is None:
                    raise ValueError("use_enh_cycle requires use_diffjpeg")
                # 1. 转换维度给CNN:
                clean_nchw = colors_enh.permute(0, 3, 1, 2)
                
                # 2. CNN预测高频伪影残差
                artifact_residual = self.residual_net(clean_nchw)
                
                # 3. 物理前向闭环：将 纯净图 + 伪影残差，一起送入 DiffJPEG
                degraded_pre = clean_nchw + artifact_residual
                enh_cycle, _ = self._diffjpeg_with_quality_interval(degraded_pre, jpeg_quality)
                enh_cycle = enh_cycle.permute(0, 2, 3, 1)
                enh_cycle_loss = F.l1_loss(enh_cycle, colors_low)
                loss = loss + cfg.enh_cycle_weight * enh_cycle_loss
            if cfg.use_view_weighting:
                q_low, q_high = self.qk_range
                if isinstance(jpeg_quality, torch.Tensor):
                    q_norm = (jpeg_quality - q_low) / max(1e-6, (q_high - q_low))
                    q_norm = q_norm.clamp(0.0, 1.0)
                    q_val = float(jpeg_quality.mean().item())
                    frame_confidence = float(q_norm.mean().item())
                else:
                    q_val = float(jpeg_quality)
                    frame_confidence = max(
                        0.0,
                        min(1.0, (q_val - q_low) / max(1e-6, (q_high - q_low))),
                    )
                if q_val <= q_low:
                    view_weight = cfg.low_loss_weight
                elif q_val >= q_high:
                    view_weight = cfg.high_loss_weight
                else:
                    view_weight = cfg.mid_loss_weight
                loss = loss * view_weight
            if cfg.use_view_regularization:
                q_low, q_high = self.qk_range
                if isinstance(jpeg_quality, torch.Tensor):
                    q_val = float(jpeg_quality.mean().item())
                else:
                    q_val = float(jpeg_quality)
                if q_val <= q_low:
                    opa_mult = cfg.low_opa_mult
                    scale_mult = cfg.low_scale_mult
                elif q_val >= q_high:
                    opa_mult = cfg.high_opa_mult
                    scale_mult = cfg.high_scale_mult
                else:
                    opa_mult = cfg.mid_opa_mult
                    scale_mult = cfg.mid_scale_mult
                opacities = torch.sigmoid(self.splats["opacities"])
                scales = torch.exp(self.splats["scales"])
                opa_reg = (1.0 - opacities).pow(2).mean() * opa_mult
                scale_reg = scales.pow(2).mean() * scale_mult
                loss = loss + cfg.view_opa_weight * opa_reg + cfg.view_scale_weight * scale_reg

            # --------------------------------------------------------------
            # Stage 3.1: late ultra-weak DCT low-band anchor.  This is the first
            # DCT-domain term that enters the objective. It is intentionally
            # late-started and very small; the validated interval_blend objective
            # remains the dominant training signal.
            # --------------------------------------------------------------
            dct_lowband_loss = None
            dct_lowband_coef = None
            dct_lowband_cos = None
            dct_codec_available = dct_codec_render is not None
            raw_dct_lowband_weight_value = (
                self._scheduled_dct_lowband_weight(step) if dct_codec_available else 0.0
            )
            raw_dct_ref_weight_value = (
                self._scheduled_dct_ref_weight(step) if dct_codec_available else 0.0
            )
            dct_lowband_weight_value = raw_dct_lowband_weight_value
            dct_ref_weight_value = raw_dct_ref_weight_value
            dct_gate_info = None
            dct_gate_value = 1.0

            # --------------------------------------------------------------
            # Stage 3.3: adaptive DCT gate.  The gate is detached from autograd
            # and only scales the already late/weak low/ref anchors.  It prevents
            # over-regularizing stable batches while keeping the DCT anchor active
            # when relaxed-bin violation is large.
            # --------------------------------------------------------------
            if bool(getattr(cfg, "use_dct_adaptive_gate", False)) and (raw_dct_lowband_weight_value > 0.0 or raw_dct_ref_weight_value > 0.0):
                try:
                    dct_gate_info = self._dct_adaptive_gate_value(
                        dct_codec_render, pixels, jpeg_quality, step
                    )
                    dct_gate_value = float(dct_gate_info.get("gate", 0.0))
                    self.last_dct_gate_stats = dct_gate_info
                except Exception as exc:
                    print(f"[DCT gate warning] step={step}: {exc}")
                    dct_gate_info = {"gate": 0.0, "gate_raw": 0.0, "gate_factor": 0.0, "bin_violation_mean": 0.0, "bin_violation_rate": 0.0, "dct_reliability_mean": 0.0}
                    dct_gate_value = 0.0
                    self.last_dct_gate_stats = dct_gate_info
                dct_lowband_weight_value *= dct_gate_value
                dct_ref_weight_value *= dct_gate_value

            if dct_lowband_weight_value > 0.0:
                try:
                    low_stats = self._dct_lowband_anchor_loss(dct_codec_render, pixels)
                    dct_lowband_loss = low_stats["loss"]
                    dct_lowband_coef = low_stats["coef"]
                    dct_lowband_cos = low_stats["cos"]
                    loss = loss + dct_lowband_weight_value * dct_lowband_loss
                except Exception as exc:
                    print(f"[DCT low-band warning] step={step}: {exc}")

            # --------------------------------------------------------------
            # Stage 3.2/3.3 reliable DCT reference.  In Stage 3.3 this term may
            # be gated by detached bin violation to avoid over-regularization.
            # --------------------------------------------------------------
            dct_ref_loss_train = None
            dct_ref_coef_train = None
            dct_ref_mask_mean = None
            if dct_ref_weight_value > 0.0:
                try:
                    ref_stats = self._dct_reliable_reference_loss(
                        dct_codec_render, pixels, jpeg_quality
                    )
                    dct_ref_loss_train = ref_stats["loss"]
                    dct_ref_coef_train = ref_stats["coef"]
                    dct_ref_mask_mean = ref_stats["mask_mean"]
                    loss = loss + dct_ref_weight_value * dct_ref_loss_train
                except Exception as exc:
                    print(f"[DCT ref warning] step={step}: {exc}")

            # --------------------------------------------------------------
            # Stage 5: late ultra-weak opacity-size FR-GEC.  This acts directly
            # on visible Gaussian primitives and only penalizes the risky combo
            # of tiny scale + high opacity under low reliability.
            # --------------------------------------------------------------
            fr_gec_opa_loss = None
            fr_gec_opa_raw = None
            fr_gec_opa_weight_value = self._scheduled_fr_gec_opa_weight(step)
            fr_gec_opa_info = None
            if fr_gec_opa_weight_value > 0.0:
                try:
                    fr_gec_opa_info = self._fr_gec_opacity_size_loss(info, jpeg_quality, dct_gate_value=dct_gate_value)
                    fr_gec_opa_loss = fr_gec_opa_info["loss"]
                    fr_gec_opa_raw = fr_gec_opa_info["raw"]
                    loss = loss + fr_gec_opa_weight_value * fr_gec_opa_loss
                except Exception as exc:
                    print(f"[FR-GEC opacity-size warning] step={step}: {exc}")

            # --------------------------------------------------------------
            # Redesigned FR-GEC: quality + local DCT risk guided Gaussian
            # capacity calibration.  Unlike the old scalar opacity-size term,
            # this module uses block-DCT relaxed-bin risk maps and compression
            # quality reliability to decide which visible Gaussians are risky.
            # --------------------------------------------------------------
            fr_gec_qd_info = None
            fr_gec_qd_loss = None
            if bool(getattr(cfg, "use_fr_gec_qd_loss", False)) and self._scheduled_fr_gec_qd_factor(step) > 0.0:
                try:
                    fr_gec_qd_info = self._fr_gec_quality_dct_loss(
                        info,
                        dct_codec_render if dct_codec_available else colors_enh,
                        pixels,
                        jpeg_quality,
                        dct_gate_value=dct_gate_value,
                    )
                    fr_gec_qd_loss = fr_gec_qd_info["loss"]
                    loss = loss + fr_gec_qd_loss
                except Exception as exc:
                    print(f"[FR-GEC QD warning] step={step}: {exc}")

            # --------------------------------------------------------------
            # Stage 2: DCT diagnostics only.  This block is no-grad and does
            # not modify the objective. It lets us verify whether interval
            # candidates produce meaningful JPEG-native DCT reliability before
            # adding any B/C loss in later stages.
            # --------------------------------------------------------------
            dct_diag_stats = None
            # Stage-2.1 default: do NOT compute diagnostics before backward.  Keeping
            # diagnostics post-step avoids changing CUDA memory pressure before 3DGS
            # densification, which made the previous diagnostic run slightly perturb metrics.
            if (
                cfg.use_dct_diagnostics
                and (not bool(getattr(cfg, "dct_diag_post_step_only", True)))
                and step >= int(getattr(cfg, "dct_diag_start_step", 0))
                and step % max(1, int(cfg.dct_diag_every)) == 0
            ):
                try:
                    dct_diag_stats = self._compute_dct_diagnostics(
                        dct_codec_render if dct_codec_available else colors_enh,
                        pixels,
                        jpeg_quality,
                    )
                    self.last_dct_diag_stats = dct_diag_stats
                except Exception as exc:
                    # Diagnostics should never break training.  Log a message and continue.
                    dct_diag_stats = {"dct_diag_error": 1.0}
                    self.last_dct_diag_stats = dct_diag_stats
                    print(f"[DCT diagnostics warning] step={step}: {exc}")
            
            loss.backward()

            desc = f"loss={loss.item():.3f}| " f"sh degree={sh_degree_to_use}| "
            if self.diffjpeg is not None and cfg.use_jpeg_table_quality:
                if isinstance(jpeg_quality, torch.Tensor):
                    q_mean = float(jpeg_quality.mean().item())
                else:
                    q_mean = float(jpeg_quality)
                desc += f"q={q_mean:.1f}| "
                if cfg.use_quality_interval:
                    desc += f"qI={quality_interval_used}| "
                    if quality_interval_info:
                        desc += f"qIt={quality_interval_info.get('topk', 0.0):.3f}| "
            if cfg.use_dct_diagnostics and self.last_dct_diag_stats:
                desc += (
                    f"dctR={self.last_dct_diag_stats.get('dct_reliability_mean', 0.0):.2f}| "
                    f"binV={self.last_dct_diag_stats.get('bin_violation_rate', 0.0):.2f}| "
                )
            if dct_lowband_loss is not None:
                desc += f"dctLow={float(dct_lowband_loss.detach().item()):.4f}| wL={dct_lowband_weight_value:.1e}| "
            if dct_ref_loss_train is not None:
                desc += f"dctRef={float(dct_ref_loss_train.detach().item()):.4f}| wR={dct_ref_weight_value:.1e}| "
            if dct_gate_info is not None:
                desc += f"gDCT={float(dct_gate_info.get('gate', 0.0)):.2f}| vDCT={float(dct_gate_info.get('bin_violation_mean', 0.0)):.3f}| "
            if fr_gec_opa_loss is not None:
                factor = 0.0
                if fr_gec_opa_info is not None:
                    factor = float(fr_gec_opa_info.get("actual_weight_factor", torch.tensor(0.0)).detach().item())
                desc += f"frOpa={float(fr_gec_opa_loss.detach().item()):.4f}| fO={factor:.2f}| "
            if fr_gec_qd_loss is not None:
                qd_risk = 0.0
                if fr_gec_qd_info is not None:
                    qd_risk = float(fr_gec_qd_info.get("risk_mean", torch.tensor(0.0)).detach().item())
                desc += f"frQD={float(fr_gec_qd_loss.detach().item()):.2e}| rQD={qd_risk:.2f}| "
            if view_weight is not None:
                desc += f"vw={float(view_weight):.2f}| "
            if frame_confidence is not None:
                desc += f"conf={float(frame_confidence):.2f}| "
            if cfg.use_dynamic_quality_bins:
                q_low, q_high = self.qk_range
                desc += f"qR={q_low:.1f}-{q_high:.1f}| "

            if cfg.pose_opt and cfg.pose_noise:
                # monitor the pose error if we inject noise
                pose_err = F.l1_loss(camtoworlds_gt, camtoworlds)
                desc += f"pose err={pose_err.item():.6f}| "
            pbar.set_description(desc)

            if cfg.tb_every > 0 and step % cfg.tb_every == 0:
                mem = torch.cuda.max_memory_allocated() / 1024**3
                self.writer.add_scalar("train/loss", loss.item(), step)
                self.writer.add_scalar("train/l1loss", l1loss.item(), step)
                self.writer.add_scalar("train/ssimloss", ssimloss.item(), step)
                if jpeg_loss is not None:
                    self.writer.add_scalar("train/jpeg_loss", jpeg_loss.item(), step)
                    if self.diffjpeg is not None and cfg.use_jpeg_table_quality:
                        if isinstance(jpeg_quality, torch.Tensor):
                            self.writer.add_scalar("train/jpeg_quality", jpeg_quality.mean().item(), step)
                        else:
                            self.writer.add_scalar("train/jpeg_quality", jpeg_quality, step)
                    if cfg.use_quality_interval and len(quality_interval_used) > 0:
                        self.writer.add_scalar("train/quality_interval_low", float(min(quality_interval_used)), step)
                        self.writer.add_scalar("train/quality_interval_high", float(max(quality_interval_used)), step)
                        if quality_interval_info and cfg.quality_interval_log_losses:
                            for k, v in quality_interval_info.items():
                                self.writer.add_scalar(f"train/quality_interval_{k}", float(v), step)
                if enh_loss is not None:
                    self.writer.add_scalar("train/enh_loss", enh_loss.item(), step)
                if freq_loss is not None:
                    self.writer.add_scalar("train/freq_loss", freq_loss.item(), step)
                if block_loss is not None:
                    self.writer.add_scalar("train/block_loss", block_loss.item(), step)
                if enh_cycle_loss is not None:
                    self.writer.add_scalar("train/enh_cycle_loss", enh_cycle_loss.item(), step)
                if cfg.use_dct_diagnostics and self.last_dct_diag_stats:
                    for k, v in self.last_dct_diag_stats.items():
                        self.writer.add_scalar(f"train/dct_diag_{k}", float(v), step)
                if dct_lowband_loss is not None:
                    self.writer.add_scalar("train/dct_lowband_loss", float(dct_lowband_loss.detach().item()), step)
                    if dct_lowband_coef is not None:
                        self.writer.add_scalar("train/dct_lowband_coef", float(dct_lowband_coef.detach().item()), step)
                    if dct_lowband_cos is not None:
                        self.writer.add_scalar("train/dct_lowband_cos", float(dct_lowband_cos.detach().item()), step)
                    self.writer.add_scalar("train/dct_lowband_weight", float(dct_lowband_weight_value), step)
                if dct_ref_loss_train is not None:
                    self.writer.add_scalar("train/dct_ref_loss", float(dct_ref_loss_train.detach().item()), step)
                    if dct_ref_coef_train is not None:
                        self.writer.add_scalar("train/dct_ref_coef", float(dct_ref_coef_train.detach().item()), step)
                    if dct_ref_mask_mean is not None:
                        self.writer.add_scalar("train/dct_ref_mask_mean", float(dct_ref_mask_mean.detach().item()), step)
                    self.writer.add_scalar("train/dct_ref_weight", float(dct_ref_weight_value), step)
                if dct_gate_info is not None:
                    for k, v in dct_gate_info.items():
                        self.writer.add_scalar(f"train/dct_gate_{k}", float(v), step)
                if fr_gec_opa_loss is not None:
                    self.writer.add_scalar("train/fr_gec_opa_loss", float(fr_gec_opa_loss.detach().item()), step)
                    self.writer.add_scalar("train/fr_gec_opa_raw", float(fr_gec_opa_raw.detach().item()) if fr_gec_opa_raw is not None else 0.0, step)
                    self.writer.add_scalar("train/fr_gec_opa_weight", float(fr_gec_opa_weight_value), step)
                    if fr_gec_opa_info is not None:
                        for k, v in fr_gec_opa_info.items():
                            if k in ("loss", "raw"):
                                continue
                            try:
                                self.writer.add_scalar(f"train/fr_gec_opa_{k}", float(v.detach().item()), step)
                            except Exception:
                                pass
                if fr_gec_qd_loss is not None:
                    self.writer.add_scalar("train/fr_gec_qd_loss", float(fr_gec_qd_loss.detach().item()), step)
                    if fr_gec_qd_info is not None:
                        for k, v in fr_gec_qd_info.items():
                            if k == "loss":
                                continue
                            try:
                                self.writer.add_scalar(f"train/fr_gec_qd_{k}", float(v.detach().item()), step)
                            except Exception:
                                pass
                if view_weight is not None:
                    self.writer.add_scalar("train/view_weight", float(view_weight), step)
                if opa_reg is not None:
                    self.writer.add_scalar("train/opa_reg", opa_reg.item(), step)
                if scale_reg is not None:
                    self.writer.add_scalar("train/scale_reg", scale_reg.item(), step)
                if cfg.use_dynamic_quality_bins:
                    q_low, q_high = self.qk_range
                    self.writer.add_scalar("train/quality_low", q_low, step)
                    self.writer.add_scalar("train/quality_high", q_high, step)
                self.writer.add_scalar(
                    "train/num_GS", len(self.splats["means3d"]), step
                )
                self.writer.add_scalar("train/mem", mem, step)
                
                if cfg.tb_save_image:
                    canvas = torch.cat([pixels, colors_enh], dim=2).detach().cpu().numpy()
                    canvas = canvas.reshape(-1, *canvas.shape[2:])
                    self.writer.add_image("train/render", canvas, step)
                    if cfg.use_dual_render:
                        canvas_low = torch.cat([pixels, colors_low], dim=2).detach().cpu().numpy()
                        canvas_low = canvas_low.reshape(-1, *canvas_low.shape[2:])
                        self.writer.add_image("train/render_low", canvas_low, step)
                self.writer.flush()

            # update running stats for prunning & growing
            if step < cfg.refine_stop_iter:
                self.update_running_stats(info)

                if step > cfg.refine_start_iter and step % cfg.refine_every == 0:
                    grads = self.running_stats["grad2d"] / self.running_stats[
                        "count"
                    ].clamp_min(1)

                    # grow GSs
                    is_grad_high = grads >= cfg.grow_grad2d
                    is_small = (
                        torch.exp(self.splats["scales"]).max(dim=-1).values
                        <= cfg.grow_scale3d * self.scene_scale
                    )
                    is_dupli = is_grad_high & is_small
                    n_dupli = is_dupli.sum().item()
                    self.refine_duplicate(is_dupli)

                    is_split = is_grad_high & ~is_small
                    is_split = torch.cat(
                        [
                            is_split,
                            # new GSs added by duplication will not be split
                            torch.zeros(n_dupli, device=device, dtype=torch.bool),
                        ]
                    )
                    n_split = is_split.sum().item()
                    self.refine_split(is_split)
                    print(
                        f"Step {step}: {n_dupli} GSs duplicated, {n_split} GSs split. "
                        f"Now having {len(self.splats['means3d'])} GSs."
                    )

                    # prune GSs
                    is_prune = torch.sigmoid(self.splats["opacities"]) < cfg.prune_opa
                    if step > cfg.reset_every:
                        # The official code also implements sreen-size pruning but
                        # it's actually not being used due to a bug:
                        # https://github.com/graphdeco-inria/gaussian-splatting/issues/123
                        is_too_big = (
                            torch.exp(self.splats["scales"]).max(dim=-1).values
                            > cfg.prune_scale3d * self.scene_scale
                        )
                        is_prune = is_prune | is_too_big
                    n_prune = is_prune.sum().item()
                    self.refine_keep(~is_prune)
                    print(
                        f"Step {step}: {n_prune} GSs pruned. "
                        f"Now having {len(self.splats['means3d'])} GSs."
                    )

                    # reset running stats
                    self.running_stats["grad2d"].zero_()
                    self.running_stats["count"].zero_()

                if step % cfg.reset_every == 0:
                    self.reset_opa(cfg.prune_opa * 2.0)

            # Turn Gradients into Sparse Tensor before running optimizer
            if cfg.sparse_grad:
                assert cfg.packed, "Sparse gradients only work with packed mode."
                gaussian_ids = info["gaussian_ids"]
                for k in self.splats.keys():
                    grad = self.splats[k].grad
                    if grad is None or grad.is_sparse:
                        continue
                    self.splats[k].grad = torch.sparse_coo_tensor(
                        indices=gaussian_ids[None],  # [1, nnz]
                        values=grad[gaussian_ids],  # [nnz, ...]
                        size=self.splats[k].size(),  # [N, ...]
                        is_coalesced=len(Ks) == 1,
                    )

            # optimize
            for optimizer in self.optimizers:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            for optimizer in self.pose_optimizers:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            for optimizer in self.app_optimizers:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            
            # 更新残差网络优化器
            self.residual_optimizer.step()
            self.residual_optimizer.zero_grad(set_to_none=True)
            
            for scheduler in scheulers:
                scheduler.step()

            # Stage-2.1 pure no-op DCT diagnostics, computed after optimizer / densification
            # decisions. This keeps the training trajectory as close as possible to the
            # interval_blend baseline while still logging JPEG-native DCT statistics.
            if (
                cfg.use_dct_diagnostics
                and bool(getattr(cfg, "dct_diag_post_step_only", True))
                and step >= int(getattr(cfg, "dct_diag_start_step", 0))
                and step % max(1, int(cfg.dct_diag_every)) == 0
            ):
                try:
                    with torch.no_grad():
                        dct_diag_stats = self._compute_dct_diagnostics(
                            dct_codec_render if dct_codec_available else colors_enh,
                            pixels,
                            jpeg_quality,
                        )
                    self.last_dct_diag_stats = dct_diag_stats
                    if cfg.tb_every > 0:
                        for k, v in self.last_dct_diag_stats.items():
                            self.writer.add_scalar(f"train/dct_diag_{k}", float(v), step)
                except Exception as exc:
                    self.last_dct_diag_stats = {"dct_diag_error": 1.0}
                    print(f"[DCT diagnostics warning/post-step] step={step}: {exc}")

            # save checkpoint
            if step in [i - 1 for i in cfg.save_steps] or step == max_steps - 1:
                mem = torch.cuda.max_memory_allocated() / 1024**3
                stats = {
                    "mem": mem,
                    "ellipse_time": time.time() - global_tic,
                    "num_GS": len(self.splats["means3d"]),
                }
                if cfg.use_dct_diagnostics and self.last_dct_diag_stats:
                    stats.update({f"dct_diag_{k}": float(v) for k, v in self.last_dct_diag_stats.items()})
                if dct_lowband_loss is not None:
                    stats.update({
                        "dct_lowband_loss": float(dct_lowband_loss.detach().item()),
                        "dct_lowband_coef": float(dct_lowband_coef.detach().item()) if dct_lowband_coef is not None else 0.0,
                        "dct_lowband_cos": float(dct_lowband_cos.detach().item()) if dct_lowband_cos is not None else 0.0,
                        "dct_lowband_weight": float(dct_lowband_weight_value),
                    })
                if dct_ref_loss_train is not None:
                    stats.update({
                        "dct_ref_loss": float(dct_ref_loss_train.detach().item()),
                        "dct_ref_coef": float(dct_ref_coef_train.detach().item()) if dct_ref_coef_train is not None else 0.0,
                        "dct_ref_mask_mean": float(dct_ref_mask_mean.detach().item()) if dct_ref_mask_mean is not None else 0.0,
                        "dct_ref_weight": float(dct_ref_weight_value),
                    })
                if dct_gate_info is not None:
                    stats.update({
                        "dct_gate": float(dct_gate_info.get("gate", 0.0)),
                        "dct_gate_raw": float(dct_gate_info.get("gate_raw", 0.0)),
                        "dct_gate_factor": float(dct_gate_info.get("gate_factor", 0.0)),
                        "dct_gate_bin_violation_mean": float(dct_gate_info.get("bin_violation_mean", 0.0)),
                        "dct_gate_bin_violation_rate": float(dct_gate_info.get("bin_violation_rate", 0.0)),
                        "dct_gate_reliability_mean": float(dct_gate_info.get("dct_reliability_mean", 0.0)),
                    })
                if fr_gec_opa_loss is not None:
                    stats.update({
                        "fr_gec_opa_loss": float(fr_gec_opa_loss.detach().item()),
                        "fr_gec_opa_raw": float(fr_gec_opa_raw.detach().item()) if fr_gec_opa_raw is not None else 0.0,
                        "fr_gec_opa_weight": float(fr_gec_opa_weight_value),
                    })
                    if fr_gec_opa_info is not None:
                        for k, v in fr_gec_opa_info.items():
                            if k in ("loss", "raw"):
                                continue
                            try:
                                stats[f"fr_gec_opa_{k}"] = float(v.detach().item())
                            except Exception:
                                pass
                if fr_gec_qd_loss is not None:
                    stats.update({
                        "fr_gec_qd_loss": float(fr_gec_qd_loss.detach().item()),
                    })
                    if fr_gec_qd_info is not None:
                        for k, v in fr_gec_qd_info.items():
                            if k == "loss":
                                continue
                            try:
                                stats[f"fr_gec_qd_{k}"] = float(v.detach().item())
                            except Exception:
                                pass
                print("Step: ", step, stats)
                with open(f"{self.stats_dir}/train_step{step:04d}.json", "w") as f:
                    json.dump(stats, f)
                torch.save(
                    {
                        "step": step,
                        "splats": self.splats.state_dict(),
                    },
                    f"{self.ckpt_dir}/ckpt_{step}.pt",
                )

            # eval the full set
            if step in [i - 1 for i in cfg.eval_steps] or step == max_steps - 1:
                self.eval(step)
                self.render_traj(step)

            if not cfg.disable_viewer:
                self.viewer.lock.release()
                num_train_steps_per_sec = 1.0 / (time.time() - tic)
                num_train_rays_per_sec = (
                    num_train_rays_per_step * num_train_steps_per_sec
                )
                # Update the viewer state.
                self.viewer.state.num_train_rays_per_sec = num_train_rays_per_sec
                # Update the scene.
                self.viewer.update(step, num_train_rays_per_step)

    @torch.no_grad()
    def update_running_stats(self, info: Dict):
        """Update running stats."""
        cfg = self.cfg

        # normalize grads to [-1, 1] screen space
        if cfg.absgrad:
            grads = info["means2d"].absgrad.clone()
        else:
            grads = info["means2d"].grad.clone()
        grads[..., 0] *= info["width"] / 2.0 * cfg.batch_size
        grads[..., 1] *= info["height"] / 2.0 * cfg.batch_size
        if cfg.packed:
            # grads is [nnz, 2]
            gs_ids = info["gaussian_ids"]  # [nnz] or None
            self.running_stats["grad2d"].index_add_(0, gs_ids, grads.norm(dim=-1))
            self.running_stats["count"].index_add_(0, gs_ids, torch.ones_like(gs_ids))
        else:
            # grads is [C, N, 2]
            sel = info["radii"] > 0.0  # [C, N]
            gs_ids = torch.where(sel)[1]  # [nnz]
            self.running_stats["grad2d"].index_add_(0, gs_ids, grads[sel].norm(dim=-1))
            self.running_stats["count"].index_add_(
                0, gs_ids, torch.ones_like(gs_ids).int()
            )

    @torch.no_grad()
    def reset_opa(self, value: float = 0.01):
        """Utility function to reset opacities."""
        opacities = torch.clamp(
            self.splats["opacities"], max=torch.logit(torch.tensor(value)).item()
        )
        for optimizer in self.optimizers:
            for i, param_group in enumerate(optimizer.param_groups):
                if param_group["name"] != "opacities":
                    continue
                p = param_group["params"][0]
                p_state = optimizer.state[p]
                del optimizer.state[p]
                for key in p_state.keys():
                    if key != "step":
                        p_state[key] = torch.zeros_like(p_state[key])
                p_new = torch.nn.Parameter(opacities)
                optimizer.param_groups[i]["params"] = [p_new]
                optimizer.state[p_new] = p_state
                self.splats[param_group["name"]] = p_new
        torch.cuda.empty_cache()

    @torch.no_grad()
    def refine_split(self, mask: Tensor):
        """Utility function to grow GSs."""
        device = self.device

        sel = torch.where(mask)[0]
        rest = torch.where(~mask)[0]

        scales = torch.exp(self.splats["scales"][sel])  # [N, 3]
        quats = F.normalize(self.splats["quats"][sel], dim=-1)  # [N, 4]
        rotmats = normalized_quat_to_rotmat(quats)  # [N, 3, 3]
        samples = torch.einsum(
            "nij,nj,bnj->bni",
            rotmats,
            scales,
            torch.randn(2, len(scales), 3, device=device),
        )  # [2, N, 3]

        for optimizer in self.optimizers:
            for i, param_group in enumerate(optimizer.param_groups):
                p = param_group["params"][0]
                name = param_group["name"]
                # create new params
                if name == "means3d":
                    p_split = (p[sel] + samples).reshape(-1, 3)  # [2N, 3]
                elif name == "scales":
                    p_split = torch.log(scales / 1.6).repeat(2, 1)  # [2N, 3]
                else:
                    repeats = [2] + [1] * (p.dim() - 1)
                    p_split = p[sel].repeat(repeats)
                p_new = torch.cat([p[rest], p_split])
                p_new = torch.nn.Parameter(p_new)
                # update optimizer
                p_state = optimizer.state[p]
                del optimizer.state[p]
                for key in p_state.keys():
                    if key == "step":
                        continue
                    v = p_state[key]
                    # new params are assigned with zero optimizer states
                    # (worth investigating it)
                    v_split = torch.zeros((2 * len(sel), *v.shape[1:]), device=device)
                    p_state[key] = torch.cat([v[rest], v_split])
                optimizer.param_groups[i]["params"] = [p_new]
                optimizer.state[p_new] = p_state
                self.splats[name] = p_new
        for k, v in self.running_stats.items():
            if v is None:
                continue
            repeats = [2] + [1] * (v.dim() - 1)
            v_new = v[sel].repeat(repeats)
            self.running_stats[k] = torch.cat((v[rest], v_new))
        torch.cuda.empty_cache()

    @torch.no_grad()
    def refine_duplicate(self, mask: Tensor):
        """Unility function to duplicate GSs."""
        sel = torch.where(mask)[0]
        for optimizer in self.optimizers:
            for i, param_group in enumerate(optimizer.param_groups):
                p = param_group["params"][0]
                name = param_group["name"]
                p_state = optimizer.state[p]
                del optimizer.state[p]
                for key in p_state.keys():
                    if key != "step":
                        # new params are assigned with zero optimizer states
                        # (worth investigating it as it will lead to a lot more GS.)
                        v = p_state[key]
                        v_new = torch.zeros(
                            (len(sel), *v.shape[1:]), device=self.device
                        )
                        # v_new = v[sel]
                        p_state[key] = torch.cat([v, v_new])
                p_new = torch.nn.Parameter(torch.cat([p, p[sel]]))
                optimizer.param_groups[i]["params"] = [p_new]
                optimizer.state[p_new] = p_state
                self.splats[name] = p_new
        for k, v in self.running_stats.items():
            self.running_stats[k] = torch.cat((v, v[sel]))
        torch.cuda.empty_cache()

    @torch.no_grad()
    def refine_keep(self, mask: Tensor):
        """Unility function to prune GSs."""
        sel = torch.where(mask)[0]
        for optimizer in self.optimizers:
            for i, param_group in enumerate(optimizer.param_groups):
                p = param_group["params"][0]
                name = param_group["name"]
                p_state = optimizer.state[p]
                del optimizer.state[p]
                for key in p_state.keys():
                    if key != "step":
                        p_state[key] = p_state[key][sel]
                p_new = torch.nn.Parameter(p[sel])
                optimizer.param_groups[i]["params"] = [p_new]
                optimizer.state[p_new] = p_state
                self.splats[name] = p_new
        for k, v in self.running_stats.items():
            self.running_stats[k] = v[sel]
        torch.cuda.empty_cache()

    @torch.no_grad()
    def eval(self, step: int):
        """Entry for evaluation."""
        print("Running evaluation...")
        cfg = self.cfg
        device = self.device

        valloader = torch.utils.data.DataLoader(
            self.valset, batch_size=1, shuffle=False, num_workers=1
        )
        ellipse_time = 0
        metrics = {"psnr": [], "ssim": [], "lpips": []}
        for i, data in enumerate(valloader):
            camtoworlds = data["camtoworld"].to(device)
            Ks = data["K"].to(device)
            pixels = data["image"].to(device) / 255.0
            height, width = pixels.shape[1:3]

            torch.cuda.synchronize()
            tic = time.time()
            colors, _, _ = self.rasterize_splats(
                camtoworlds=camtoworlds,
                Ks=Ks,
                width=width,
                height=height,
                sh_degree=cfg.sh_degree,
                near_plane=cfg.near_plane,
                far_plane=cfg.far_plane,
                render_mode="RGB+ED",
            )  # [1, H, W, 3]
            depth = colors[:, :, :, 3:]
            colors = torch.clamp(colors[:, :, :, :3], 0.0, 1.0)
            # print(colors.shape)
            # print(depth.shape)
            torch.cuda.synchronize()
            ellipse_time += time.time() - tic

            # write images
            canvas = torch.cat([pixels, colors], dim=2).squeeze(0).cpu().numpy()
            #print(self.render_dir)
            imageio.imwrite(
                f"{self.render_dir_depth}/val_{i:04d}_depth.png", (depth.squeeze(0).squeeze(-1).cpu().numpy() * 255).astype(np.uint8)
            )

            imageio.imwrite(
                f"{self.render_dir}/val_{i:04d}_pred.png", (colors.squeeze(0).cpu().numpy() * 255).astype(np.uint8)
            )

            imageio.imwrite(
                f"{self.render_dir}/val_{i:04d}_gt.png", (pixels.squeeze(0).cpu().numpy() * 255).astype(np.uint8)
            )

            pixels = pixels.permute(0, 3, 1, 2)  # [1, 3, H, W]
            colors = colors.permute(0, 3, 1, 2)  # [1, 3, H, W]
            metrics["psnr"].append(self.psnr(colors, pixels))
            metrics["ssim"].append(self.ssim(colors, pixels))
            metrics["lpips"].append(self.lpips(colors, pixels))

        ellipse_time /= len(valloader)

        psnr = torch.stack(metrics["psnr"]).mean()
        ssim = torch.stack(metrics["ssim"]).mean()
        lpips = torch.stack(metrics["lpips"]).mean()
        print(
            f"PSNR: {psnr.item():.3f}, SSIM: {ssim.item():.4f}, LPIPS: {lpips.item():.3f} "
            f"Time: {ellipse_time:.3f}s/image "
            f"Number of GS: {len(self.splats['means3d'])}"
        )
        # save stats as json
        stats = {
            "psnr": psnr.item(),
            "ssim": ssim.item(),
            "lpips": lpips.item(),
            "ellipse_time": ellipse_time,
            "num_GS": len(self.splats["means3d"]),
        }
        with open(f"{self.stats_dir}/val_step{step:04d}.json", "w") as f:
            json.dump(stats, f)
        # save stats to tensorboard
        for k, v in stats.items():
            self.writer.add_scalar(f"val/{k}", v, step)
        self.writer.flush()

    @torch.no_grad()
    def render_traj(self, step: int):
        """Entry for trajectory rendering."""
        print("Running trajectory rendering...")
        cfg = self.cfg
        device = self.device

        camtoworlds = self.parser.camtoworlds[10:60]
        #camtoworlds = self.parser.camtoworlds[8:15]
        #camtoworlds = generate_interpolated_path(camtoworlds, 20)  # [N, 3, 4]
        camtoworlds = generate_interpolated_path(camtoworlds, 10)  # [N, 3, 4]
        camtoworlds = np.concatenate(
            [
                camtoworlds,
                np.repeat(np.array([[[0.0, 0.0, 0.0, 1.0]]]), len(camtoworlds), axis=0),
            ],
            axis=1,
        )  # [N, 4, 4]

        camtoworlds = torch.from_numpy(camtoworlds).float().to(device)
        K = torch.from_numpy(list(self.parser.Ks_dict.values())[0]).float().to(device)
        width, height = list(self.parser.imsize_dict.values())[0]

        canvas_all = []
        for i in tqdm.trange(len(camtoworlds), desc="Rendering trajectory"):
            renders, _, _ = self.rasterize_splats(
                camtoworlds=camtoworlds[i : i + 1],
                Ks=K[None],
                width=width,
                height=height,
                sh_degree=cfg.sh_degree,
                near_plane=cfg.near_plane,
                far_plane=cfg.far_plane,
                render_mode="RGB+ED",
            )  # [1, H, W, 4]
            colors = torch.clamp(renders[0, ..., 0:3], 0.0, 1.0)  # [H, W, 3]
            depths = renders[0, ..., 3:4]  # [H, W, 1]
            depths = (depths - depths.min()) / (depths.max() - depths.min())

            # write images
            # canvas = torch.cat(
            #     [colors, depths.repeat(1, 1, 3)], dim=0 if width > height else 1
            # )
            canvas = colors
            canvas = (canvas.cpu().numpy() * 255).astype(np.uint8)
            canvas_all.append(canvas)

        # save to video
        video_dir = f"{cfg.result_dir}/videos"
        os.makedirs(video_dir, exist_ok=True)
        writer = imageio.get_writer(f"{video_dir}/traj_{step}.mp4", fps=50)
        for canvas in canvas_all:
            writer.append_data(canvas)
        writer.close()
        print(f"Video saved to {video_dir}/traj_{step}.mp4")




    @torch.no_grad()
    def _view_dct_reliability_np(self, jpeg_quality) -> float:
        """Scalar view reliability from quality-centered interval candidates.

        This is used only for Stage-4 post-hoc Gaussian diagnostics. It does
        not use clean GT and does not affect training. The value is induced by
        JPEG luminance quantization tables and DCT frequency positions.
        """
        cfg = self.cfg
        try:
            candidates = self._quality_interval_candidates(jpeg_quality)
        except Exception:
            candidates = []
        if (not bool(getattr(cfg, "gaussian_diag_use_interval_candidates", True))) or len(candidates) == 0:
            candidates = [_clamp_quality_value(_quality_to_float(jpeg_quality), int(cfg.quality_interval_min), int(cfg.quality_interval_max))]
        freq = np.add.outer(np.arange(8, dtype=np.float32), np.arange(8, dtype=np.float32))
        beta = float(getattr(cfg, "gaussian_diag_reliability_beta", 2.0))
        eta = float(getattr(cfg, "gaussian_diag_reliability_eta", 1.0))
        vals = []
        for q in candidates:
            qtab = _jpeg_table_for_quality(JPEG_BASE_LUMA, int(q)).astype(np.float32)
            rel = np.exp(-beta * (qtab - 1.0) / 254.0) * np.exp(-eta * freq / 14.0)
            vals.append(float(rel.mean()))
        return float(np.mean(vals)) if vals else 0.0


    def _scheduled_fr_gec_qd_factor(self, step: int) -> float:
        """Linear ramp for the redesigned Quality-DCT guided FR-GEC module."""
        cfg = self.cfg
        if not bool(getattr(cfg, "use_fr_gec_qd_loss", False)):
            return 0.0
        start = int(getattr(cfg, "fr_gec_qd_start_step", 9000))
        full = int(getattr(cfg, "fr_gec_qd_full_step", 9800))
        if step < start:
            return 0.0
        if full <= start:
            return 1.0
        return min(1.0, max(0.0, float(step - start) / float(full - start)))

    def _fr_gec_qd_quality_reliability(self, jpeg_quality) -> float:
        """Quality/quantization reliability used by the redesigned FR-GEC.

        This uses the same quality interval candidates as the observation model,
        but computes a qtable/frequency reliability with FR-GEC-specific beta/eta.
        """
        cfg = self.cfg
        try:
            candidates = self._quality_interval_candidates(jpeg_quality)
        except Exception:
            candidates = []
        if (not bool(getattr(cfg, "fr_gec_qd_use_interval_candidates", True))) or len(candidates) == 0:
            candidates = [_clamp_quality_value(_quality_to_float(jpeg_quality), int(cfg.quality_interval_min), int(cfg.quality_interval_max))]
        freq = np.add.outer(np.arange(8, dtype=np.float32), np.arange(8, dtype=np.float32))
        beta = float(getattr(cfg, "fr_gec_qd_reliability_beta", 2.0))
        eta = float(getattr(cfg, "fr_gec_qd_reliability_eta", 1.0))
        vals = []
        for q in candidates:
            qtab = _jpeg_table_for_quality(JPEG_BASE_LUMA, int(q)).astype(np.float32)
            rel = np.exp(-beta * (qtab - 1.0) / 254.0) * np.exp(-eta * freq / 14.0)
            vals.append(float(rel.mean()))
        return float(np.mean(vals)) if vals else 0.5

    @torch.no_grad()
    def _fr_gec_qd_block_risk_map(self, render_nhwc: Tensor, target_nhwc: Tensor, jpeg_quality) -> Dict[str, Tensor]:
        """Compute a local JPEG-DCT artifact risk map for the current view.

        The map is derived from relaxed-bin violations in the JPEG block-DCT domain
        and a view-level quality/quantization risk.  It is detached/no-grad and is
        used only to decide which visible Gaussians are risky to calibrate.
        """
        cfg = self.cfg
        device = render_nhwc.device
        dtype = render_nhwc.dtype
        render_in = render_nhwc.detach().clamp(0.0, 1.0)
        target_in = target_nhwc.detach().clamp(0.0, 1.0)
        block = int(getattr(cfg, "fr_gec_qd_block", 8))
        render_dct = _block_dct_luma(render_in, block=block)
        target_dct = _block_dct_luma(target_in, block=block)
        if render_dct.numel() == 0 or target_dct.numel() == 0:
            risk = torch.zeros((1, 1), device=device, dtype=dtype)
            return {"risk_map": risk, "block_risk_mean": torch.tensor(0.0, device=device, dtype=dtype), "quality_risk": torch.tensor(0.0, device=device, dtype=dtype), "dct_risk_mean": torch.tensor(0.0, device=device, dtype=dtype), "quality_reliability": torch.tensor(0.0, device=device, dtype=dtype)}

        u = torch.arange(8, device=device, dtype=dtype).view(8, 1)
        v = torch.arange(8, device=device, dtype=dtype).view(1, 8)
        freq = u + v
        band = (freq <= float(getattr(cfg, "fr_gec_qd_band", 8))).to(dtype)
        candidates = self._quality_interval_candidates(jpeg_quality)
        if (not bool(getattr(cfg, "fr_gec_qd_use_interval_candidates", True))) or len(candidates) == 0:
            candidates = [_clamp_quality_value(_quality_to_float(jpeg_quality), int(cfg.quality_interval_min), int(cfg.quality_interval_max))]

        block_risks = []
        rel_means = []
        for q in candidates:
            q_np = _jpeg_table_for_quality(JPEG_BASE_LUMA, int(q))
            q_table = torch.tensor(q_np, device=device, dtype=dtype)
            k_tilde = torch.round(target_dct / q_table)
            delta = (
                float(getattr(cfg, "fr_gec_qd_base_delta", 0.10))
                + float(getattr(cfg, "fr_gec_qd_q_delta", 0.15)) * (q_table - 1.0) / 254.0
                + float(getattr(cfg, "fr_gec_qd_freq_delta", 0.10)) * freq / 14.0
            )
            violation = torch.relu((render_dct / q_table - k_tilde).abs() - (0.5 + delta))
            reliability = torch.exp(-float(getattr(cfg, "fr_gec_qd_reliability_beta", 2.0)) * (q_table - 1.0) / 254.0) * torch.exp(
                -float(getattr(cfg, "fr_gec_qd_reliability_eta", 1.0)) * freq / 14.0
            ) * band
            denom = reliability.sum().clamp_min(1e-8)
            # [B,Hb,Wb]
            block_v = (violation * reliability).sum(dim=(-1, -2)) / denom
            low = float(getattr(cfg, "fr_gec_qd_dct_risk_low", 0.04))
            high = float(getattr(cfg, "fr_gec_qd_dct_risk_high", 0.18))
            dct_risk = ((block_v - low) / max(1e-6, high - low)).clamp(0.0, 1.0)
            block_risks.append(dct_risk)
            rel_means.append(reliability.mean())
        dct_risk_map = torch.stack(block_risks, dim=0).mean(dim=0)  # [B,Hb,Wb]
        if dct_risk_map.dim() == 3:
            dct_risk_2d = dct_risk_map[0]
        else:
            dct_risk_2d = dct_risk_map

        q_rel = self._fr_gec_qd_quality_reliability(jpeg_quality)
        q_low = float(getattr(cfg, "fr_gec_qd_quality_risk_low", 0.35))
        q_high = float(getattr(cfg, "fr_gec_qd_quality_risk_high", 0.65))
        quality_risk = (q_high - q_rel) / max(1e-6, q_high - q_low)
        quality_risk = max(0.0, min(1.0, quality_risk))
        quality_risk_t = torch.tensor(float(quality_risk), device=device, dtype=dtype)
        q_w = float(getattr(cfg, "fr_gec_qd_quality_weight", 0.35))
        d_w = float(getattr(cfg, "fr_gec_qd_dct_weight", 0.65))
        risk = (q_w * quality_risk_t + d_w * dct_risk_2d).clamp(0.0, 1.0)
        min_risk = float(getattr(cfg, "fr_gec_qd_min_risk", 0.0))
        if min_risk > 0:
            risk = torch.clamp(risk, min=min_risk)
        power = float(getattr(cfg, "fr_gec_qd_risk_power", 1.0))
        if power != 1.0:
            risk = risk.pow(power)
        return {
            "risk_map": risk.detach(),
            "block_risk_mean": risk.mean().detach(),
            "quality_risk": quality_risk_t.detach(),
            "dct_risk_mean": dct_risk_2d.mean().detach(),
            "quality_reliability": torch.tensor(float(q_rel), device=device, dtype=dtype),
        }

    @torch.no_grad()
    def _sample_qd_risk_for_visible_gaussians(self, info: Dict, ids: Tensor, risk_map: Tensor) -> Tensor:
        """Sample a 2D block-risk map at projected Gaussian centers."""
        device = ids.device
        dtype = risk_map.dtype
        if risk_map.numel() == 0 or ids.numel() == 0:
            return torch.zeros((ids.numel(),), device=device, dtype=dtype)
        means2d = info.get("means2d", None) if info is not None else None
        if means2d is None:
            return torch.full((ids.numel(),), float(risk_map.mean().item()), device=device, dtype=dtype)
        try:
            if means2d.dim() == 3:
                coords_all = means2d[0]
            else:
                coords_all = means2d
            ids_clamped = ids.clamp(0, coords_all.shape[0] - 1)
            coords = coords_all[ids_clamped].detach().to(device=device, dtype=dtype)
            if coords.shape[-1] < 2:
                return torch.full((ids.numel(),), float(risk_map.mean().item()), device=device, dtype=dtype)
            x = coords[..., 0]
            y = coords[..., 1]
            width = float(info.get("width", int(risk_map.shape[1]) * int(getattr(self.cfg, "fr_gec_qd_block", 8))))
            height = float(info.get("height", int(risk_map.shape[0]) * int(getattr(self.cfg, "fr_gec_qd_block", 8))))
            # gsplat variants may expose means2d either in pixel coordinates or in
            # normalized [-1,1] coordinates. Detect the latter conservatively.
            if float(torch.nan_to_num(x).abs().max().item()) <= 2.5 and float(torch.nan_to_num(y).abs().max().item()) <= 2.5:
                x = (x + 1.0) * 0.5 * max(1.0, width - 1.0)
                y = (y + 1.0) * 0.5 * max(1.0, height - 1.0)
            block = float(getattr(self.cfg, "fr_gec_qd_block", 8))
            bx = torch.clamp((x / block).long(), 0, risk_map.shape[1] - 1)
            by = torch.clamp((y / block).long(), 0, risk_map.shape[0] - 1)
            return risk_map[by, bx].to(device=device, dtype=dtype)
        except Exception:
            return torch.full((ids.numel(),), float(risk_map.mean().item()), device=device, dtype=dtype)

    def _fr_gec_quality_dct_loss(self, info: Dict, render_nhwc: Tensor, target_nhwc: Tensor, jpeg_quality, dct_gate_value: float = 1.0) -> Dict[str, Tensor]:
        """Redesigned FR-GEC based on compression quality and local DCT risk.

        The module modulates Gaussian capacity only where the projected Gaussian
        lands on high-risk DCT blocks. It calibrates the risky combination of
        tiny scale and high opacity, and optionally applies a very weak scale
        floor. Anisotropy is supported but defaults to zero because previous
        diagnostics showed that genuine high-reliability details can be highly
        anisotropic.
        """
        device = self.splats["means3d"].device
        dtype = self.splats["scales"].dtype
        zero = self.splats["scales"].sum() * 0.0
        ids = self._visible_gaussian_ids_from_info(info)
        n_gauss = int(self.splats["means3d"].shape[0])
        empty = {
            "loss": zero,
            "opa_loss": zero.detach(),
            "scale_loss": zero.detach(),
            "aniso_loss": zero.detach(),
            "risk_mean": torch.tensor(0.0, device=device, dtype=dtype),
            "risk_max": torch.tensor(0.0, device=device, dtype=dtype),
            "block_risk_mean": torch.tensor(0.0, device=device, dtype=dtype),
            "quality_risk": torch.tensor(0.0, device=device, dtype=dtype),
            "dct_risk_mean": torch.tensor(0.0, device=device, dtype=dtype),
            "quality_reliability": torch.tensor(0.0, device=device, dtype=dtype),
            "visible_count": torch.tensor(0.0, device=device, dtype=dtype),
            "tiny_opaque_ratio": torch.tensor(0.0, device=device, dtype=dtype),
        }
        if ids is None or ids.numel() == 0 or n_gauss == 0:
            return empty
        ids = ids[(ids >= 0) & (ids < n_gauss)]
        if ids.numel() == 0:
            return empty
        max_vis = int(getattr(self.cfg, "fr_gec_qd_max_visible_gaussians", 0))
        if max_vis > 0 and ids.numel() > max_vis:
            stride = max(1, int(ids.numel() // max_vis))
            ids = ids[::stride][:max_vis]

        with torch.no_grad():
            risk_stats = self._fr_gec_qd_block_risk_map(render_nhwc, target_nhwc, jpeg_quality)
            risk_map = risk_stats["risk_map"].to(device=device, dtype=dtype)
            risk_j = self._sample_qd_risk_for_visible_gaussians(info, ids, risk_map).to(device=device, dtype=dtype)
            if bool(getattr(self.cfg, "fr_gec_qd_use_dct_gate", True)):
                risk_j = risk_j * float(dct_gate_value)
            risk_j = risk_j.clamp(0.0, 1.0)

        scales = torch.exp(self.splats["scales"])[ids]
        opacities = torch.sigmoid(self.splats["opacities"])[ids]
        scale_geo = torch.clamp(scales.prod(dim=-1), min=1e-30).pow(1.0 / 3.0)
        tiny_thr = torch.quantile(scale_geo.detach(), float(getattr(self.cfg, "fr_gec_qd_tiny_scale_quantile", 0.10))).clamp_min(1e-8)
        sigma = (tiny_thr * float(getattr(self.cfg, "fr_gec_qd_sigma_factor", 4.0))).clamp_min(1e-8)
        tiny_weight = torch.exp(-scale_geo / sigma)
        opa_loss = (risk_j * opacities.pow(2.0) * tiny_weight).mean()

        s_floor = tiny_thr * float(getattr(self.cfg, "fr_gec_qd_scale_floor_mult", 1.0))
        scale_loss = (risk_j * torch.relu(s_floor - scale_geo).pow(2) / (s_floor.pow(2) + 1e-12)).mean()

        max_s = scales.max(dim=-1).values
        min_s = scales.min(dim=-1).values.clamp_min(1e-8)
        aniso = max_s / min_s
        aniso_max = float(getattr(self.cfg, "fr_gec_qd_aniso_max", 50.0))
        aniso_loss = (risk_j * torch.relu(aniso - aniso_max).pow(2) / max(1e-6, aniso_max * aniso_max)).mean()

        opa_w = float(getattr(self.cfg, "fr_gec_qd_opa_weight", 0.0))
        scale_w = float(getattr(self.cfg, "fr_gec_qd_scale_weight", 0.0))
        aniso_w = float(getattr(self.cfg, "fr_gec_qd_aniso_weight", 0.0))
        factor = self._scheduled_fr_gec_qd_factor(getattr(self, "_current_step", 0))
        loss = factor * (opa_w * opa_loss + scale_w * scale_loss + aniso_w * aniso_loss)
        loss = torch.clamp(loss, max=float(getattr(self.cfg, "fr_gec_qd_loss_clip", 1.0)))

        tiny_mask = scale_geo <= tiny_thr
        opaque_mask = opacities >= float(getattr(self.cfg, "gaussian_diag_opaque_threshold", 0.50))
        tiny_opaque_ratio = (tiny_mask & opaque_mask).float().mean() if ids.numel() > 0 else zero.detach()
        return {
            "loss": loss,
            "opa_loss": opa_loss.detach(),
            "scale_loss": scale_loss.detach(),
            "aniso_loss": aniso_loss.detach(),
            "risk_mean": risk_j.mean().detach(),
            "risk_max": risk_j.max().detach() if risk_j.numel() > 0 else zero.detach(),
            "block_risk_mean": risk_stats["block_risk_mean"].to(device=device, dtype=dtype).detach(),
            "quality_risk": risk_stats["quality_risk"].to(device=device, dtype=dtype).detach(),
            "dct_risk_mean": risk_stats["dct_risk_mean"].to(device=device, dtype=dtype).detach(),
            "quality_reliability": risk_stats["quality_reliability"].to(device=device, dtype=dtype).detach(),
            "visible_count": torch.tensor(float(ids.numel()), device=device, dtype=dtype),
            "tiny_opaque_ratio": tiny_opaque_ratio.detach(),
        }

    def _scheduled_fr_gec_opa_weight(self, step: int) -> float:
        """Linear ramp for Stage-5 opacity-size FR-GEC."""
        cfg = self.cfg
        if not bool(getattr(cfg, "use_fr_gec_opa_size_loss", False)):
            return 0.0
        base = float(getattr(cfg, "fr_gec_opa_weight", 0.0))
        start = int(getattr(cfg, "fr_gec_opa_start_step", 9000))
        full = int(getattr(cfg, "fr_gec_opa_full_step", 9800))
        if step < start or base <= 0.0:
            return 0.0
        if full <= start:
            return base
        ratio = min(1.0, max(0.0, float(step - start) / float(full - start)))
        return base * ratio

    def _visible_gaussian_ids_from_info(self, info: Dict) -> Optional[Tensor]:
        """Return visible Gaussian ids from the rasterizer output."""
        if info is None:
            return None
        if self.cfg.packed and info.get("gaussian_ids", None) is not None:
            ids = info["gaussian_ids"]
            if ids is None or ids.numel() == 0:
                return None
            return torch.unique(ids.detach().long())
        radii = info.get("radii", None)
        if radii is None:
            return None
        if radii.dim() == 2:
            mask = radii[0] > 0
        else:
            mask = radii > 0
        ids = torch.where(mask)[0].detach().long()
        if ids.numel() == 0:
            return None
        return ids

    def _fr_gec_opacity_size_loss(self, info: Dict, jpeg_quality, dct_gate_value: float = 1.0) -> Dict[str, Tensor]:
        """Stage-5 opacity-size coupling for visible low-reliability Gaussians.

        The term is deliberately conservative.  It penalizes only the dangerous
        combination of high opacity and very small scale, and is modulated by
        both view-level compression reliability and the Stage-3.3 DCT gate.  It
        avoids anisotropy and bandwidth losses in this stage.
        """
        device = self.splats["means3d"].device
        dtype = self.splats["scales"].dtype
        zero = self.splats["scales"].sum() * 0.0
        ids = self._visible_gaussian_ids_from_info(info)
        n_gauss = int(self.splats["means3d"].shape[0])
        if ids is None or ids.numel() == 0 or n_gauss == 0:
            return {
                "loss": zero,
                "raw": zero.detach(),
                "actual_weight_factor": torch.tensor(0.0, device=device, dtype=dtype),
                "view_reliability": torch.tensor(0.0, device=device, dtype=dtype),
                "view_risk": torch.tensor(0.0, device=device, dtype=dtype),
                "tiny_threshold": torch.tensor(0.0, device=device, dtype=dtype),
                "visible_count": torch.tensor(0.0, device=device, dtype=dtype),
                "tiny_opaque_ratio": torch.tensor(0.0, device=device, dtype=dtype),
            }
        ids = ids[(ids >= 0) & (ids < n_gauss)]
        if ids.numel() == 0:
            return {
                "loss": zero,
                "raw": zero.detach(),
                "actual_weight_factor": torch.tensor(0.0, device=device, dtype=dtype),
                "view_reliability": torch.tensor(0.0, device=device, dtype=dtype),
                "view_risk": torch.tensor(0.0, device=device, dtype=dtype),
                "tiny_threshold": torch.tensor(0.0, device=device, dtype=dtype),
                "visible_count": torch.tensor(0.0, device=device, dtype=dtype),
                "tiny_opaque_ratio": torch.tensor(0.0, device=device, dtype=dtype),
            }

        max_vis = int(getattr(self.cfg, "fr_gec_opa_max_visible_gaussians", 0))
        if max_vis > 0 and ids.numel() > max_vis:
            # Deterministic subsampling keeps runtime stable without randomness.
            stride = max(1, int(ids.numel() // max_vis))
            ids = ids[::stride][:max_vis]

        scales = torch.exp(self.splats["scales"])[ids]
        opacities = torch.sigmoid(self.splats["opacities"])[ids]
        scale_geo = torch.clamp(scales.prod(dim=-1), min=1e-30).pow(1.0 / 3.0)
        tiny_thr = torch.quantile(
            scale_geo.detach(),
            float(getattr(self.cfg, "fr_gec_opa_tiny_scale_quantile", 0.10)),
        ).clamp_min(1e-8)
        sigma = (tiny_thr * float(getattr(self.cfg, "fr_gec_opa_sigma_factor", 4.0))).clamp_min(1e-8)

        # Smooth tiny-opaque risk: small scale receives high weight; large scale fades out.
        opacity_power = float(getattr(self.cfg, "fr_gec_opa_opaque_power", 2.0))
        raw_risk = opacities.clamp(0.0, 1.0).pow(opacity_power) * torch.exp(-scale_geo / sigma)
        raw_loss = raw_risk.mean()
        raw_loss = torch.clamp(raw_loss, max=float(getattr(self.cfg, "fr_gec_opa_loss_clip", 1.0)))

        # View reliability is computed from qtable/frequency statistics.  Since its absolute
        # range is narrow, map it to a soft risk through a user-controlled interval.
        try:
            view_rel = float(self._view_dct_reliability_np(jpeg_quality))
        except Exception:
            view_rel = 0.5
        if bool(getattr(self.cfg, "fr_gec_opa_use_view_reliability", True)):
            r_low = float(getattr(self.cfg, "fr_gec_opa_reliability_low", 0.40))
            r_high = float(getattr(self.cfg, "fr_gec_opa_reliability_high", 0.55))
            view_risk = (r_high - view_rel) / max(1e-6, r_high - r_low)
            view_risk = max(0.0, min(1.0, view_risk))
        else:
            view_risk = 1.0
        gate = float(dct_gate_value) if bool(getattr(self.cfg, "fr_gec_opa_use_dct_gate", True)) else 1.0
        actual = max(0.0, min(1.0, view_risk * gate))
        loss = raw_loss * actual

        tiny_mask = scale_geo <= tiny_thr
        opaque_mask = opacities >= float(getattr(self.cfg, "gaussian_diag_opaque_threshold", 0.50))
        tiny_opaque_ratio = (tiny_mask & opaque_mask).float().mean() if ids.numel() > 0 else raw_loss.detach() * 0.0

        return {
            "loss": loss,
            "raw": raw_loss.detach(),
            "actual_weight_factor": torch.tensor(float(actual), device=device, dtype=dtype),
            "view_reliability": torch.tensor(float(view_rel), device=device, dtype=dtype),
            "view_risk": torch.tensor(float(view_risk), device=device, dtype=dtype),
            "tiny_threshold": tiny_thr.detach(),
            "visible_count": torch.tensor(float(ids.numel()), device=device, dtype=dtype),
            "tiny_opaque_ratio": tiny_opaque_ratio.detach(),
        }

    @torch.no_grad()
    def eval_gaussian_diagnostics(self, step: int):
        """Post-hoc Gaussian-level diagnostics for the paper's FR-GEC module.

        The routine renders a selected split from a trained checkpoint, collects
        visible Gaussian IDs, projects view-level compression/DCT reliability to
        those Gaussians, and reports representation-level statistics. It never
        back-propagates and never changes Gaussian parameters.
        """
        cfg = self.cfg
        device = self.device
        split = str(getattr(cfg, "gaussian_diag_eval_split", "train")).lower()
        if split == "val":
            dataset = self.valset
        else:
            dataset = self.trainset
            split = "train"

        loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=1)
        max_batches = int(getattr(cfg, "gaussian_diag_eval_max_batches", 0))
        n_gauss = int(self.splats["means3d"].shape[0])
        rel_sum = torch.zeros(n_gauss, dtype=torch.float64)
        vis_sum = torch.zeros(n_gauss, dtype=torch.float64)
        vis_count = torch.zeros(n_gauss, dtype=torch.float64)
        bbe_vals: List[float] = []
        view_rel_vals: List[float] = []
        n_done = 0

        print(f"Running post-hoc Gaussian diagnostics on split={split}...")
        for bi, data in enumerate(tqdm.tqdm(loader, desc="Gaussian diagnostics")):
            if max_batches > 0 and bi >= max_batches:
                break
            camtoworlds = data["camtoworld"].to(device)
            Ks = data["K"].to(device)
            pixels = data["image"].to(device) / 255.0
            image_ids = data.get("image_id", None)
            if image_ids is not None:
                image_ids = image_ids.to(device)
            height, width = pixels.shape[1:3]

            renders, _, info = self.rasterize_splats(
                camtoworlds=camtoworlds,
                Ks=Ks,
                width=width,
                height=height,
                sh_degree=cfg.sh_degree,
                near_plane=cfg.near_plane,
                far_plane=cfg.far_plane,
                render_mode="RGB",
            )
            colors = renders[..., :3] if renders.shape[-1] == 4 else renders
            colors = torch.clamp(colors, 0.0, 1.0)

            jpeg_quality = cfg.jpeg_quality
            if cfg.use_jpeg_table_quality and image_ids is not None and split == "train":
                qualities = []
                for ii in range(image_ids.shape[0]):
                    train_idx = int(image_ids[ii].item())
                    parser_idx = self.trainset.indices[train_idx]
                    image_path = self.parser.image_paths[parser_idx]
                    q = self._get_jpeg_quality_from_path(image_path)
                    if q is None:
                        q = cfg.jpeg_quality
                    qualities.append(q)
                jpeg_quality = qualities[0] if len(qualities) == 1 else float(np.mean(qualities))
            view_rel = float(self._view_dct_reliability_np(jpeg_quality))
            view_rel_vals.append(view_rel)

            ids = None
            weights = None
            if self.cfg.packed and info.get("gaussian_ids", None) is not None:
                ids = info["gaussian_ids"].detach().long().cpu()
                weights = torch.ones_like(ids, dtype=torch.float64)
            else:
                radii = info.get("radii", None)
                if radii is not None:
                    r = radii.detach()
                    if r.dim() == 2:
                        r = r[0]
                    visible = r > 0
                    ids = torch.where(visible)[0].detach().long().cpu()
                    if bool(getattr(cfg, "gaussian_diag_weight_by_radius", True)):
                        weights = r[visible].detach().float().cpu().double().clamp_min(1.0)
                    else:
                        weights = torch.ones_like(ids, dtype=torch.float64)
            if ids is not None and ids.numel() > 0:
                valid = (ids >= 0) & (ids < n_gauss)
                ids = ids[valid]
                weights = weights[valid]
                rel_sum.index_add_(0, ids, weights * view_rel)
                vis_sum.index_add_(0, ids, weights)
                vis_count.index_add_(0, ids, torch.ones_like(weights))

            if bool(getattr(cfg, "gaussian_diag_compute_bbe", True)):
                try:
                    bbe_vals.append(float(_block_artifact_loss(colors, int(cfg.block_size), 1.0).detach().cpu().item()))
                except Exception:
                    pass
            n_done += 1

        scales = torch.exp(self.splats["scales"].detach()).cpu().float()
        opacities = torch.sigmoid(self.splats["opacities"].detach()).cpu().float()
        scale_geo = torch.clamp(scales.prod(dim=-1), min=1e-30).pow(1.0 / 3.0)
        anisotropy = scales.max(dim=-1).values / scales.min(dim=-1).values.clamp_min(1e-8)

        visible_mask = vis_sum > 0
        reliability = torch.zeros(n_gauss, dtype=torch.float64)
        reliability[visible_mask] = rel_sum[visible_mask] / vis_sum[visible_mask].clamp_min(1e-12)
        vis_rel = reliability[visible_mask].float()

        def _safe_mean(x, mask):
            if mask.sum().item() == 0:
                return 0.0
            return float(x[mask].float().mean().item())

        if vis_rel.numel() > 0:
            low_q = float(getattr(cfg, "gaussian_diag_low_rel_quantile", 0.30))
            high_q = float(getattr(cfg, "gaussian_diag_high_rel_quantile", 0.70))
            low_thr = float(torch.quantile(vis_rel, low_q).item())
            high_thr = float(torch.quantile(vis_rel, high_q).item())
            tiny_thr = float(torch.quantile(scale_geo[visible_mask], float(getattr(cfg, "gaussian_diag_tiny_scale_quantile", 0.10))).item())
        else:
            low_thr = high_thr = tiny_thr = 0.0

        low_mask = visible_mask & (reliability.float() <= low_thr)
        high_mask = visible_mask & (reliability.float() >= high_thr)
        tiny_mask = scale_geo <= tiny_thr
        opaque_mask = opacities >= float(getattr(cfg, "gaussian_diag_opaque_threshold", 0.50))
        aniso_thr = float(getattr(cfg, "gaussian_diag_aniso_threshold", 10.0))
        high_aniso_mask = anisotropy >= aniso_thr
        togr_num = (low_mask & tiny_mask & opaque_mask).sum().item()
        togr_den = max(1, int(low_mask.sum().item()))
        hogr_num = (high_mask & tiny_mask & opaque_mask).sum().item()
        hogr_den = max(1, int(high_mask.sum().item()))

        summary = {
            "gauss_diag_eval_batches": float(n_done),
            "gauss_diag_eval_split": split,
            "num_GS": float(n_gauss),
            "visible_gaussian_ratio": float(visible_mask.float().mean().item()) if n_gauss > 0 else 0.0,
            "visible_gaussian_count": float(visible_mask.sum().item()),
            "mean_visibility_count": _safe_mean(vis_count.float(), visible_mask),
            "mean_reliability_visible": float(vis_rel.mean().item()) if vis_rel.numel() > 0 else 0.0,
            "low_reliability_threshold": float(low_thr),
            "high_reliability_threshold": float(high_thr),
            "tiny_scale_threshold": float(tiny_thr),
            "low_rel_count": float(low_mask.sum().item()),
            "high_rel_count": float(high_mask.sum().item()),
            "low_rel_mean_scale": _safe_mean(scale_geo, low_mask),
            "high_rel_mean_scale": _safe_mean(scale_geo, high_mask),
            "low_rel_mean_opacity": _safe_mean(opacities, low_mask),
            "high_rel_mean_opacity": _safe_mean(opacities, high_mask),
            "low_rel_mean_anisotropy": _safe_mean(anisotropy, low_mask),
            "high_rel_mean_anisotropy": _safe_mean(anisotropy, high_mask),
            "TOGR": float(togr_num / togr_den),
            "HOGR": float(hogr_num / hogr_den),
            "TOGR_minus_HOGR": float(togr_num / togr_den) - float(hogr_num / hogr_den),
            "low_rel_high_aniso_ratio": float(((low_mask & high_aniso_mask).sum().item()) / max(1, int(low_mask.sum().item()))),
            "global_mean_scale": float(scale_geo.mean().item()) if n_gauss > 0 else 0.0,
            "global_mean_opacity": float(opacities.mean().item()) if n_gauss > 0 else 0.0,
            "global_mean_anisotropy": float(anisotropy.mean().item()) if n_gauss > 0 else 0.0,
            "render_BBE": float(sum(bbe_vals) / len(bbe_vals)) if bbe_vals else 0.0,
        }

        os.makedirs(self.stats_dir, exist_ok=True)
        out_path = f"{self.stats_dir}/gauss_diag_step{step:04d}.json"
        with open(out_path, "w") as f:
            json.dump(summary, f, indent=2)
        print("Gaussian diagnostics:", summary)
        print(f"Gaussian diagnostics saved to {out_path}")
        return summary


    @torch.no_grad()
    def eval_dct_diagnostics(self, step: int):
        """Post-hoc DCT diagnostics for a trained checkpoint.

        This routine is intentionally separated from the training loop. It renders
        the selected split and computes the same JPEG-native DCT diagnostic
        statistics without creating gradients and without changing densification,
        optimizer state, or training trajectories.
        """
        cfg = self.cfg
        device = self.device
        split = str(getattr(cfg, "dct_diag_eval_split", "train")).lower()
        if split == "val":
            dataset = self.valset
        else:
            dataset = self.trainset
            split = "train"

        loader = torch.utils.data.DataLoader(
            dataset, batch_size=1, shuffle=False, num_workers=1
        )
        max_batches = int(getattr(cfg, "dct_diag_eval_max_batches", 0))
        acc: Dict[str, List[float]] = {}
        n_done = 0
        print(f"Running post-hoc DCT diagnostics on split={split}...")
        for bi, data in enumerate(tqdm.tqdm(loader, desc="DCT diagnostics")):
            if max_batches > 0 and bi >= max_batches:
                break
            camtoworlds = data["camtoworld"].to(device)
            Ks = data["K"].to(device)
            pixels = data["image"].to(device) / 255.0
            image_ids = data.get("image_id", None)
            if image_ids is not None:
                image_ids = image_ids.to(device)
            height, width = pixels.shape[1:3]

            renders, _, _ = self.rasterize_splats(
                camtoworlds=camtoworlds,
                Ks=Ks,
                width=width,
                height=height,
                sh_degree=cfg.sh_degree,
                near_plane=cfg.near_plane,
                far_plane=cfg.far_plane,
                render_mode="RGB",
            )
            if renders.shape[-1] == 4:
                colors = renders[..., :3]
            else:
                colors = renders
            colors = torch.clamp(colors, 0.0, 1.0)

            jpeg_quality = cfg.jpeg_quality
            if cfg.use_jpeg_table_quality and image_ids is not None and split == "train":
                qualities = []
                for ii in range(image_ids.shape[0]):
                    train_idx = int(image_ids[ii].item())
                    parser_idx = self.trainset.indices[train_idx]
                    image_path = self.parser.image_paths[parser_idx]
                    q = self._get_jpeg_quality_from_path(image_path)
                    if q is None:
                        q = cfg.jpeg_quality
                    qualities.append(q)
                jpeg_quality = qualities[0] if len(qualities) == 1 else torch.tensor(qualities, device=device, dtype=pixels.dtype)

            codec_colors = colors
            if self.diffjpeg is not None:
                clean_nchw = colors.permute(0, 3, 1, 2)
                artifact_residual = self.residual_net(clean_nchw)
                degraded_pre = clean_nchw + artifact_residual
                codec_nchw, _ = self._diffjpeg_with_quality_interval(
                    degraded_pre, jpeg_quality
                )
                codec_colors = codec_nchw.permute(0, 2, 3, 1)
            stats = self._compute_dct_diagnostics(codec_colors, pixels, jpeg_quality)
            for k, v in stats.items():
                try:
                    acc.setdefault(k, []).append(float(v))
                except Exception:
                    pass
            n_done += 1

        summary = {k: (sum(v) / len(v) if len(v) else 0.0) for k, v in acc.items()}
        summary["dct_diag_eval_batches"] = float(n_done)
        summary["dct_diag_eval_split"] = split
        os.makedirs(self.stats_dir, exist_ok=True)
        out_path = f"{self.stats_dir}/dct_diag_step{step:04d}.json"
        with open(out_path, "w") as f:
            json.dump(summary, f, indent=2)
        print("DCT diagnostics:", summary)
        print(f"DCT diagnostics saved to {out_path}")
        return summary

    @torch.no_grad()
    def _viewer_render_fn(
        self, camera_state: nerfview.CameraState, img_wh: Tuple[int, int]
    ):
        """Callable function for the viewer."""
        W, H = img_wh
        c2w = camera_state.c2w
        K = camera_state.get_K(img_wh)
        c2w = torch.from_numpy(c2w).float().to(self.device)
        K = torch.from_numpy(K).float().to(self.device)

        render_colors, _, _ = self.rasterize_splats(
            camtoworlds=c2w[None],
            Ks=K[None],
            width=W,
            height=H,
            sh_degree=self.cfg.sh_degree,  # active all SH degrees
            radius_clip=3.0,  # skip GSs that have small image radius (in pixels)
        )  # [1, H, W, 3]
        return render_colors[0].cpu().numpy()


def main(cfg: Config):
    runner = Runner(cfg)

    if cfg.ckpt is not None:
        # run eval / post-hoc diagnostics only
        ckpt = torch.load(cfg.ckpt, map_location=runner.device)
        for k in runner.splats.keys():
            runner.splats[k].data = ckpt["splats"][k]
        if bool(getattr(cfg, "dct_diag_eval_only", False)):
            runner.eval_dct_diagnostics(step=ckpt["step"])
        elif bool(getattr(cfg, "gaussian_diag_eval_only", False)):
            runner.eval_gaussian_diagnostics(step=ckpt["step"])
        else:
            runner.eval(step=ckpt["step"])
            runner.render_traj(step=ckpt["step"])
    else:
        runner.train()

    if not cfg.disable_viewer:
        print("Viewer running... Ctrl+C to exit.")
        time.sleep(1000000)


if __name__ == "__main__":
    cfg = tyro.cli(Config)
    cfg.adjust_steps(cfg.steps_scaler)
    main(cfg)
