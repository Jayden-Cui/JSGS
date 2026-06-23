<div align="center">

# ABCGS

### Artifact-Bounded Codec-aware Gaussian Splatting

**Training 3D Gaussian Splatting from JPEG-compressed observations with codec-domain supervision and reliable DCT constraints.**

[Method](#method-overview) | [Installation](#installation) | [Training](#training) | [Release Plan](#release-plan)

</div>

> **Private repository notice.** This repository is currently private for conference submission preparation. Public-facing claims, citation metadata, license terms, paper links, and visual assets will be added only after the corresponding official information is available.

## News

- **2026-06-23**: Private GitHub repository initialized to reserve the project page and prepare the official code release.
- Public code, final paper link, citation metadata, and reproducibility scripts will be added after the submission/review timing is confirmed.

## Method Overview

ABCGS addresses a practical failure mode in 3D Gaussian Splatting: training images are often JPEG-compressed, but standard reconstruction losses treat them as clean ground truth. This mismatch can push Gaussian primitives to fit compression artifacts instead of stable scene structure.

ABCGS builds a codec-aware training loop:

1. **Codec-domain observation consistency** aligns the rendered view with the observed JPEG image after differentiable JPEG simulation.
2. **Low-Band Structural Anchor** uses stable low-frequency DCT coefficients to preserve layout, luminance, and geometry.
3. **Quantization-Reliable DCT Reference** weights trustworthy frequency bands according to JPEG quantization reliability.
4. **FR-GEC** maps frequency-domain risk back to Gaussian primitives and regularizes risky high-opacity / tiny-scale Gaussians.

## Repository Layout

```text
ABCGS_current_validated.py        # current validated ABCGS training snapshot
abcgs.sh                          # example training command
abcgs_mix_ckpt.sh                 # mixed-compression training script
baseline_mix_gt_eval.sh           # baseline evaluation script
compress_mixed_distributions.py   # JPEG compression data utility
simple_trainer_3dgs.py            # baseline 3DGS trainer snapshot
colmap_mip360.py                  # Mip-NeRF 360 / COLMAP dataset helper
scripts/                          # figure and diagnostic scripts
```

Images, large datasets, checkpoints, experiment outputs, manuscript drafts, downloaded papers, and temporary files are intentionally excluded.

## Installation

The current private snapshot follows the local research environment. A clean installation script will be added before public release.

Minimal Python packages:

```bash
pip install -r requirements.txt
```

Expected external components:

- PyTorch with CUDA support
- gsplat-compatible rasterization backend
- differentiable JPEG module
- COLMAP / Mip-NeRF 360 style dataset loader

## Training

Example command:

```bash
python ABCGS_current_validated.py \
  --data_dir /path/to/dataset \
  --result_dir outputs/abcgs \
  --use_diffjpeg True \
  --use_dct_lowband_loss True \
  --use_dct_ref_loss True
```

The exact command depends on the local dataset structure and the installed 3DGS backend. Public release will include one-command scripts for standard scenes.

## Loss Structure

The recommended paper-level objective is:

```text
L_total =
  lambda_rec L_rec
  + lambda_obs L_obs
  + lambda_low(t) L_low
  + lambda_ref(t) L_ref
  + L_FR-GEC
```

where `L_obs` supervises codec-domain observation consistency, `L_low` anchors stable low-frequency structure, `L_ref` applies quantization-reliable DCT supervision, and `L_FR-GEC` regularizes Gaussian primitive capacity using local frequency risk.

## Release Plan

- [ ] Clean dependency layout for fresh clones.
- [ ] Add pinned environment file.
- [ ] Add smoke-test scene and expected metrics.
- [ ] Add training and evaluation scripts for public benchmarks.
- [ ] Add final paper link and citation only after official metadata is available.
- [ ] Audit third-party license compatibility.
- [ ] Switch repository visibility from private to public after policy/timing confirmation.

## Citation

Citation information will be added after the official paper metadata is available.
