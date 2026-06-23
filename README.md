# ABCGS

Official repository placeholder for **ABCGS: Artifact-Bounded Codec-aware Gaussian Splatting**.

> Status: this repository is currently kept **private** for AAAI submission preparation. It is structured as the future public code release, but the final paper link, BibTeX, license details, and cleaned training package will be updated before public release.

## Overview

ABCGS studies robust 3D Gaussian Splatting from JPEG-compressed observations. Instead of treating compressed images as clean supervision, the method aligns rendered views with the JPEG observation process and adds codec-aware frequency constraints.

The current training path contains four main components:

- **Codec-domain observation consistency**: render a clean 3DGS view, simulate JPEG degradation with differentiable JPEG, and compare the simulated compressed render with the input compressed image.
- **Low-Band Structural Anchor**: use the stable low-frequency DCT coefficients to preserve global luminance, layout, and structural geometry.
- **Quantization-Reliable DCT Reference**: use quantization-table-aware reliability weights to supervise frequency bands that remain trustworthy after JPEG compression.
- **FR-GEC**: map local frequency risk back to Gaussian primitives and regularize risky high-opacity / small-scale primitives.

## Method Figures

### DCT-domain constraint

![DCT-domain constraint](figures/ABCGS_DCT_constraint_mechanism_en.svg)

### FR-GEC path

![FR-GEC mechanism](figures/ABCGS_FR_GEC_mechanism_en.svg)

## Repository Contents

```text
ABCGS_current_validated.py        # current validated training script snapshot
abcgs.sh                          # example training script
abcgs_mix_ckpt.sh                 # mixed-compression training script
baseline_mix_gt_eval.sh           # baseline evaluation script
compress_mixed_distributions.py   # JPEG compression data utility
scripts/                          # paper figure and diagnostic scripts
figures/                          # selected mechanism figures
```

Large training outputs, downloaded papers, manuscript drafts, local temporary files, and datasets are intentionally excluded from Git.

## Environment

The code is based on PyTorch and 3D Gaussian Splatting tooling. The current local script expects external dependencies such as `gsplat` and a differentiable JPEG implementation. A cleaned installation script will be added before public release.

Minimal Python dependencies:

```bash
pip install -r requirements.txt
```

Expected external components:

- PyTorch with CUDA support
- gsplat-compatible rasterization backend
- differentiable JPEG module
- COLMAP / Mip-NeRF 360 style dataset loader

## Example Usage

The exact command depends on the local dataset and dependency layout. A typical training command follows this form:

```bash
python ABCGS_current_validated.py \
  --data_dir /path/to/dataset \
  --result_dir outputs/abcgs \
  --use_diffjpeg True \
  --use_dct_lowband_loss True \
  --use_dct_ref_loss True
```

## Release Plan

Before making the repository public:

- clean the dependency layout so a fresh clone can run;
- add a reproducible environment file;
- verify AAAI anonymity and public-release timing requirements;
- add final paper link and BibTeX;
- add detailed training and evaluation commands;
- audit third-party licenses.

## Citation

The citation entry will be updated after the paper metadata is finalized.

