import os
from typing import Dict, List

import numpy as np
from PIL import Image
from tqdm import tqdm


def allocate_counts_from_weights(num_images: int, weights: np.ndarray) -> List[int]:
    weights = np.asarray(weights, dtype=np.float64)
    if np.any(weights < 0):
        raise ValueError("weights must be non-negative")
    if weights.sum() <= 0:
        raise ValueError("weights sum must be positive")

    normalized = weights / weights.sum()
    raw_counts = normalized * num_images
    counts = np.floor(raw_counts).astype(int)

    remainder = num_images - int(counts.sum())
    if remainder > 0:
        frac = raw_counts - counts
        order = np.argsort(-frac)
        for idx in order[:remainder]:
            counts[idx] += 1

    return counts.tolist()


def interleave_qualities(quality_list: List[int], counts: List[int]) -> List[int]:
    remaining: Dict[int, int] = {
        quality: count for quality, count in zip(quality_list, counts) if count > 0
    }
    sequence: List[int] = []

    while remaining:
        current_round = []
        for quality in quality_list:
            if remaining.get(quality, 0) > 0:
                current_round.append(quality)

        for quality in current_round:
            sequence.append(quality)
            remaining[quality] -= 1
            if remaining[quality] == 0:
                del remaining[quality]

    return sequence


def build_quality_sequence(
    num_images: int,
    quality_list: List[int],
    distribution_mode: str = "uniform",
) -> List[int]:
    if not quality_list:
        raise ValueError("quality_list cannot be empty")

    mode = distribution_mode.lower()

    if mode == "uniform":
        counts = allocate_counts_from_weights(
            num_images,
            np.ones(len(quality_list), dtype=np.float64),
        )
    elif mode == "gaussian":
        # Sample a standard bell shape on 9 quality levels.
        positions = np.linspace(-2.0, 2.0, len(quality_list))
        weights = np.exp(-0.5 * positions ** 2)
        counts = allocate_counts_from_weights(num_images, weights)
    elif mode == "descending":
        # More images at 90, fewer at 10.
        weights = np.arange(len(quality_list), 0, -1, dtype=np.float64)
        counts = allocate_counts_from_weights(num_images, weights)
    else:
        raise ValueError(
            f"unsupported distribution_mode: {distribution_mode}. "
            "Choose from: uniform, gaussian, descending"
        )

    return interleave_qualities(quality_list, counts)


def batch_compress_images_mixed(
    input_folder: str,
    quality_list: List[int],
    output_root: str,
    distribution_mode: str = "uniform",
):
    if not os.path.exists(input_folder):
        raise ValueError(f"input folder does not exist: {input_folder}")

    os.makedirs(output_root, exist_ok=True)

    image_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".gif")
    image_files = [
        f for f in os.listdir(input_folder)
        if f.lower().endswith(image_extensions)
    ]
    image_files.sort()

    if not image_files:
        print(f"warning: no image files found in {input_folder}")
        return

    input_folder_name = os.path.basename(input_folder)
    output_folder = os.path.join(
        output_root,
        f"{input_folder_name}_compress_{distribution_mode}",
    )
    os.makedirs(output_folder, exist_ok=True)

    quality_sequence = build_quality_sequence(
        num_images=len(image_files),
        quality_list=quality_list,
        distribution_mode=distribution_mode,
    )

    quality_count = {q: 0 for q in quality_list}

    print(f"\n===== start mixed compression =====")
    print(f"input folder: {input_folder}")
    print(f"output folder: {output_folder}")
    print(f"distribution mode: {distribution_mode}")
    print(f"quality list: {quality_list}")
    print(f"num images: {len(image_files)}")

    for filename, quality in tqdm(
        list(zip(image_files, quality_sequence)),
        desc="compressing",
    ):
        input_path = os.path.join(input_folder, filename)
        output_path = os.path.join(output_folder, filename)

        try:
            with Image.open(input_path) as img:
                if img.mode in ("RGBA", "P", "LA"):
                    img = img.convert("RGB")
                img.save(output_path, "JPEG", quality=quality, optimize=True)
                quality_count[quality] += 1
        except Exception as e:
            print(f"failed to compress {filename}: {e}")

    print("\nquality distribution:")
    for q in quality_list:
        print(f"  quality {q}: {quality_count[q]} images")

    print(f"\nfinished. output folder: {output_folder}")


def compress_all_scenes_mixed(
    base_dir: str,
    quality_list: List[int],
    distribution_mode: str,
):
    scene_names = ["bicycle", "bonsai", "counter", "garden", "kitchen", "room", "stump"]

    print(f"start processing all 360_v2 scenes, mode={distribution_mode}")

    for scene in scene_names:
        input_folder = os.path.join(base_dir, scene, "images_8")
        output_root = os.path.join(base_dir, scene)

        print("\n========================================")
        print(f"scene: {scene}")

        batch_compress_images_mixed(
            input_folder=input_folder,
            quality_list=quality_list,
            output_root=output_root,
            distribution_mode=distribution_mode,
        )

    print(f"\nall scenes finished, mode={distribution_mode}")


if __name__ == "__main__":
    base_360v2_dir = "/data/cjh/ABCGS/Luminance-GS-main/Luminance-GS/examples/datasets/360_v2"
    quality_list = [90, 80, 70, 60, 50, 40, 30, 20, 10]
    distribution_modes = ["uniform", "gaussian", "descending"]

    for distribution_mode in distribution_modes:
        print("\n" + "=" * 60)
        print(f"running distribution mode: {distribution_mode}")
        print("=" * 60)
        compress_all_scenes_mixed(
            base_dir=base_360v2_dir,
            quality_list=quality_list,
            distribution_mode=distribution_mode,
        )
