from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


INPUT = Path(r"C:\Users\32034\Desktop\_DSC8719.JPG")
OUTPUT_DIR = Path(r"C:\Users\32034\Desktop\ABCGS\output\dct_visualization")


def dct_matrix(size: int = 8) -> np.ndarray:
    matrix = np.zeros((size, size), dtype=np.float32)
    for u in range(size):
        alpha = np.sqrt(1.0 / size) if u == 0 else np.sqrt(2.0 / size)
        for x in range(size):
            matrix[u, x] = alpha * np.cos(np.pi * (2 * x + 1) * u / (2 * size))
    return matrix


def color_map(values: np.ndarray) -> np.ndarray:
    values = np.clip(values, 0.0, 1.0)
    stops = np.array(
        [
            [18, 24, 38],
            [32, 86, 131],
            [35, 145, 140],
            [139, 195, 74],
            [253, 231, 37],
        ],
        dtype=np.float32,
    )
    position = values * (len(stops) - 1)
    low = np.floor(position).astype(np.int32)
    high = np.minimum(low + 1, len(stops) - 1)
    weight = (position - low)[..., None]
    return ((1.0 - weight) * stops[low] + weight * stops[high]).astype(np.uint8)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rgb_image = Image.open(INPUT).convert("RGB")
    rgb = np.asarray(rgb_image, dtype=np.float32)

    # JPEG/BT.601 luminance in the full 8-bit range.
    y = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    y_u8 = np.clip(np.rint(y), 0, 255).astype(np.uint8)
    Image.fromarray(y_u8, mode="L").save(OUTPUT_DIR / "01_Y_channel.png")

    height, width = y.shape
    padded_height = ((height + 7) // 8) * 8
    padded_width = ((width + 7) // 8) * 8
    y_padded = np.pad(
        y,
        ((0, padded_height - height), (0, padded_width - width)),
        mode="edge",
    )

    grid = Image.fromarray(np.clip(np.rint(y_padded), 0, 255).astype(np.uint8), mode="L").convert("RGB")
    draw = ImageDraw.Draw(grid)
    for x in range(0, padded_width + 1, 8):
        color = (0, 220, 255) if x % 64 else (255, 190, 0)
        draw.line((x, 0, x, padded_height - 1), fill=color, width=1)
    for yy in range(0, padded_height + 1, 8):
        color = (0, 220, 255) if yy % 64 else (255, 190, 0)
        draw.line((0, yy, padded_width - 1, yy), fill=color, width=1)
    grid.save(OUTPUT_DIR / "02_Y_channel_8x8_blocks.png")
    zoom_left = min(max(0, padded_width // 2 - 80), padded_width - 160)
    zoom_top = min(max(0, padded_height // 2 - 80), padded_height - 160)
    grid.crop((zoom_left, zoom_top, zoom_left + 160, zoom_top + 160)).resize(
        (640, 640), Image.Resampling.NEAREST
    ).save(OUTPUT_DIR / "02b_Y_channel_8x8_blocks_zoom.png")

    blocks = (
        y_padded.reshape(padded_height // 8, 8, padded_width // 8, 8)
        .transpose(0, 2, 1, 3)
        .astype(np.float32)
    )
    centered = blocks - 128.0
    transform = dct_matrix(8)
    coefficients = np.einsum("ux,abyx,vy->abuv", transform, centered, transform)

    # Log magnitude makes weak AC coefficients visible without allowing DC to dominate.
    log_magnitude = np.log1p(np.abs(coefficients))
    scale = np.percentile(log_magnitude, 99.5)
    normalized = np.clip(log_magnitude / max(scale, 1e-6), 0.0, 1.0)
    dct_rgb = color_map(normalized)
    dct_mosaic = dct_rgb.transpose(0, 2, 1, 3, 4).reshape(padded_height, padded_width, 3)
    Image.fromarray(dct_mosaic).save(OUTPUT_DIR / "03_block_DCT_coefficients.png")

    mean_energy = np.mean(coefficients**2, axis=(0, 1))
    log_energy = np.log10(mean_energy + 1e-8)
    log_energy = (log_energy - log_energy.min()) / max(log_energy.max() - log_energy.min(), 1e-8)
    heat = Image.fromarray(color_map(log_energy)).resize((640, 640), Image.Resampling.NEAREST)
    heat_draw = ImageDraw.Draw(heat)
    for pos in range(0, 641, 80):
        heat_draw.line((pos, 0, pos, 639), fill=(240, 240, 240), width=2)
        heat_draw.line((0, pos, 639, pos), fill=(240, 240, 240), width=2)
    try:
        font = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 22)
        bold_font = ImageFont.truetype(r"C:\Windows\Fonts\arialbd.ttf", 25)
    except OSError:
        font = ImageFont.load_default()
        bold_font = font
    canvas = Image.new("RGB", (760, 730), (255, 255, 255))
    canvas.paste(heat, (80, 35))
    canvas_draw = ImageDraw.Draw(canvas)
    canvas_draw.text((80, 685), "u: horizontal frequency 0 -> 7", fill=(25, 35, 48), font=font)
    canvas_draw.text((10, 310), "v", fill=(25, 35, 48), font=bold_font)
    canvas_draw.text((12, 342), "0", fill=(25, 35, 48), font=font)
    canvas_draw.text((12, 625), "7", fill=(25, 35, 48), font=font)
    canvas.save(OUTPUT_DIR / "04_mean_DCT_energy_8x8.png")

    print(f"input={width}x{height}")
    print(f"padded={padded_width}x{padded_height}")
    print(f"blocks={(padded_width // 8)}x{(padded_height // 8)}")
    for output in sorted(OUTPUT_DIR.glob("*.png")):
        print(output)


if __name__ == "__main__":
    main()
