"""Pillow renderers for spatial patch features."""

import torch
from PIL import Image, ImageDraw, ImageFont


def rgb_feature_image(rgb):
    """Convert a normalized [rows, columns, 3] tensor to an RGB image."""
    pixels = rgb.detach().cpu().clamp(0, 1).mul(255).round().to(torch.uint8)
    return Image.fromarray(pixels.numpy())


def reshape_patch_features(features, rows, columns):
    """Restore the encoder's row-major patch layout."""
    if features.ndim != 2 or features.shape[0] != rows * columns:
        raise ValueError("Patch features must have one row per grid cell")
    return features.reshape(rows, columns, features.shape[1])


def resize_pca_map(pca_image, size):
    return pca_image.resize(size, Image.Resampling.NEAREST)


def overlay_pca(input_image, pca_image, alpha):
    return Image.blend(input_image, resize_pca_map(pca_image, input_image.size), alpha)


def draw_patch_grid(input_image, patch_size):
    """Draw patch boundaries on a copy of the model input."""
    grid = input_image.copy()
    draw = ImageDraw.Draw(grid)
    width, height = grid.size
    for x in range(patch_size, width, patch_size):
        draw.line((x, 0, x, height - 1), fill="white")
    for y in range(patch_size, height, patch_size):
        draw.line((0, y, width - 1, y), fill="white")
    draw.rectangle((0, 0, width - 1, height - 1), outline="white")
    return grid


def comparison_image(rows):
    """Compose one labeled row per input, with four equal-sized panels."""
    headings = ("Model input", "Patch grid", "Joint PCA RGB", "PCA overlay")
    width, height = rows[0][1][0].size
    margin, gap, label_height = 12, 10, 26
    font = ImageFont.load_default(size=16)
    row_height = label_height + height + gap
    canvas_width = max(
        2 * margin + 4 * width + 3 * gap,
        2 * margin + max(int(font.getlength(label)) + 1 for label, _ in rows),
    )
    canvas = Image.new("RGB", (canvas_width, 2 * margin + label_height + len(rows) * row_height), "#17202a")
    draw = ImageDraw.Draw(canvas)
    for column, heading in enumerate(headings):
        draw.text((margin + column * (width + gap), margin), heading, font=font, fill="white")
    for index, (label, images) in enumerate(rows):
        y = margin + label_height + index * row_height
        draw.text((margin, y), label, font=font, fill="white")
        for column, panel in enumerate(images):
            canvas.paste(panel, (margin + column * (width + gap), y + label_height))
    return canvas

