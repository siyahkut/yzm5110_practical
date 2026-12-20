"""Image validation and maps on the encoder's square, uncropped input."""

from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw, ImageOps


def decode(raw):
    if not raw or len(raw) > 16 * 1024**2:
        raise ValueError("image")
    with Image.open(BytesIO(raw), formats=["JPEG", "PNG"]) as image:
        if max(image.size) > 8192 or image.width * image.height > 20000000 or getattr(image, "is_animated", False):
            raise ValueError("image")
        return ImageOps.exif_transpose(image).convert("RGB")


def preview(image, grid=False):
    square = image.resize((448, 448), Image.Resampling.BICUBIC)
    if grid:
        draw = ImageDraw.Draw(square, "RGBA")
        for i in range(16, 448, 16):
            draw.line((0, i, 447, i), fill=(255, 255, 255, 140))
            draw.line((i, 0, i, 447), fill=(255, 255, 255, 140))
    return square


def maps(image, weights, head, opacity):
    if weights is None or weights.shape != (8, 784) or not np.isfinite(weights).all():
        raise ValueError("attention_error")
    values = (weights.mean(0) if head is None else weights[head]).reshape(28, 28)
    scale = (values - values.min()) / max(float(np.ptp(values)), 1e-12)
    intensity = Image.fromarray((scale * 255).astype("uint8")).resize(image.size, Image.Resampling.BILINEAR)
    heat = ImageOps.colorize(intensity, "#112447", "#fff373", mid="#eb5144")
    return heat, Image.blend(image, heat, opacity)
