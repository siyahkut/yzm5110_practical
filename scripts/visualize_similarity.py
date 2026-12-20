"""Visualize directional similarity for a selected DINOv3 patch or region."""

import argparse
import hashlib
import json
from time import perf_counter

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from five_s_assist.analysis.similarity import (
    get_patch_vector,
    get_region_vector,
    patch_similarity,
    similarity_to_grid,
)
from five_s_assist.analysis.visualization import draw_patch_grid, resize_pca_map, rgb_feature_image
from five_s_assist.encoders.visual_encoder import VisualEncoder
from five_s_assist.paths import ROOT, repo_path
from visualize_pca import extract_patches, write_output

PNG_NAMES = (
    "reference_image.png", "reference_grid.png", "reference_selection.png", "target_image.png",
    "similarity_heatmap.png", "similarity_overlay.png", "top_k_matches.png", "comparison.png",
)
INTERPRETATION = (
    "Cosine similarity measures directional similarity in the pretrained visual feature space. "
    "It is not a calibrated probability, semantic object label or 5S compliance score."
)


def patch_box(region, patch_size):
    row_start, row_end, col_start, col_end = region
    return (col_start * patch_size, row_start * patch_size,
            col_end * patch_size - 1, row_end * patch_size - 1)


def highlight_selection(image, region, patch_size):
    selection = image.copy()
    draw = ImageDraw.Draw(selection)
    box = patch_box(region, patch_size)
    draw.rectangle(box, outline="black", width=4)
    draw.rectangle(box, outline="#ffe45e", width=2)
    return selection


def cosine_colors(scores):
    """Use fixed blue, near-white and red anchors at cosine -1, 0 and +1."""
    blue = scores.new_tensor([0x22, 0x49, 0xa0]) / 255
    neutral = scores.new_tensor([0xf6, 0xf5, 0xf0]) / 255
    red = scores.new_tensor([0xb4, 0x22, 0x2c]) / 255
    weights = scores.clamp(-1, 1).unsqueeze(-1)
    return neutral + (-weights).clamp_min(0) * (blue - neutral) + weights.clamp_min(0) * (red - neutral)


def add_legend(heatmap):
    width, height = heatmap.size
    panel = Image.new("RGB", (width, height + 61), "#17202a")
    panel.paste(heatmap, (0, 0))
    left, bar_width = 18, width - 36
    gradient = torch.linspace(-1, 1, bar_width).unsqueeze(0)
    bar = rgb_feature_image(cosine_colors(gradient)).resize((bar_width, 12), Image.Resampling.NEAREST)
    panel.paste(bar, (left, height + 9))
    draw = ImageDraw.Draw(panel)
    font = ImageFont.load_default(size=12)
    for index, label in enumerate(("-1.0", "-0.5", "0.0", "+0.5", "+1.0")):
        x = left + round(index * (bar_width - 1) / 4)
        draw.line((x, height + 21, x, height + 24), fill="white")
        draw.text((x, height + 25), label, anchor="mt", font=font, fill="white")
    draw.text((width // 2, height + 42), "Cosine similarity", anchor="mt", font=font, fill="white")
    return panel


def rank_matches(score_grid, limit, excluded_region):
    height, width = score_grid.shape
    eligible = torch.ones((height, width), dtype=torch.bool, device=score_grid.device)
    if excluded_region is not None:
        r0, r1, c0, c1 = excluded_region
        eligible[r0:r1, c0:c1] = False
    indices = eligible.flatten().nonzero().flatten()
    flat_scores = score_grid.flatten()
    order = flat_scores[indices].argsort(descending=True, stable=True)[:limit]
    matches = []
    for rank, index in enumerate(indices[order].tolist(), 1):
        row, col = divmod(index, width)
        matches.append({"rank": rank, "row": row, "col": col, "similarity": flat_scores[index].item()})
    return matches


def render_matches(target, matches, patch_size):
    width, height = target.size
    font = ImageFont.load_default(size=13)
    rank_font = ImageFont.load_default(size=9)
    # Wrap the list into columns so every requested match has its numerical score.
    rows_per_column = max(1, (height - 34) // 17)
    columns = max(1, (len(matches) + rows_per_column - 1) // rows_per_column)
    panel = Image.new("RGB", (width + 184 * columns, height), "#17202a")
    panel.paste(target, (0, 0))
    draw = ImageDraw.Draw(panel)
    draw.text((width + 10, 8), "Rank   (row, col)     Cosine", font=font, fill="white")
    if not matches:
        draw.text((width + 10, 30), "No eligible patches", font=font, fill="white")
    for match in matches:
        row, col, rank = match["row"], match["col"], match["rank"]
        box = patch_box((row, row + 1, col, col + 1), patch_size)
        draw.rectangle(box, outline="#ffe45e", width=2)
        draw.text((box[0] + 1, box[1] + 1), str(rank), font=rank_font,
                  fill="white", stroke_width=1, stroke_fill="black")
        column, line = divmod(rank - 1, rows_per_column)
        label = f"{rank:>3}    ({row:>2}, {col:>2})    {match['similarity']:+.5f}"
        draw.text((width + 10 + 184 * column, 28 + 17 * line), label, font=font, fill="white")
    return panel


def compose_comparison(panel_rows, details):
    margin, gap, label_height = 12, 10, 24
    font = ImageFont.load_default(size=15)
    row_widths = [sum(image.width for _, image in row) + gap * (len(row) - 1) for row in panel_rows]
    row_heights = [max(image.height for _, image in row) + label_height + gap for row in panel_rows]
    text_width = max(int(font.getlength(line)) + 1 for line in details)
    canvas = Image.new("RGB", (2 * margin + max(text_width, *row_widths),
                              2 * margin + len(details) * label_height + sum(row_heights)), "#17202a")
    draw = ImageDraw.Draw(canvas)
    y = margin
    for line in details:
        draw.text((margin, y), line, font=font, fill="white")
        y += label_height
    for row, row_height in zip(panel_rows, row_heights):
        x = margin
        for label, image in row:
            draw.text((x, y), label, font=font, fill="white")
            canvas.paste(image, (x, y + label_height))
            x += image.width + gap
        y += row_height
    return canvas


def weight_hash(model_path):
    weights = repo_path(model_path) / "model.safetensors"
    if not weights.is_file():
        return None
    digest = hashlib.sha256()
    with weights.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-image", required=True)
    parser.add_argument("--target-image")
    parser.add_argument("--image-size", type=int, choices=(224, 448, 512), default=448)
    parser.add_argument("--patch-row", type=int)
    parser.add_argument("--patch-col", type=int)
    parser.add_argument("--region", type=int, nargs=4, metavar=("ROW_START", "ROW_END", "COL_START", "COL_END"))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--alpha", type=float, default=0.45)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    row, col = args.patch_row, args.patch_col
    if args.region is None:
        if row is None or col is None or min(row, col) < 0:
            parser.error("Supply both --patch-row and --patch-col as zero-based nonnegative integers")
        region = (row, row + 1, col, col + 1)
    else:
        if row is not None or col is not None:
            parser.error("Use --region or --patch-row and --patch-col")
        region = tuple(args.region)
        r0, r1, c0, c1 = region
        if not (0 <= r0 < r1 and 0 <= c0 < c1):
            parser.error("--region must be nonempty with zero-based coordinates and exclusive ends")
    if not 0 <= args.alpha <= 1 or args.top_k < 1:
        parser.error("--alpha must be in [0, 1] and --top-k must be positive")
    if not args.output_dir:
        parser.error("--output-dir must be nonempty")

    paths = {}
    try:
        reference = repo_path(args.reference_image)
        target = repo_path(args.target_image) if args.target_image is not None else reference
        for image_path in (reference, target):
            if not image_path.is_file():
                parser.error(f"Image does not exist: {image_path.relative_to(ROOT).as_posix()}")
        same_image = reference.samefile(target)
        output = repo_path(args.output_dir)
        if output.exists() and (not output.is_dir() or (not args.overwrite and any(output.iterdir()))):
            parser.error("Use an empty output directory or pass --overwrite for an existing directory")
        for name in (*PNG_NAMES, "similarity_scores.npy", "metadata.json"):
            path = output / name
            if path.resolve() != path or path in (reference, target) or path.is_dir():
                parser.error(f"Unsafe output path: {path.relative_to(ROOT).as_posix()}")
            paths[name] = path
    except (OSError, ValueError) as error:
        parser.error(str(error))

    torch.set_float32_matmul_precision("highest")
    config = json.loads(repo_path("configs/encoders.json").read_text(encoding="utf-8"))["visual"]
    encoder = VisualEncoder(config["model_path"], image_size=args.image_size)
    info = encoder.get_info()
    if info["model_type"] != "dinov3_vit" or not info["frozen"] or encoder.model.training:
        raise RuntimeError("Expected a frozen DINOv3 ViT encoder in evaluation mode")
    if region[1] > encoder.grid_size or region[3] > encoder.grid_size:
        parser.error(f"Query must be inside the {encoder.grid_size} x {encoder.grid_size} grid")
    print(json.dumps(info, indent=2))

    print(f"Extracting reference features: {reference.relative_to(ROOT).as_posix()}", flush=True)
    reference_patches, reference_image, reference_info = extract_patches(encoder, reference)
    if same_image:
        target_patches, target_image, target_info = reference_patches, reference_image, reference_info
    else:
        print(f"Extracting target features: {target.relative_to(ROOT).as_posix()}", flush=True)
        target_patches, target_image, target_info = extract_patches(encoder, target)
    reference_grid = reference_patches.reshape(*reference_info["patch_grid_hw"], -1)
    start = perf_counter()
    if args.region is None:
        query = get_patch_vector(reference_grid, row, col)
        query_type, query_coords = "patch", {"row": row, "col": col}
    else:
        query = get_region_vector(reference_grid, *region)
        query_type = "region"
        query_coords = dict(zip(("row_start", "row_end", "col_start", "col_end"), region))
    scores = patch_similarity(query, target_patches)
    score_grid = similarity_to_grid(scores, *target_info["patch_grid_hw"])
    similarity_ms = (perf_counter() - start) * 1000
    matches = rank_matches(score_grid, args.top_k, region if same_image else None)
    print(f"Similarity grid {tuple(score_grid.shape)} on {score_grid.device}, {len(matches)} ranked patches")

    heatmap = resize_pca_map(rgb_feature_image(cosine_colors(score_grid)), target_image.size)
    with_legend = add_legend(heatmap)
    overlay = Image.blend(target_image, heatmap, args.alpha)
    selection = highlight_selection(reference_image, region, encoder.patch_size)
    ranked = render_matches(target_image, matches, encoder.patch_size)
    grid_h, grid_w = score_grid.shape
    selected = ", ".join(f"{key}={value}" for key, value in query_coords.items())
    comparison = compose_comparison(
        ((("Reference selection", selection), ("Target input", target_image), ("Cosine heatmap", with_legend)),
         (("Similarity overlay", overlay), ("Top-k patches", ranked))),
        (f"{config['name']}  |  Input {target_image.width} x {target_image.height}  |  Grid {grid_h} x {grid_w}",
         f"Reference: {reference.name}  |  Target: {target.name}",
         f"Query {query_type}: {selected}"),
    )
    panels = (reference_image, draw_patch_grid(reference_image, encoder.patch_size), selection,
              target_image, with_legend, overlay, ranked, comparison)
    processor = encoder.processor
    metadata = {
        "encoder_model_id": config["name"],
        "encoder_model_path": config["model_path"],
        "model_weights_sha256": weight_hash(config["model_path"]),
        "reference_image": reference.relative_to(ROOT).as_posix(),
        "target_image": target.relative_to(ROOT).as_posix(),
        "image_resolution_wh": target_image.size,
        "patch_size": encoder.patch_size,
        "reference_patch_grid_hw": reference_info["patch_grid_hw"],
        "target_patch_grid_hw": target_info["patch_grid_hw"],
        "embedding_dimension": target_patches.shape[-1],
        "query_type": query_type,
        "query_coordinates": query_coords,
        "coordinate_convention": "Zero-based row, column. Region end coordinates are exclusive.",
        "similarity_min": scores.min().item(),
        "similarity_max": scores.max().item(),
        "similarity_mean": scores.mean().item(),
        "similarity_std": scores.std(unbiased=False).item(),
        "similarity_color_scale": [-1, 1],
        "similarity_scores_layout": "2D target patch grid, row then column",
        "top_k_requested": args.top_k,
        "top_k_matches": matches,
        "same_image_query_excluded_from_top_k": same_image,
        "feature_extraction_ms": {
            "reference": reference_info["feature_extraction_ms"],
            "target": None if same_image else target_info["feature_extraction_ms"],
            "target_reused_reference_features": same_image,
        },
        "similarity_computation_ms": similarity_ms,
        "similarity_device": str(scores.device),
        "gpu_name": torch.cuda.get_device_name(encoder.device) if encoder.device.type == "cuda" else None,
        "pytorch_version": str(torch.__version__),
        "preprocessing": {
            "orientation": "EXIF transpose",
            "color": "RGB",
            "resize": "Bicubic square resize in VisualEncoder",
            "processor_resize": False,
            "processor_center_crop": False,
            "rescale_factor": processor.rescale_factor if processor.do_rescale else None,
            "image_mean": processor.image_mean if processor.do_normalize else None,
            "image_std": processor.image_std if processor.do_normalize else None,
        },
        "overlay_alpha": args.alpha,
        "interpretation": INTERPRETATION,
    }
    for name, image in zip(PNG_NAMES, panels):
        write_output(paths[name], lambda stream: image.save(stream, format="PNG"), args.overwrite)
    write_output(paths["similarity_scores.npy"],
                 lambda stream: np.save(stream, score_grid.numpy(), allow_pickle=False), args.overwrite)
    payload = (json.dumps(metadata, indent=2, allow_nan=False) + "\n").encode("utf-8")
    write_output(paths["metadata.json"], lambda stream: stream.write(payload), args.overwrite)
    for path in paths.values():
        print(path.relative_to(ROOT).as_posix())
    print("Similarity Visualization: SUCCESS")


if __name__ == "__main__":
    main()

