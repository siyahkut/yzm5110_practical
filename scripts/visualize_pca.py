"""Render shared DINOv3 PCA colors for local pilot images."""

import argparse
import hashlib
import json
import os
from tempfile import NamedTemporaryFile
from time import perf_counter

import torch
from PIL import Image

from five_s_assist.analysis.pca import PCA, normalize_rgb
from five_s_assist.analysis.visualization import (
    comparison_image,
    draw_patch_grid,
    overlay_pca,
    reshape_patch_features,
    resize_pca_map,
    rgb_feature_image,
)
from five_s_assist.encoders.visual_encoder import VisualEncoder
from five_s_assist.paths import ROOT, repo_path

PILOT_IMAGES = [
    "data/pilot/workbench_01_compliant.jpg",
    "data/pilot/workbench_02_noncompliant.jpg",
    "data/pilot/workbench_03_occluded.jpg",
    "data/pilot/workbench_04_partial_view.jpg",
]
PANEL_NAMES = ("input.png", "patch_grid.png", "pca_rgb.png", "pca_overlay.png")


def restore_model_input(pixel_values, processor):
    """Undo the processor's intensity transforms, keeping its actual pixel geometry."""
    pixels = pixel_values.detach().cpu().float()
    if processor.do_normalize:
        mean = pixels.new_tensor(processor.image_mean).view(3, 1, 1)
        std = pixels.new_tensor(processor.image_std).view(3, 1, 1)
        pixels = pixels * std + mean
    if processor.do_rescale:
        pixels = pixels / (255 * processor.rescale_factor)
    else:
        pixels = pixels / 255
    return rgb_feature_image(pixels.permute(1, 2, 0))


def extract_patches(encoder, path):
    with Image.open(path) as image:
        original_size = image.size
        image.load()
        if encoder.device.type == "cuda":
            torch.cuda.synchronize(encoder.device)
        start = perf_counter()
        outputs = encoder.encode(image)
        if encoder.device.type == "cuda":
            torch.cuda.synchronize(encoder.device)
        elapsed_ms = (perf_counter() - start) * 1000

    patches = outputs["patch_tokens"][0].detach().cpu()
    model_input = restore_model_input(outputs["pixel_values"][0], encoder.processor)
    height, width = outputs["patch_grid"].shape[1:3]
    details = {
        "filename": path.name,
        "path": path.relative_to(ROOT).as_posix(),
        "original_dimensions_wh": original_size,
        "model_input_dimensions_wh": model_input.size,
        "patch_grid_hw": (height, width),
        "patch_count": patches.shape[0],
        "feature_extraction_ms": elapsed_ms,
    }
    return patches, model_input, details


def write_output(path, write, overwrite):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not overwrite:
        with path.open("xb") as stream:
            write(stream)
        return

    # Replace the individual output atomically without writing through existing links.
    stream = NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with stream:
            write(stream)
        os.replace(stream.name, path)
    finally:
        if os.path.exists(stream.name):
            os.unlink(stream.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", nargs="+", default=PILOT_IMAGES)
    parser.add_argument("--image-size", type=int, choices=(224, 448, 512), default=224)
    parser.add_argument("--output-dir", help="Repository-relative output directory")
    parser.add_argument("--alpha", type=float, default=0.45)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.alpha <= 1:
        parser.error("--alpha must be between 0 and 1")
    if args.output_dir == "":
        parser.error("--output-dir must be nonempty")

    try:
        paths = [repo_path(value) for value in args.images]
        output = repo_path(args.output_dir or f"results/visual_analysis/pca_{args.image_size}")
        missing = [path.relative_to(ROOT).as_posix() for path in paths if not path.is_file()]
        if missing:
            parser.error("Missing input images: " + ", ".join(missing))
        if output.exists() and not output.is_dir():
            parser.error("--output-dir must refer to a directory")
        if output.exists() and any(output.iterdir()) and not args.overwrite:
            parser.error("Output directory is not empty. Use --overwrite or choose another directory.")
        folders = [output / f"{index:02d}_{path.stem}" for index, path in enumerate(paths, 1)]
        targets = [folder / name for folder in folders for name in PANEL_NAMES]
        targets += [output / "comparison.png", output / "metadata.json"]
        for target in targets:
            if target.resolve() != target or target in paths or target.is_dir():
                parser.error(f"Unsafe output path: {target.relative_to(ROOT).as_posix()}")
    except (OSError, ValueError) as error:
        parser.error(str(error))

    config = json.loads(repo_path("configs/encoders.json").read_text(encoding="utf-8"))["visual"]
    encoder = VisualEncoder(config["model_path"], image_size=args.image_size)
    info = encoder.get_info()
    if info["model_type"] != "dinov3_vit" or not info["frozen"] or encoder.model.training:
        raise RuntimeError("Expected a frozen DINOv3 ViT encoder in evaluation mode")
    print(json.dumps(info, indent=2))
    model_weights = repo_path(config["model_path"]) / "model.safetensors"
    weight_hash = None
    if model_weights.is_file():
        digest = hashlib.sha256()
        with model_weights.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        weight_hash = digest.hexdigest()

    feature_sets, input_images, image_details = [], [], []
    for index, path in enumerate(paths, 1):
        print(f"Processing {index}/{len(paths)}: {path.relative_to(ROOT).as_posix()}", flush=True)
        patches, model_input, details = extract_patches(encoder, path)
        print(f"Patch tensor: {tuple(patches.shape)}")
        feature_sets.append(patches)
        input_images.append(model_input)
        image_details.append(details)

    combined = torch.cat(feature_sets)
    print(f"Combined feature matrix: {tuple(combined.shape)}", flush=True)
    pca = PCA(n_components=3)
    projected = pca.fit_transform(combined)
    print(f"PCA transformed: {tuple(projected.shape)}")
    ratios = pca.explained_variance_ratio.tolist()
    total_ratio = sum(ratios)
    for index, ratio in enumerate(ratios, 1):
        print(f"PC{index} explained variance ratio: {ratio:.6f}")
    print(f"Total explained variance ratio: {total_ratio:.6f}")
    rgb_sets = normalize_rgb(projected).split([patches.shape[0] for patches in feature_sets])

    rows = []
    for folder, model_input, details, rgb in zip(folders, input_images, image_details, rgb_sets):
        height, width = details["patch_grid_hw"]
        grid = reshape_patch_features(rgb, height, width)
        pca_image = rgb_feature_image(grid)
        panels = (
            model_input,
            draw_patch_grid(model_input, encoder.patch_size),
            resize_pca_map(pca_image, model_input.size),
            overlay_pca(model_input, pca_image, args.alpha),
        )
        for name, image in zip(PANEL_NAMES, panels):
            save_png(folder / name, image, args.overwrite)
        input_width, input_height = model_input.size
        label = f"{details['filename']}  |  Input {input_width} x {input_height}  |  Grid {height} x {width}"
        rows.append((label, panels))
        details["output_directory"] = folder.relative_to(ROOT).as_posix()

    processor = encoder.processor
    metadata = {
        "encoder_model": config["name"],
        "model_weights_sha256": weight_hash,
        "images": image_details,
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
        "patch_size": encoder.patch_size,
        "patch_count_per_image": image_details[0]["patch_count"],
        "hidden_dimension": combined.shape[1],
        "combined_feature_shape": list(combined.shape),
        "transformed_feature_shape": list(projected.shape),
        "explained_variance": pca.explained_variance.tolist(),
        "explained_variance_ratios": ratios,
        "total_explained_variance_ratio": total_ratio,
        "pca_device": str(projected.device),
        "encoder_device": str(encoder.device),
        "pytorch_version": str(torch.__version__),
        "gpu_name": torch.cuda.get_device_name(encoder.device) if encoder.device.type == "cuda" else None,
        "overlay_alpha": args.alpha,
        "timing_scope": "Synchronized encode call, including preprocessing and excluding file decode.",
        "interpretation": "Joint PCA colors describe relative visual feature representations; "
                          "they do not denote semantic classes or compliance scores.",
    }
    save_png(output / "comparison.png", comparison_image(rows), args.overwrite)
    metadata_path = output / "metadata.json"
    payload = (json.dumps(metadata, indent=2, allow_nan=False) + "\n").encode("utf-8")
    write_output(metadata_path, lambda stream: stream.write(payload), args.overwrite)
    print(metadata_path.relative_to(ROOT).as_posix())
    print("PCA Visualization: SUCCESS")


def save_png(path, image, overwrite):
    write_output(path, lambda stream: image.save(stream, format="PNG"), overwrite)
    print(path.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    main()

