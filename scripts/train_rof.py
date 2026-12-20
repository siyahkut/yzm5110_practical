"""ROF-V1 training-set overfit sanity check."""

import argparse
import csv
import json
import math
from time import perf_counter

import torch
from PIL import Image, ImageDraw, ImageFont

from five_s_assist.features.cache import write_json
from five_s_assist.paths import ROOT, repo_path
from five_s_assist.training.checkpoints import load_checkpoint, save_checkpoint
from five_s_assist.training.engine import evaluate, initialize, loaders, run_epoch
from five_s_assist.training.metrics import LABELS
from five_s_assist.training.reproducibility import seed_everything


def configuration():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/training/rof_pilot.json")
    parser.add_argument("--index")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--output-dir")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    config = json.loads(repo_path(args.config).read_text(encoding="utf-8-sig"))
    config.update({k: v for k, v in vars(args).items() if v is not None and k not in ("config", "overwrite")})
    for key, value in (("training_mode", "overfit_sanity"), ("train_split", "train"),
                       ("evaluation_split", "train"), ("optimizer", "AdamW"), ("precision", "float32")):
        if config[key] != value:
            parser.error(f"This pilot requires {key}={value}")
    if config["epochs"] < 1 or config["batch_size"] < 1 or config["workers"] < 0:
        parser.error("Invalid epoch, batch or worker count")
    if not math.isfinite(config["learning_rate"]) or config["learning_rate"] <= 0:
        parser.error("Learning rate must be finite and positive")
    for key in ("observability_threshold", "compliance_threshold"):
        if not 0 <= config[key] <= 1:
            parser.error(f"Invalid {key}")
    output = repo_path(config["output_dir"])
    if output == ROOT or (output.exists() and not output.is_dir()):
        parser.error("Choose a dedicated experiment directory")
    if output.exists() and any(output.iterdir()) and not args.overwrite:
        parser.error("Experiment directory is occupied. Use --overwrite or --output-dir.")
    if (output / "checkpoints").resolve() != output / "checkpoints":
        parser.error("Checkpoint directory cannot be a link")
    output.mkdir(parents=True, exist_ok=True)
    return config, output


def plot(history, path):
    image = Image.new("RGB", (1000, 540), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=16)
    series = (("total_loss", "#193d80"), ("observability_loss", "#00745f"), ("compliance_loss", "#ba4a16"))
    maximum = max(1e-8, max(row[key] for row in history for key, _ in series))
    draw.text((70, 15), "ROF-V1 training-set loss by epoch", fill="black", font=font)
    for tick in range(6):
        y = 470 - 76 * tick
        draw.line((85, y, 950, y), fill="#d8dfe8")
        draw.text((76, y), f"{maximum * tick / 5:.4f}", anchor="rm", fill="black", font=font)
    for i, (key, color) in enumerate(series):
        draw.text((85 + i * 285, 48), key, fill=color, font=font)
        points = [(85 + 865 * j / max(1, len(history) - 1), 470 - row[key] * 380 / maximum)
                  for j, row in enumerate(history)]
        if len(points) == 1:
            x, y = points[0]
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color)
        else:
            draw.line(points, fill=color, width=3)
    for j in sorted({round(i * (len(history) - 1) / 5) for i in range(6)}):
        draw.text((85 + 865 * j / max(1, len(history) - 1), 490), str(j + 1),
                  anchor="mt", fill="black", font=font)
    image.save(path)


def main():
    config, output = configuration()
    seed_everything(config["seed"])
    if config["device"] == "auto":
        config["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(config["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    train, evaluation, cache = loaders(config)
    model, optimizer = initialize(config, device)
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {count:,} | Training records: {len(train.dataset)} | Device: {device}")
    info = {
        "architecture": config["architecture"], "trainable_parameters": count,
        "feature_settings": cache["settings"], "index_sha256": cache["index_sha256"],
        "serialization_mode": cache["settings"]["text"]["serialization_mode"],
        "labels": list(LABELS), "training_config": config, "seed": config["seed"],
        "torch_version": str(torch.__version__), "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    }
    write_json(output / "config.resolved.json", config)
    write_json(output / "model_info.json", info)
    checkpoints = output / "checkpoints"
    save_checkpoint(checkpoints / "initial.safetensors", model, 0, info)
    initial, _ = evaluate(model, evaluation, device, config)
    write_json(output / "metrics.initial.json", initial)
    history = []
    start = perf_counter()
    for epoch in range(1, config["epochs"] + 1):
        losses, _ = run_epoch(model, train, device, config, optimizer)
        final, predictions = evaluate(model, evaluation, device, config, include_pairs=epoch == config["epochs"])
        accuracies = {key + "_accuracy": final[key]["accuracy"]
                      for key in ("observability", "conditional_compliance", "audit")}
        elapsed = perf_counter() - start
        history.append({"epoch": epoch, **losses, **accuracies, "elapsed_seconds": elapsed})
        print(f"Epoch {epoch} | loss {losses['total_loss']:.6f} | obs {losses['observability_loss']:.6f} "
              f"| comp {losses['compliance_loss']:.6f} | train accuracies {accuracies} | {elapsed:.1f}s",
              flush=True)

    path = checkpoints / "final.safetensors"
    save_checkpoint(path, model, epoch, info)
    restored = load_checkpoint(path, device)
    _, reloaded = evaluate(restored, evaluation, device, config, include_pairs=False)
    if predictions != reloaded:
        raise RuntimeError("Reloaded checkpoint predictions differ")
    write_json(output / "metrics.final.json", final)
    write_json(output / "history.json", history)
    with (output / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    with (output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for row in predictions:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    write_json(output / "confusion_matrices.json", {
        "scope": "training_set",
        **{key: {"labels": final[key]["labels"], "matrix": final[key]["confusion_matrix"]}
           for key in ("observability", "conditional_compliance", "audit")},
    })
    plot(history, output / "learning_curves.png")
    write_json(output / "training_summary.json", {
        "scope": "training_set", "mode": config["training_mode"], "records": len(predictions),
        "scene_families": len({row["scene_group"] for row in predictions}),
        "initial_loss": initial["losses"], "final_loss": final["losses"],
        "initial_accuracy": initial["audit"]["accuracy"], "final_accuracy": final["audit"]["accuracy"],
        "epochs": epoch, "elapsed_seconds": elapsed, "checkpoint_predictions_verified": True,
    })
    print("ROF Pilot Training: SUCCESS")


if __name__ == "__main__":
    main()
