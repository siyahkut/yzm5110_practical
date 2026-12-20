"""Train ROF-V1 with validation-only model selection."""

import argparse
import platform
from time import perf_counter

import torch

from five_s_assist.features.cache import write_json
from five_s_assist.paths import repo_path
from five_s_assist.training.checkpoints import load_checkpoint, save_checkpoint
from five_s_assist.training.engine import initialize
from five_s_assist.training.experiment import (
    DEFAULT, ExperimentData, Selection, destination, device_for, optimize, read, score, validate,
)
from five_s_assist.training.experiment_reports import history_files, predictions
from five_s_assist.training.metrics import LABELS
from five_s_assist.training.reproducibility import seed_everything


def configuration(baseline=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT, required=baseline)
    for key in ("epochs", "batch-size", "seed", "patience"):
        parser.add_argument("--" + key, type=int)
    for key in ("learning-rate", "weight-decay", "min-delta"):
        parser.add_argument("--" + key, type=float)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--output-dir")
    parser.add_argument("--index")
    parser.add_argument("--overwrite", action="store_true")
    args = vars(parser.parse_args())
    config = read(repo_path(args.pop("config")))
    overwrite = args.pop("overwrite")
    config.update({k: v for k, v in args.items() if v is not None})
    validate(config)
    return config, overwrite


def fit(config, data, output, device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    train = data.loader("train", config, shuffle=True)
    views = {s: data.loader(s, config) for s in ("train", "val")}
    model, optimizer = initialize(config, device)
    info = dict(architecture=config["architecture"], training_config=config, seed=config["seed"],
                trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                feature_settings=data.settings, index_sha256=data.info["index_sha256"], splits=data.counts,
                labels=list(LABELS), python=platform.python_version(), platform=platform.platform(),
                torch=str(torch.__version__), cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None)
    if "model_id" in config:
        info.update(model_id=config["model_id"], total_parameters=sum(p.numel() for p in model.parameters()),
                    device_name=info["gpu"] or platform.processor() or "CPU",
                    loss_function="cross_entropy" if config["model_id"] == "rof_single_head" else "masked_bce")
    print("Trainable parameters", info["trainable_parameters"])
    write_json(output / "config.resolved.json", config)
    write_json(output / "model_info.json", info)
    folder = output / "checkpoints"
    save_checkpoint(folder / "initial.safetensors", model, 0, info)
    for split, loader in views.items():
        write_json(output / f"metrics.initial.{split}.json", score(model, loader, device, config)[0])

    selection = Selection()
    history = []
    reason = "max_epochs"
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    loop_start = perf_counter()
    for epoch in range(1, config["epochs"] + 1):
        optimization = optimize(model, train, device, config, optimizer)
        train_metrics, _ = score(model, views["train"], device, config)
        val, rows = score(model, views["val"], device, config)
        improved, stop = selection.update(epoch, val, config)
        if improved:
            save_checkpoint(folder / "best.safetensors", model, epoch, info)
            expected = rows
        history.append(dict(epoch=epoch, optimization=optimization, train=train_metrics, val=val,
                            stale_epochs=selection.stale, elapsed_seconds=perf_counter() - start))
        print(f"Epoch {epoch} train loss {train_metrics['losses']['total_loss']:.5f} "
              f"val loss {val['losses']['total_loss']:.5f} val macro F1 {val['audit']['macro_f1']:.5f} "
              f"best {selection.epoch}", flush=True)
        if stop:
            reason = "early_stopping"
            break

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    end = perf_counter()
    duration = end - start
    resources = dict(completed_epochs=epoch, early_stopped=reason == "early_stopping",
                     average_epoch_seconds=(end - loop_start) / epoch, cost_scope="cached_features",
                     gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if info["gpu"] else None,
                     gpu_peak_bytes=torch.cuda.max_memory_allocated(device) if info["gpu"] else None)
    save_checkpoint(folder / "final.safetensors", model, epoch, info)
    for split in views:
        write_json(output / f"metrics.final.{split}.json", history[-1][split])
    restored = load_checkpoint(folder / "best.safetensors", device)
    best, actual = score(restored, views["val"], device, config)
    if expected != actual:
        raise RuntimeError("Reloaded best validation predictions differ")
    write_json(output / "metrics.best.val.json", best)
    write_json(output / "metrics.best.train.json", score(restored, views["train"], device, config)[0])
    predictions(output, best, actual, ".best.val")
    history_files(output, history, selection.epoch)
    write_json(output / "training_summary.json", dict(
        **info, best_epoch=selection.epoch, final_epoch=epoch, stopping_reason=reason,
        best_validation=best, training_seconds=duration, checkpoint_predictions_verified=True,
        **resources))
    print("Completed", output)


def main():
    config, overwrite = configuration()
    seed_everything(config["seed"])
    device = device_for(config["device"])
    config["device"] = str(device)
    data = ExperimentData(config["index"])
    print("Split inventory", data.counts)
    fit(config, data, destination(config["output_dir"], overwrite), device)


if __name__ == "__main__":
    main()
