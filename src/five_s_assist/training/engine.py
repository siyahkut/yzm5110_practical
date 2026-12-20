"""FP32 optimization and deterministic training-set evaluation."""

import torch
from torch.utils.data import DataLoader

from ..features.dataset import CachedFeatureDataset
from ..rof import predict
from ..models import build, categorical_loss, diagnostics
from .losses import EpochLoss, masked_loss
from .metrics import LABELS, training_metrics


def initialize(config, device):
    model = build(config.get("model_id", "rof_v1"), config["architecture"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    return model, optimizer


def loaders(config):
    dataset = CachedFeatureDataset(config["index"], split="train")
    if not len(dataset):
        raise ValueError("No applicable train records in the cache index")
    # This small pilot fits in host RAM. Read and verify each item once per run.
    samples = []
    for index, row in enumerate(dataset.rows):
        sample = dataset[index]
        sample["metadata"]["visual_cache_key"] = row["visual_cache_key"]
        samples.append(sample)
    options = dict(batch_size=config["batch_size"], num_workers=config["workers"])
    train = DataLoader(samples, shuffle=True, generator=torch.Generator().manual_seed(config["seed"]), **options)
    return train, DataLoader(samples, shuffle=False, **options), dataset.info


def prediction_rows(outputs, batch, config):
    variant = config.get("model_id", "rof_v1")
    if variant == "rof_single_head":
        obs, comp, guesses = (x.tolist() for x in diagnostics(outputs))
    else:
        obs, comp = (x.sigmoid().tolist() for x in outputs)
        guesses = predict(outputs, config["observability_threshold"], config["compliance_threshold"]).tolist()
    rows = []
    for i, active in enumerate(batch["observability_loss_mask"].tolist()):
        if not active:
            continue
        truth = 2
        if batch["observable_target"][i].item():
            truth = 0 if batch["compliance_target"][i].item() else 1
        row = {key: values[i] for key, values in batch["metadata"].items()}
        row.update(ground_truth_status=LABELS[truth], predicted_status=LABELS[guesses[i]],
                   observability_probability=obs[i], compliance_probability=comp[i],
                   predicted_compliant=comp[i] >= config["compliance_threshold"])
        if "model_id" in config:
            row["model_id"] = variant
        if variant == "rof_single_head":
            row["derived_observable"] = obs[i] >= config["observability_threshold"]
        rows.append(row)
    return rows


def run_epoch(model, loader, device, config, optimizer=None):
    training = optimizer is not None
    model.train(training)
    weight = config["lambda_compliance"]
    variant = config.get("model_id", "rof_v1")
    single = variant == "rof_single_head"
    ce_sum, ce_count = 0.0, 0
    accumulator = EpochLoss(weight)
    predictions = []
    with torch.set_grad_enabled(training):
        for step, batch in enumerate(loader, 1):
            if training:
                optimizer.zero_grad(set_to_none=True)
            if variant == "image_only":
                outputs = model(batch["visual_features"].to(device))
            elif variant == "text_only":
                outputs = model(text=batch["text_features"].to(device))
            else:
                outputs = model(batch["visual_features"].to(device), batch["text_features"].to(device))
            targets = [batch[key].to(device) for key in (
                "observable_target", "compliance_target", "observability_loss_mask", "compliance_loss_mask"
            )]
            obs_count, comp_count = (int(mask.sum().item()) for mask in targets[2:])
            if single:
                total = categorical_loss(outputs, *targets[:3])
                ce_sum += total.item() * obs_count
                ce_count += obs_count
            else:
                losses = masked_loss(outputs, *targets, weight=weight)
                accumulator.add(losses, obs_count, comp_count)
                total = losses.total
            if training and obs_count:
                total.backward()
                for name, param in model.named_parameters():
                    if param.requires_grad and (param.grad is None or not torch.isfinite(param.grad).all()):
                        raise FloatingPointError(f"Missing or non-finite gradient at step {step}: {name}")
                optimizer.step()
            elif not training:
                predictions.extend(prediction_rows(outputs, batch, config))
    if single:
        return dict(total_loss=ce_sum / max(1, ce_count), sample_count=ce_count,
                    observability_loss=None, compliance_loss=None), predictions
    return accumulator.result(), predictions


def evaluate(model, loader, device, config, include_pairs=True):
    losses, predictions = run_epoch(model, loader, device, config)
    metrics = training_metrics(predictions, include_pairs)
    metrics["losses"] = losses
    return metrics, predictions
