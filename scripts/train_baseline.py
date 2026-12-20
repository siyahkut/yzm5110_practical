"""Fit a statistical or neural baseline on train only."""

from train_rof_experiment import configuration, fit
from five_s_assist.models import VARIANTS
from five_s_assist.training.baselines import majority_fit
from five_s_assist.training.experiment import ExperimentData, destination, device_for
from five_s_assist.training.reproducibility import seed_everything


def main():
    config, overwrite = configuration(baseline=True)
    if config.get("model_id") not in VARIANTS:
        raise ValueError("Specify a valid model_id")
    seed_everything(config["seed"])
    data = ExperimentData(config["index"])
    print("Split inventory", data.counts)
    output = destination(config["output_dir"], overwrite)
    if config["model_id"] == "majority_class":
        majority_fit(config, data, output)
    else:
        device = device_for(config["device"])
        config["device"] = str(device)
        fit(config, data, output, device)


if __name__ == "__main__":
    main()
