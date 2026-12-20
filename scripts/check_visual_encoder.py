import argparse
import json
from time import perf_counter

import torch
from PIL import Image

from five_s_assist.encoders.visual_encoder import VisualEncoder
from five_s_assist.paths import repo_path
from five_s_assist.rof import ROF


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--alternative", action="store_true", help="Use DINOv2 with registers")
    parser.add_argument("--smoke", action="store_true", help="Use a deterministic in-memory image")
    args = parser.parse_args()
    configs = json.loads(repo_path("configs/encoders.json").read_text(encoding="utf-8"))
    config = configs["visual_alternative" if args.alternative else "visual"]
    sample = repo_path("data/images/sample.jpg")
    if not args.smoke and not sample.is_file():
        raise SystemExit("PENDING: data/images/sample.jpg missing")
    encoder = VisualEncoder(config["model_path"], config["image_size"])
    info = encoder.get_info()
    print(json.dumps(info))
    if not info["frozen"] or encoder.model.training:
        raise RuntimeError("Expected frozen encoder in eval mode")
    device = encoder.device
    cuda = device.type == "cuda"
    with (Image.linear_gradient("L") if args.smoke else Image.open(sample)) as image:
        image.load()
        if cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = perf_counter()
        outputs = encoder.encode(image)
        if cuda:
            torch.cuda.synchronize(device)
        print(f"encode_ms={1000 * (perf_counter() - start):.2f}")
    if cuda:
        for key, measure in (("allocated", torch.cuda.memory_allocated),
                             ("reserved", torch.cuda.memory_reserved),
                             ("peak_allocated", torch.cuda.max_memory_allocated)):
            print(f"{key}_MiB={measure(device) / 2**20:.2f}")
    size = config["image_size"]
    grid = size // encoder.patch_size
    patches = grid ** 2
    hidden = encoder.hidden_size
    registers = encoder.num_register_tokens
    expected = {
        "pixel_values": (1, 3, size, size),
        "all_tokens": (1, 1 + registers + patches, hidden),
        "cls_token": (1, hidden),
        "register_tokens": (1, registers, hidden),
        "patch_tokens": (1, patches, hidden),
        "patch_grid": (1, grid, grid, hidden),
    }
    for key, shape in expected.items():
        tensor = outputs[key]
        print(key, tuple(tensor.shape), tensor.dtype, tensor.device)
        if tuple(tensor.shape) != shape or tensor.requires_grad or not tensor.isfinite().all():
            raise RuntimeError(f"Invalid {key}: expected finite frozen tensor {shape}")
    if args.smoke:
        with torch.no_grad():
            head = ROF(hidden, 1024).to(device).eval()
            logits = head(outputs["patch_tokens"], torch.zeros(1, 1024, device=device))
            if len(logits) != 2 or any(x.shape != (1,) or not x.isfinite().all() for x in logits):
                raise RuntimeError("Invalid ROF logits")
        print("ROF: two finite [1] logits with synthetic text")
    print("Visual Encoder Test: SUCCESS")


if __name__ == "__main__":
    main()

