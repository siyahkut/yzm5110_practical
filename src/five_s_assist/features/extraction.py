"""Extract only missing entries, keeping one encoder resident at a time."""

import gc
from contextlib import ExitStack
from time import perf_counter

import torch
from PIL import Image

from .cache import load_feature, save_feature, validate_array
from .index import feature_path


def make_encoder(settings, device):
    config = settings["encoder"]
    if settings["kind"] == "visual":
        from ..encoders.visual_encoder import VisualEncoder

        return VisualEncoder(config["model_path"], config["image_size"], device=device)
    from ..encoders.text_encoder import TextEncoder

    return TextEncoder(config["model_path"], config["max_length"], config["normalize"], device=device)


@torch.no_grad()
def encode_batch(encoder, kind, inputs):
    if kind == "visual":
        with ExitStack() as stack:
            images = [stack.enter_context(Image.open(path)) for path in inputs]
            features = encoder.encode(images)["patch_tokens"]
    else:
        features = encoder.encode(inputs)["embeddings"]
    if features.dtype != torch.float32 or features.shape[0] != len(inputs):
        raise ValueError(f"Unexpected {kind} batch: {features.shape}, {features.dtype}")
    return features.cpu().numpy()


def extract_phase(root, settings, sources, batch_size, device, rebuild=False, factory=make_encoder):
    kind = settings["kind"]
    missing = []
    for key in sources:
        path = feature_path(root, settings, key)
        if not rebuild:
            try:
                load_feature(path, key, settings)
                continue
            except (OSError, ValueError, EOFError) as error:
                print(f"{kind} miss {key}: {error}")
        missing.append(key)

    stats = {"hits": len(sources) - len(missing), "misses": len(missing),
             "seconds": 0.0, "peak_gpu_bytes": 0, "extracted_shape": None}
    if not missing:
        return stats
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    encoder = factory(settings, device)
    try:
        if encoder.model.training or not encoder.get_info()["frozen"]:
            raise ValueError(f"{kind} encoder must be frozen and in evaluation mode")
        for offset in range(0, len(missing), batch_size):
            keys = missing[offset:offset + batch_size]
            arrays = encode_batch(encoder, kind, [sources[key] for key in keys])
            for key, array in zip(keys, arrays):
                path = feature_path(root, settings, key)
                validate_array(array, dict(settings, storage_dtype='float32'))
                save_feature(path, key, array, settings)
                load_feature(path, key, settings)
                stats["extracted_shape"] = list(array.shape)
        if cuda:
            torch.cuda.synchronize(device)
            stats["peak_gpu_bytes"] = torch.cuda.max_memory_allocated(device)
        stats["seconds"] = perf_counter() - start
    finally:
        del encoder
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()
    return stats
