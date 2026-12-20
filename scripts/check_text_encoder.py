"""Verify local BGE-M3 dense embeddings and measure end-to-end inference."""

import argparse
import json
from statistics import mean, median
from time import perf_counter

import torch

from five_s_assist.analysis.similarity import cosine_similarity
from five_s_assist.encoders.text_encoder import TextEncoder
from five_s_assist.paths import repo_path

TEXTS = [
    "El aletleri tanımlanmış konumlarında mı?",
    "Tezgâh üzerindeki gereksiz malzemeler kaldırılmış mı?",
    "Çalışma alanının zemini temiz mi?",
    "Are the hand tools stored in their designated locations?",
]
EMBEDDING_DIM = 1024


def timed_encode(encoder, text):
    if encoder.device.type == "cuda":
        torch.cuda.synchronize(encoder.device)
    start = perf_counter()
    result = encoder.encode(text)
    if encoder.device.type == "cuda":
        torch.cuda.synchronize(encoder.device)
    return result, (perf_counter() - start) * 1000


def verify_shapes(result, batch_size):
    length = result["input_ids"].shape[1]
    expected = {
        "input_ids": (batch_size, length),
        "attention_mask": (batch_size, length),
        "last_hidden_state": (batch_size, length, EMBEDDING_DIM),
        "cls_embeddings": (batch_size, EMBEDDING_DIM),
        "embeddings": (batch_size, EMBEDDING_DIM),
    }
    for key, shape in expected.items():
        tensor = result[key]
        print(f"  {key}: {tuple(tensor.shape)} {tensor.dtype} {tensor.device}")
        if tensor.shape != shape:
            raise AssertionError(f"{key}: expected shape {shape}, got {tuple(tensor.shape)}")


def inspect_tokens(encoder, result, texts):
    ids = result["input_ids"].tolist()
    masks = result["attention_mask"].tolist()
    lengths = [sum(mask) for mask in masks]
    if result["attention_mask"].shape[1] != max(lengths):
        raise AssertionError("Batch width differs from the longest unpadded sequence")
    for text, token_ids, mask, length in zip(texts, ids, masks, lengths):
        if not 0 < length <= encoder.max_length or mask != [1] * length + [0] * (len(mask) - length):
            raise AssertionError("Invalid token length or right-padding attention mask")
        if token_ids[0] != encoder.tokenizer.cls_token_id:
            raise AssertionError("CLS token is missing at position zero")
        print(f"  Text: {text}")
        print(f"  Unpadded token count: {length}")
        print(f"  Tokens (including padding): {encoder.tokenizer.convert_ids_to_tokens(token_ids)}")
        print(f"  Token IDs: {token_ids}")
        print(f"  Attention mask: {mask}")


def verify_normalization(encoder, results):
    if not encoder.normalize:
        raise AssertionError("Verification requires normalize=true in configs/encoders.json")
    for result in results:
        norms = result["embeddings"].norm(dim=-1)
        torch.testing.assert_close(norms, torch.ones_like(norms), atol=1e-5, rtol=1e-5)


def verify_frozen(encoder, results):
    if encoder.get_info()["trainable_parameters"] != 0 or encoder.model.training:
        raise AssertionError("Model must be frozen and in evaluation mode")
    if any(result[key].requires_grad for result in results for key in
           ("last_hidden_state", "cls_embeddings", "embeddings")):
        raise AssertionError("Encoder features must have gradients disabled")


def verify_finite(results):
    for result in results:
        for key in ("last_hidden_state", "cls_embeddings", "embeddings"):
            if not torch.isfinite(result[key]).all():
                raise AssertionError(f"Non-finite values in {key}")


def verify_invalid_inputs(encoder):
    cases = (
        ("", ValueError, "whitespace-only"),
        ("  \t ", ValueError, "whitespace-only"),
        ([], ValueError, "batch must not be empty"),
        (42, TypeError, "string or a list"),
        (["valid", 42], TypeError, "string or a list"),
        ("tools " * (encoder.max_length + 1), ValueError, "exceeding max_length"),
    )
    for value, expected, phrase in cases:
        try:
            encoder.tokenize(value)
        except expected as error:
            if phrase not in str(error):
                raise AssertionError(f"Expected error containing {phrase!r}, got {error}") from error
        else:
            raise AssertionError(f"Expected {expected.__name__} containing {phrase!r}")


def checked(name, operation, *args):
    try:
        result = operation(*args)
    except Exception as error:
        print(f"{name}: FAIL ({error})", flush=True)
        raise
    print(f"{name}: PASS")
    return result


def verify(encoder):
    if encoder.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(encoder.device)

    def encode_and_verify(texts, batch_size):
        result, elapsed_ms = timed_encode(encoder, texts)
        verify_shapes(result, batch_size)
        return result, elapsed_ms

    single, cold_ms = checked("01 Single sentence", encode_and_verify, TEXTS[0], 1)
    batch, _ = checked("02 Batch encoding", encode_and_verify, TEXTS, len(TEXTS))
    checked("03 Tokenization inspection", inspect_tokens, encoder, batch, TEXTS)
    checked("04 L2 normalization", verify_normalization, encoder, (single, batch))
    checked("05 Frozen model", verify_frozen, encoder, (single, batch))
    checked("06 Finite outputs", verify_finite, (single, batch))

    def check_batch_consistency():
        individual = torch.cat([single["embeddings"]] + [
            encoder.encode(text)["embeddings"] for text in TEXTS[1:]
        ])
        torch.testing.assert_close(individual, batch["embeddings"], atol=1e-5, rtol=1e-4)

    checked("07 Batch consistency", check_batch_consistency)
    repeated = encoder.encode(TEXTS[0])
    checked("08 Deterministic inference", torch.testing.assert_close,
            single["embeddings"], repeated["embeddings"])

    embeddings = batch["embeddings"].cpu()
    matrix = torch.stack([torch.stack([cosine_similarity(a, b) for b in embeddings]) for a in embeddings])
    print("09 Exploratory cosine similarities (sentence order shown above)")
    for row in matrix.tolist():
        print("  " + " ".join(f"{value:+.6f}" for value in row))
    checked("10 Invalid inputs", verify_invalid_inputs, encoder)

    for _ in range(3):
        timed_encode(encoder, TEXTS[0])
    times = [timed_encode(encoder, TEXTS[0])[1] for _ in range(10)]
    print(f"Cold encode after loading (ms): {cold_ms:.2f}")
    print("Warm encode samples (ms): " + ", ".join(f"{value:.2f}" for value in times))
    print(f"Warm mean / min / max / median (ms): "
          f"{mean(times):.2f} / {min(times):.2f} / {max(times):.2f} / {median(times):.2f}")
    if encoder.device.type == "cuda":
        for label, measure in (
            ("allocated", torch.cuda.memory_allocated),
            ("reserved", torch.cuda.memory_reserved),
            ("peak allocated", torch.cuda.max_memory_allocated),
        ):
            print(f"CUDA {label} (MiB): {measure(encoder.device) / 2**20:.2f}")
    else:
        print("CUDA memory metrics unavailable for CPU inference")
    print("Text Encoder Test: SUCCESS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--max-length", type=int)
    parser.add_argument("--text", help="Encode a single custom text in place of the verification suite")
    args = parser.parse_args()
    config = json.loads(repo_path("configs/encoders.json").read_text(encoding="utf-8"))["text"]
    torch.set_float32_matmul_precision("highest")
    try:
        encoder = TextEncoder(
            config["model_path"],
            max_length=config["max_length"] if args.max_length is None else args.max_length,
            normalize=config["normalize"],
            device=None if args.device == "auto" else args.device,
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"Text encoder initialization failed: {error}\n")
    print(json.dumps(encoder.get_info(), indent=2))
    if args.text is None:
        verify(encoder)
    else:
        result, elapsed_ms = timed_encode(encoder, args.text)
        verify_shapes(result, 1)
        inspect_tokens(encoder, result, [args.text])
        verify_finite((result,))
        print(f"Encode (ms): {elapsed_ms:.2f}")


if __name__ == "__main__":
    main()

