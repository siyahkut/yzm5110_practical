"""Offline BGE-M3 encoder for dense text embeddings."""

import json

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from ..paths import ROOT, repo_path


def _require_local_files(model_path):
    required = ("config.json", "tokenizer_config.json", "tokenizer.json")
    missing = [name for name in required if not (model_path / name).is_file()]
    weights = model_path / "model.safetensors"
    index = model_path / "model.safetensors.index.json"
    if not weights.is_file():
        if index.is_file():
            weight_map = json.loads(index.read_text(encoding="utf-8")).get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map:
                raise ValueError(f"Missing or empty weight_map in {index.name}")
            for name in sorted(set(weight_map.values())):
                shard = (model_path / name).resolve()
                if not shard.is_relative_to(model_path) or shard.suffix != ".safetensors":
                    raise ValueError(f"Invalid safetensors shard in {index.name}: {name}")
                if not shard.is_file():
                    missing.append(name)
        else:
            missing.append("model.safetensors (or model.safetensors.index.json and its shards)")
    if missing:
        raise FileNotFoundError(f"Missing BGE-M3 files in {model_path}: {', '.join(missing)}")


class TextEncoder:
    """Extract frozen BGE-M3 CLS embeddings from one text or a batch."""

    def __init__(self, model_path: str, max_length: int = 512, normalize: bool = True, device=None):
        if type(max_length) is not int or max_length < 1:
            raise ValueError("max_length must be a positive integer")
        if not isinstance(normalize, bool):
            raise TypeError("normalize must be a boolean")

        self.model_path = repo_path(model_path)
        _require_local_files(self.model_path)
        self.device = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA requested but CUDA is unavailable")
        self.max_length = max_length
        self.normalize = normalize
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, use_fast=True, local_files_only=True, trust_remote_code=False
        )
        if not self.tokenizer.is_fast:
            raise ValueError("BGE-M3 requires the local fast tokenizer")
        if not self.tokenizer.num_special_tokens_to_add(pair=False) < max_length <= self.tokenizer.model_max_length:
            raise ValueError(f"max_length must allow text and special tokens and be at most {self.tokenizer.model_max_length}")
        # Keep CLS at position zero for all rows, including shorter batch members.
        self.tokenizer.padding_side = "right"
        self.model = AutoModel.from_pretrained(
            self.model_path, local_files_only=True, trust_remote_code=False,
            use_safetensors=True, dtype=torch.float32,
        ).to(self.device)
        self.hidden_size = self.model.config.hidden_size
        self.model.requires_grad_(False).eval()

    def tokenize(self, texts):
        """Tokenize without truncating, then pad to the longest accepted sequence."""
        if isinstance(texts, str):
            texts = [texts]
        if not isinstance(texts, list) or not all(isinstance(text, str) for text in texts):
            raise TypeError("texts must be a string or a list of strings")
        if not texts:
            raise ValueError("Text batch must not be empty")
        if any(not text.strip() for text in texts):
            raise ValueError("Texts must not be empty or whitespace-only")

        tokenized = self.tokenizer(
            texts, padding=False, truncation=False, return_attention_mask=True, verbose=False
        )
        for index, ids in enumerate(tokenized["input_ids"]):
            if len(ids) > self.max_length:
                raise ValueError(f"Text at index {index} has {len(ids)} tokens including special tokens, "
                                 f"exceeding max_length={self.max_length}")
        return self.tokenizer.pad(
            tokenized, padding=True, return_tensors="pt", verbose=False
        ).to(self.device)

    @torch.no_grad()
    def encode(self, texts):
        """Return tokenization, contextual states, raw CLS and dense embeddings."""
        inputs = self.tokenize(texts)
        hidden_states = self.model(**inputs, return_dict=True).last_hidden_state
        expected = (*inputs["input_ids"].shape, self.hidden_size)
        if hidden_states.shape != expected:
            raise RuntimeError(f"Unexpected last_hidden_state shape {tuple(hidden_states.shape)}; expected {expected}")
        cls_embeddings = hidden_states[:, 0, :]
        embeddings = F.normalize(cls_embeddings, p=2, dim=-1) if self.normalize else cls_embeddings
        return {
            "input_ids": inputs["input_ids"],
            "attention_mask": inputs["attention_mask"],
            "last_hidden_state": hidden_states,
            "cls_embeddings": cls_embeddings,
            "embeddings": embeddings,
        }

    def get_info(self):
        parameters = list(self.model.parameters())
        trainable = sum(parameter.numel() for parameter in parameters if parameter.requires_grad)
        return {
            "model_type": self.model.config.model_type,
            "model_path": self.model_path.relative_to(ROOT).as_posix(),
            "device": str(parameters[0].device),
            "hidden_size": self.hidden_size,
            "embedding_dimension": self.hidden_size,
            "max_length": self.max_length,
            "pooling": "cls",
            "normalize": self.normalize,
            "total_parameters": sum(parameter.numel() for parameter in parameters),
            "trainable_parameters": trainable,
            "frozen": trainable == 0,
            "dtype": str(parameters[0].dtype),
        }

