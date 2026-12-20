"""Session-owned audit service, independent of Streamlit."""

import gc
from collections import OrderedDict
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
from time import perf_counter

import torch

from ..domain.serialization import VERSION, serialize_requirement
from ..domain.validation import validate_context
from ..features.cache_keys import fingerprint
from ..models import diagnostics
from ..rof import predict
from ..training.metrics import LABELS
from .domain_service import rules
from .model_registry import read, verify_features


def load_encoders(settings, device):
    from ..features.extraction import make_encoder

    verify_features(settings)
    return tuple(make_encoder(settings[k], device) for k in ("visual", "text"))


def load_model(meta, device):
    from ..training.checkpoints import load_checkpoint

    current = read(meta["path"].with_suffix(".json"))
    if dict(current, model_id=current.get("model_id", "rof_v1"), path=meta["path"]) != meta:
        raise ValueError("incompatible")
    return load_checkpoint(meta["path"], device).float().eval()


def decisions(outputs, name, thresholds, n):
    tensors = (outputs,) if name == "rof_single_head" else outputs
    shape = (n, 3) if name == "rof_single_head" else (n,)
    if any(x.shape != shape or x.dtype != torch.float32 or not torch.isfinite(x).all() for x in tensors):
        raise ValueError("invalid_tensor")
    if name == "rof_single_head":
        obs, comp, labels = diagnostics(outputs)
    elif name == "rof_v1":
        obs, comp = (x.sigmoid() for x in outputs)
        labels = predict(outputs, *thresholds)
    else:
        raise ValueError("incompatible")
    return [(LABELS[i], o, c) for i, o, c in zip(labels.tolist(), obs.tolist(), comp.tolist())]


class Service:
    def __init__(self, device, encoders=load_encoders, model=load_model):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.encoder_factory, self.model_factory = encoders, model
        self.cache = OrderedDict()
        self.models = {}
        self.settings = self.encoders = None

    def close(self):
        self.cache.clear()
        self.models.clear()
        self.settings = self.encoders = None
        gc.collect()
        if self.device.type == "cuda" and torch.cuda.is_initialized():
            torch.cuda.empty_cache()

    def now(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return perf_counter()

    def feature(self, key, compute, shape):
        hit = key in self.cache
        x = self.cache.pop(key) if hit else compute()
        if x.shape != shape or x.dtype != torch.float32 or not torch.isfinite(x).all():
            raise ValueError("invalid_tensor")
        self.cache[key] = x
        if len(self.cache) > 32:
            self.cache.popitem(last=False)
        return x, hit

    @torch.inference_mode()
    def audit(self, meta, context, ids, language, image, fallback=False, attention=False):
        start = self.now()
        validate_context(context)
        catalog = rules(context)
        if not ids or len(ids) > 32 or not set(ids) <= catalog.keys() or language not in ("tr", "en"):
            raise ValueError("configuration")
        name = meta["model_id"] if meta else None
        if attention and (name != "rof_v1" or len(ids) != 1):
            raise ValueError("attention_error")
        if image.mode != "RGB":
            raise ValueError("image")
        digest = sha256(str(image.size).encode() + image.tobytes()).hexdigest()
        config = meta["training_config"] if meta else {}
        thresholds = [config[k + "_threshold"] for k in ("observability", "compliance")] if name == "rof_v1" else None
        workspace = context.workspace
        revisions = {i.instruction_id: i.revision for i in context.instructions}
        questions = {q.id: q for q in context.questions}
        rows, pending = [], []
        mark = self.now()
        for key in ids:
            rule = catalog[key]
            question = questions[rule.question_id]
            row = dict(requirement=asdict(rule), instruction_revision=revisions[rule.instruction_id],
                       question=getattr(question, "question_" + language), evidence=None, compliance=None,
                       decision="NOT_APPLICABLE", fallbacks={})
            if rule.applicable:
                if not question.single_image_supported:
                    raise ValueError("configuration")
                serialized = serialize_requirement(context, key, language=language, allow_fallback=fallback)
                row["fallbacks"] = serialized.metadata["fallbacks"]
                pending.append((row, serialized.text))
            rows.append(row)
        timing = {"serialization_ms": (self.now() - mark) * 1000}
        heat = None
        if pending:
            if not meta:
                raise ValueError("unavailable")
            mark = self.now()
            settings = fingerprint(meta["feature_settings"])
            if self.settings != settings:
                self.close()
                self.encoders = self.encoder_factory(meta["feature_settings"], self.device)
                self.settings = settings
            visual, text = self.encoders
            ck = (name, meta["sha256"])
            timing["cold"] = ck not in self.models
            if ck not in self.models:
                if len(self.models) >= 2:
                    self.models.clear()
                self.models[ck] = self.model_factory(meta, self.device).eval()
            model = self.models[ck]
            timing["load_ms"] = (self.now() - mark) * 1000
            mark = self.now()
            patches, timing["image_hit"] = self.feature(("image", digest),
                lambda: visual.encode([image])["patch_tokens"], (1, 784, 768))
            timing["visual_ms"] = (self.now() - mark) * 1000
            mark = self.now()
            vectors = []
            for row, sentence in pending:
                key = (VERSION, language, workspace.workspace_id, workspace.revision,
                       row["instruction_revision"], sentence)
                vector, row["text_hit"] = self.feature(key, lambda: text.encode([sentence])["embeddings"], (1, 1024))
                if not torch.allclose(vector.norm(dim=1), vector.new_ones(1), atol=1e-5):
                    raise ValueError("invalid_tensor")
                vectors.append(vector)
            timing["text_ms"] = (self.now() - mark) * 1000
            mark = self.now()
            inputs = patches.expand(len(pending), -1, -1), torch.cat(vectors)
            outputs = model(*inputs)
            result = decisions(outputs, name, thresholds, len(pending))
            if attention:
                extra = model(*inputs, return_attention=True)
                if (any(not torch.allclose(a, b, atol=1e-5, rtol=1e-5) for a, b in zip(outputs, extra[:2]))
                        or not torch.equal(predict(outputs, *thresholds), predict(extra[:2], *thresholds))):
                    raise ValueError("attention_error")
                heat = extra[2][0].cpu().numpy()
            for (row, _), (status, obs, comp) in zip(pending, result):
                row.update(decision=status, evidence=obs, compliance=comp)
            timing["fusion_ms"] = (self.now() - mark) * 1000
            if self.device.type == "cuda":
                timing.update(allocated=torch.cuda.memory_allocated(self.device),
                              reserved=torch.cuda.memory_reserved(self.device),
                              peak=torch.cuda.max_memory_allocated(self.device))
        timing["total_ms"] = (self.now() - start) * 1000
        return dict(timestamp=datetime.now(timezone.utc).isoformat(), workspace=workspace.workspace_id,
                    revision=workspace.revision, image_sha256=digest, language=language,
                    model=name, seed=meta["seed"] if meta else None, checkpoint=meta["sha256"] if meta else None,
                    thresholds=thresholds, device=str(self.device), timing=timing, rows=rows), heat
