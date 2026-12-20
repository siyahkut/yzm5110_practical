"""Cosine similarity utilities for original spatial patch embeddings."""

import math

import torch


def _validate_tensor(tensor, name, ndim=None):
    if not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point():
        raise TypeError(f"{name} must be a floating-point tensor")
    if (ndim is not None and tensor.ndim != ndim) or tensor.ndim == 0 or tensor.numel() == 0:
        raise ValueError(f"{name} has invalid shape {tuple(tensor.shape)}")
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} must contain only finite values")


def _normalize(features, eps):
    if features.dtype in (torch.float16, torch.bfloat16):
        features = features.float()
    # Rescale first so very large or very small vectors have a safe norm.
    scale = features.abs().amax(dim=-1, keepdim=True)
    scaled = features / torch.where(scale == 0, 1, scale)
    norm = torch.linalg.vector_norm(scaled, dim=-1, keepdim=True)
    return scaled / torch.where(norm == 0, 1, norm.clamp_min(eps))


def l2_normalize(features, eps=1e-8):
    """Normalize along the final axis, preserving device and mapping zeros to zeros."""
    _validate_tensor(features, "features")
    if not math.isfinite(eps) or not 0 < eps <= 1:
        raise ValueError("eps must be in (0, 1]")
    return _normalize(features, eps)


def _check_compatible(a, b):
    if a.shape[-1] != b.shape[-1]:
        raise ValueError("Embedding dimensions must match")
    if a.device != b.device:
        raise ValueError("Embeddings must be on the same device")


def cosine_similarity(a, b, eps=1e-8):
    """Compare two vectors. Cosine with a zero vector is undefined and returns 0 by convention."""
    _validate_tensor(a, "a", 1)
    _validate_tensor(b, "b", 1)
    _check_compatible(a, b)
    if not math.isfinite(eps) or not 0 < eps <= 1:
        raise ValueError("eps must be in (0, 1]")
    unit_a = _normalize(a, eps)
    unit_b = _normalize(b, eps)
    return (unit_a * unit_b).sum().clamp(-1, 1)


def patch_similarity(query, patch_features):
    """Return [N] cosine scores for a [D] query and [N, D] target, with zeros scoring 0."""
    _validate_tensor(query, "query", 1)
    _validate_tensor(patch_features, "patch_features", 2)
    _check_compatible(query, patch_features)
    unit_query = _normalize(query, 1e-8)
    unit_patches = _normalize(patch_features, 1e-8)
    dtype = torch.promote_types(unit_query.dtype, unit_patches.dtype)
    return (unit_patches.to(dtype) @ unit_query.to(dtype)).clamp(-1, 1)


def get_patch_vector(patch_grid, row, col):
    """Return one vector from a [H, W, D] grid using zero-based coordinates."""
    _validate_tensor(patch_grid, "patch_grid", 3)
    height, width, _ = patch_grid.shape
    if type(row) is not int or type(col) is not int or not (0 <= row < height and 0 <= col < width):
        raise ValueError(f"Patch coordinates must be inside the {height} x {width} grid")
    return patch_grid[row, col]


def get_region_vector(patch_grid, row_start, row_end, col_start, col_end):
    """Normalize the mean of unit patch vectors inside a rectangle with exclusive ends."""
    _validate_tensor(patch_grid, "patch_grid", 3)
    height, width, _ = patch_grid.shape
    coords = (row_start, row_end, col_start, col_end)
    if not all(type(coord) is int for coord in coords) or not (
        0 <= row_start < row_end <= height and 0 <= col_start < col_end <= width
    ):
        raise ValueError(f"Region must be nonempty and inside the {height} x {width} grid")
    region = patch_grid[row_start:row_end, col_start:col_end]
    unit_vectors = _normalize(region, 1e-8)
    return _normalize(unit_vectors.mean(dim=(0, 1)), 1e-8)


def similarity_to_grid(scores, grid_height, grid_width):
    """Reshape flat, row-major scores into their original patch layout."""
    _validate_tensor(scores, "scores", 1)
    if type(grid_height) is not int or type(grid_width) is not int or (
        grid_height < 1 or grid_width < 1 or scores.numel() != grid_height * grid_width
    ):
        raise ValueError("Positive grid dimensions must match the number of scores")
    return scores.reshape(grid_height, grid_width)

