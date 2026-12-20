"""Principal component analysis for exploratory embedding analysis."""

import torch


def _validate_features(features):
    if not isinstance(features, torch.Tensor):
        raise TypeError("features must be a torch.Tensor")
    if features.ndim != 2:
        raise ValueError("features must be a two-dimensional [N, D] tensor")
    if not features.is_floating_point():
        raise TypeError("features must have a floating-point dtype")
    if not torch.isfinite(features).all():
        raise ValueError("features must contain only finite values")


class PCA:
    """Fit a projection with SVD and reuse it for compatible feature matrices."""

    def __init__(self, n_components=3):
        if type(n_components) is not int or n_components < 1:
            raise ValueError("n_components must be a positive integer")
        self.n_components = n_components
        self.mean = None
        self.components = None
        self.explained_variance = None
        self.explained_variance_ratio = None

    @torch.no_grad()
    def fit(self, features):
        _validate_features(features)
        n_samples, n_features = features.shape
        if n_samples < 2:
            raise ValueError("PCA requires at least two samples")
        if self.n_components > min(n_samples, n_features):
            raise ValueError("n_components must be at most min(n_samples, n_features)")

        # SVD runs in float32, or float64 when the input already uses float64.
        dtype = torch.float64 if features.dtype == torch.float64 else torch.float32
        features = features.to(dtype=dtype)
        mean = features.mean(dim=0)
        # Keep constant columns centered at exactly zero despite mean rounding.
        constant = (features == features[0]).all(dim=0)
        mean = torch.where(constant, features[0], mean)
        centered = features - mean
        if centered.is_cuda:
            # Use the QR-based CUDA driver for more accurate singular vectors.
            _, singular_values, right_vectors = torch.linalg.svd(
                centered, full_matrices=False, driver="gesvd"
            )
        else:
            _, singular_values, right_vectors = torch.linalg.svd(centered, full_matrices=False)

        # Squared singular values divided by N - 1 are sample variances.
        all_variance = singular_values.square() / (n_samples - 1)
        total_variance = all_variance.sum()
        # With no variance, all numerators are zero. Use 1 as the safe divisor.
        denominator = torch.where(total_variance == 0, 1.0, total_variance)
        k = self.n_components
        self.mean = mean
        self.components = right_vectors[:k].clone()
        self.explained_variance = all_variance[:k].clone()
        self.explained_variance_ratio = self.explained_variance / denominator
        return self

    def transform(self, features):
        if self.components is None:
            raise RuntimeError("PCA must be fitted before calling transform")
        _validate_features(features)
        if features.shape[0] < 2:
            raise ValueError("PCA transform requires at least two samples")
        if features.shape[1] != self.mean.numel():
            raise ValueError(f"features must have {self.mean.numel()} columns")
        if features.device != self.mean.device:
            raise ValueError(f"features must be on the fitted device {self.mean.device}")

        # Use the training mean and project onto the fitted right singular vectors.
        centered = features.to(dtype=self.mean.dtype) - self.mean
        return centered @ self.components.T

    def fit_transform(self, features):
        return self.fit(features).transform(features)


def normalize_rgb(features):
    """Min-max scale three columns. Concatenate images' features for a shared scale."""
    _validate_features(features)
    if features.shape[0] == 0 or features.shape[1] != 3:
        raise ValueError("RGB normalization requires a nonempty [N, 3] tensor")

    values = features if features.dtype == torch.float64 else features.float()
    lower = values.amin(dim=0)
    upper = values.amax(dim=0)
    # Halve columns whose extrema would otherwise produce an infinite range.
    scale = torch.where(torch.isinf(upper - lower), 0.5, 1.0)
    span = upper * scale - lower * scale
    denominator = torch.where(span == 0, 1.0, span)
    return ((values * scale - lower * scale) / denominator).clamp(0, 1)

