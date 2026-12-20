"""Verify the PCA implementation with deterministic synthetic tensors."""

import torch

from five_s_assist.analysis.pca import PCA, normalize_rgb


def expect_error(error_type, message, operation):
    try:
        operation()
    except error_type as error:
        if message not in str(error):
            raise AssertionError(f"Expected error containing {message!r}, got {error!s}") from error
    else:
        raise AssertionError(f"Expected {error_type.__name__} containing {message!r}")


def check(device):
    print(f"\nDevice: {device}")
    features = torch.randn(196, 768, device=device)
    pca = PCA(3)
    transformed = pca.fit_transform(features)
    tensors = (
        ("Original features", features, (196, 768)),
        ("Mean", pca.mean, (768,)),
        ("Principal components", pca.components, (3, 768)),
        ("Transformed features", transformed, (196, 3)),
        ("Explained variance", pca.explained_variance, (3,)),
        ("Explained variance ratios", pca.explained_variance_ratio, (3,)),
    )
    for label, tensor, shape in tensors:
        if tensor.shape != shape or not torch.isfinite(tensor).all():
            raise AssertionError(f"{label}: expected finite values and shape {shape}")
        print(f"{label} shape: {tuple(tensor.shape)}")
    print(f"Explained variance: {pca.explained_variance.tolist()}")
    print(f"Explained variance ratios: {pca.explained_variance_ratio.tolist()}")
    print(f"Total explained variance ratio: {pca.explained_variance_ratio.sum().item():.6f}")
    print("1. Random features: PASS")

    components = pca.components
    identity = torch.eye(3, device=components.device, dtype=components.dtype)
    gram = components @ components.T
    error = (gram - identity).abs().max().item()

    # Reuse the fitted vectors in double precision to isolate Gram multiplication error.
    components64 = components.to(torch.float64)
    gram64 = components64 @ components64.T
    error64 = (gram64 - identity.to(torch.float64)).abs().max().item()

    print(f"Principal component Gram matrix:\n{gram}")
    print(f"Maximum absolute orthogonality error: {error:.9e}")
    print(f"Maximum absolute orthogonality error (float64 Gram): {error64:.9e}")
    print(f"Component dtype: {components.dtype}")
    print(f"Component device: {components.device}")
    print(f"Float32 matmul precision: {torch.get_float32_matmul_precision()}")
    driver = "gesvd" if components.is_cuda else "default (no driver argument)"
    print(f"SVD driver: {driver}")
    torch.testing.assert_close(gram, identity, atol=1e-5, rtol=1e-5)
    print("2. Orthogonality: PASS")

    latent = torch.randn(196, 3, device=device)
    projection = torch.randn(3, 768, device=device)
    low_rank = PCA(3).fit(latent @ projection)
    ratio = low_rank.explained_variance_ratio.sum()
    torch.testing.assert_close(ratio, torch.ones_like(ratio), atol=1e-5, rtol=0)
    print(f"3. Low-rank features: PASS ({ratio.item():.6%} explained)")

    constant = PCA(3)
    zeros = constant.fit_transform(torch.ones_like(features))
    torch.testing.assert_close(zeros, torch.zeros_like(zeros), atol=1e-6, rtol=0)
    torch.testing.assert_close(constant.explained_variance_ratio, torch.zeros(3, device=device))
    torch.testing.assert_close(constant.explained_variance, torch.zeros(3, device=device))
    if not torch.isfinite(constant.components).all() or not torch.isfinite(constant.mean).all():
        raise AssertionError("Constant features produced non-finite PCA state")
    print("4. Constant features: PASS")

    rgb_input = transformed.clone()
    rgb_input[:, 2] = 5
    rgb = normalize_rgb(rgb_input)
    if rgb.shape != (196, 3) or not ((rgb >= 0) & (rgb <= 1)).all():
        raise AssertionError("RGB normalization must return [196, 3] in [0, 1]")
    torch.testing.assert_close(rgb[:, :2].amin(dim=0), torch.zeros(2, device=device))
    torch.testing.assert_close(rgb[:, :2].amax(dim=0), torch.ones(2, device=device))
    torch.testing.assert_close(rgb[:, 2], torch.zeros(196, device=device))
    print("5. RGB normalization: PASS")

    mean, components = pca.mean.clone(), pca.components.clone()
    new_features = torch.randn(8, 768, device=device) + 2
    torch.testing.assert_close(pca.transform(new_features), (new_features - mean) @ components.T)
    torch.testing.assert_close(pca.mean, mean, atol=0, rtol=0)
    torch.testing.assert_close(pca.components, components, atol=0, rtol=0)
    print("6. Fit/transform separation: PASS")

    expect_error(TypeError, "torch.Tensor", lambda: PCA().fit([]))
    expect_error(ValueError, "two-dimensional", lambda: PCA().fit(features[0]))
    expect_error(ValueError, "two samples", lambda: PCA().fit(features[:1]))
    for value in (float("nan"), float("inf")):
        invalid = torch.full((4, 3), value, device=device)
        expect_error(ValueError, "finite", lambda: PCA().fit(invalid))
        expect_error(ValueError, "finite", lambda: normalize_rgb(invalid))
    expect_error(ValueError, "positive integer", lambda: PCA(0))
    expect_error(ValueError, "min(n_samples, n_features)", lambda: PCA(197).fit(features))
    expect_error(ValueError, "columns", lambda: pca.transform(features[:, :4]))
    expect_error(ValueError, "[N, 3]", lambda: normalize_rgb(features[:, :4]))
    expect_error(RuntimeError, "fitted", lambda: PCA().transform(features))
    print("7. Invalid inputs: PASS")


def main():
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(42)
    check(torch.device("cpu"))
    if torch.cuda.is_available():
        check(torch.device("cuda"))
    print("\nPCA Test: SUCCESS")


if __name__ == "__main__":
    main()

