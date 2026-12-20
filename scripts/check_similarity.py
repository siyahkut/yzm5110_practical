"""Deterministic mathematical checks for patch cosine similarity."""

import torch

from five_s_assist.analysis.similarity import (
    cosine_similarity,
    get_patch_vector,
    get_region_vector,
    l2_normalize,
    patch_similarity,
    similarity_to_grid,
)


def expect_value_error(operation, message):
    try:
        operation()
    except ValueError as error:
        if message not in str(error):
            raise AssertionError(f"Expected {message!r} in {str(error)!r}") from error
    else:
        raise AssertionError(f"Expected ValueError containing {message!r}")


def close(actual, expected):
    torch.testing.assert_close(actual, torch.as_tensor(expected, device=actual.device), atol=1e-6, rtol=1e-6)


def run_check(label, operation):
    try:
        operation()
    except Exception as error:
        print(f"{label} FAIL ({type(error).__name__}: {error})")
        return False
    print(f"{label} PASS")
    return True


def cases(grid):
    x, y = grid[0]
    targets = grid.flatten(0, 1)
    zero = torch.zeros_like(x)

    def check_zero():
        close(cosine_similarity(x, zero), 0.0)
        close(cosine_similarity(zero, zero), 0.0)
        close(patch_similarity(zero, targets), [0.0] * 4)
        close(l2_normalize(zero), [0.0, 0.0, 0.0])

    def check_coordinates():
        expect_value_error(lambda: get_patch_vector(grid, -1, 0), "Patch coordinates")
        expect_value_error(lambda: get_patch_vector(grid, 0, 2), "Patch coordinates")
        expect_value_error(lambda: get_region_vector(grid, 0, 0, 0, 1), "Region")
        expect_value_error(lambda: get_region_vector(grid, 0, 3, 0, 1), "Region")

    def check_dimensions():
        expect_value_error(lambda: patch_similarity(x, grid), "shape")
        expect_value_error(lambda: patch_similarity(x, targets[:, :2]), "dimensions")
        expect_value_error(lambda: cosine_similarity(x, y[:2]), "dimensions")
        expect_value_error(lambda: similarity_to_grid(targets[:, 0], 3, 2), "grid dimensions")

    def check_nonfinite():
        for invalid in (float("nan"), float("inf")):
            bad = torch.full_like(x, invalid)
            expect_value_error(lambda: l2_normalize(bad), "finite")
            expect_value_error(lambda: cosine_similarity(x, bad), "finite")
            expect_value_error(lambda: patch_similarity(bad, targets), "finite")

    def check_self():
        for index, vector in enumerate(targets):
            close(patch_similarity(vector, targets)[index], 1.0)

    return [
        ("01 Identical vectors", lambda: close(cosine_similarity(x, x), 1.0)),
        ("02 Orthogonal vectors", lambda: close(cosine_similarity(x, y), 0.0)),
        ("03 Opposite vectors", lambda: close(cosine_similarity(x, -x), -1.0)),
        ("04 Zero vectors", check_zero),
        ("05 Unit norms", lambda: close(torch.linalg.vector_norm(l2_normalize(targets), dim=-1), [1.0] * 4)),
        ("06 Patch shape and values", lambda: close(patch_similarity(x, targets), [1.0, 0.0, -1.0, 0.0])),
        ("07 Patch selection", lambda: close(get_patch_vector(grid, 0, 1), [0.0, 3.0, 0.0])),
        ("08 Similarity grid", lambda: close(similarity_to_grid(patch_similarity(x, targets), 2, 2),
                                              [[1.0, 0.0], [-1.0, 0.0]])),
        ("09 Region query", lambda: close(get_region_vector(grid, 0, 1, 0, 2),
                                          [2 ** -0.5, 2 ** -0.5, 0.0])),
        ("10 Invalid coordinates", check_coordinates),
        ("11 Invalid dimensions", check_dimensions),
        ("12 Non-finite inputs", check_nonfinite),
        ("14 Nonzero patch self-similarity", check_self),
    ]


def main():
    torch.set_float32_matmul_precision("highest")
    grid = torch.tensor([[[2.0, 0.0, 0.0], [0.0, 3.0, 0.0]],
                         [[-1.0, 0.0, 0.0], [0.0, 0.0, 4.0]]])
    grids = [grid]
    if torch.cuda.is_available():
        grids.append(grid.cuda())
    results = []
    for device_grid in grids:
        for name, check in cases(device_grid):
            results.append(run_check(f"[{device_grid.device}] {name}", check))
    if len(grids) == 2:
        def compare_devices():
            for device_operation in (
                lambda data: get_region_vector(data, 0, 1, 0, 2),
                lambda data: patch_similarity(get_region_vector(data, 0, 1, 0, 2), data.flatten(0, 1)),
            ):
                cpu_result, cuda_result = [device_operation(data) for data in grids]
                if cuda_result.device.type != "cuda":
                    raise AssertionError("CUDA device was not preserved")
                close(cuda_result.cpu(), cpu_result)

        results.append(run_check("13 CPU/CUDA consistency", compare_devices))
    else:
        print("13 CPU/CUDA consistency SKIP (CUDA unavailable)")
    if not all(results):
        return 1
    print("Similarity Test: SUCCESS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

