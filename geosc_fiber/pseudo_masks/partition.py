"""Spherical clustering and normalized spectral bipartition."""
import numpy as np


def normalize_rows(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def spherical_kmeans(features: np.ndarray, k: int = 2, iterations: int = 50,
                     seed: int = 17) -> tuple[np.ndarray, np.ndarray, int]:
    """Cosine k-means with deterministic k-means++ and empty-cluster repair."""
    z = normalize_rows(features)
    if len(z) < k or k < 1 or iterations < 1 or not np.isfinite(z).all():
        raise ValueError("Invalid finite feature array / k / iterations")
    rng = np.random.default_rng(seed)
    indices = [int(rng.integers(len(z)))]
    for _ in range(1, k):
        distance = np.maximum(0, 1 - (z @ z[indices].T).max(axis=1))
        distance[indices] = 0
        probabilities = distance ** 2
        if probabilities.sum() > 1e-12:
            indices.append(int(rng.choice(len(z), p=probabilities / probabilities.sum())))
        else:
            indices.append(next(i for i in range(len(z)) if i not in indices))
    centers = z[indices].copy()
    old = None
    for step in range(iterations):
        similarities = z @ centers.T
        labels = similarities.argmax(axis=1)
        # A constant feature image can contain fewer than k distinct directions.
        for cluster in range(k):
            if not np.any(labels == cluster):
                counts = np.bincount(labels, minlength=k)
                movable = counts[labels] > 1
                distances = 1 - similarities[np.arange(len(z)), labels]
                distances[~movable] = -np.inf
                labels[int(np.argmax(distances))] = cluster
        if old is not None and np.array_equal(old, labels):
            break
        centers = normalize_rows(np.stack([z[labels == c].mean(axis=0) for c in range(k)]))
        old = labels.copy()
    return labels, centers, step + 1


def _normalized_cut(matrix):
    degree = matrix.sum(axis=1)
    inv = 1 / np.sqrt(np.maximum(degree, 1e-12))
    laplacian = np.eye(len(matrix)) - inv[:, None] * matrix * inv[None, :]
    try:
        from scipy.linalg import eigh
        values, vectors = eigh(laplacian, subset_by_index=(0, 1), check_finite=False)
        solver = "scipy.linalg.eigh"
    except ImportError:
        values, vectors = np.linalg.eigh(laplacian)
        solver = "numpy.linalg.eigh"
    vector = vectors[:, 1]
    if vector[np.argmax(np.abs(vector))] < 0:
        vector = -vector
    return vector, float(values[1]), solver


def spectral_partition(affinity: np.ndarray, grid: tuple[int, int]) -> tuple[np.ndarray, dict]:
    """Return both sides of one normalized cut, before assigning semantics."""
    n = grid[0] * grid[1]
    if affinity.shape != (n, n) or not np.isfinite(affinity).all():
        raise ValueError("Invalid affinity matrix")
    if n < 2:
        return np.zeros(grid, dtype=np.uint8), {"status": "insufficient_patches"}
    vector, lambda2, solver = _normalized_cut(affinity)
    labels = (vector > vector.mean()).reshape(grid).astype(np.uint8)
    status = "ok" if labels.any() and not labels.all() else "empty_partition"
    return labels, {"status": status, "lambda2": lambda2,
                    "near_disconnected": lambda2 < 1e-8, "solver": solver}
