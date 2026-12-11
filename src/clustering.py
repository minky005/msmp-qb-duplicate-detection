"""Constrained single-linkage hierarchical clustering."""

from typing import Dict, List, Sequence, Tuple

import numpy as np

DistanceMatrix = Sequence[Sequence[float]]
Cluster = Tuple[int, ...]


def _validated_distance_array(distance_matrix: DistanceMatrix) -> np.ndarray:
    if isinstance(distance_matrix, np.ndarray):
        if distance_matrix.ndim != 2 or distance_matrix.shape[0] != distance_matrix.shape[1]:
            raise ValueError("Distance matrix must be square")
        matrix = np.array(distance_matrix, dtype=np.float64, copy=True)
        size = matrix.shape[0]
    else:
        size = len(distance_matrix)
        if size == 0:
            return np.empty((0, 0), dtype=np.float64)
        if any(len(row) != size for row in distance_matrix):
            raise ValueError("Distance matrix must be square")
        matrix = np.array(distance_matrix, dtype=np.float64, copy=True)

    if size == 0:
        return matrix
    if np.any(np.diag(matrix) != 0.0):
        raise ValueError("Distance matrix diagonal must be zero")
    if np.any(matrix < 0.0):
        raise ValueError("Dissimilarities cannot be negative")
    if not np.array_equal(matrix, matrix.T):
        raise ValueError("Distance matrix must be symmetric")
    return matrix


def _cluster_hierarchy(
    distance_matrix: DistanceMatrix, max_epsilon: float
) -> Tuple[List[Tuple[int, int, int, float]], int]:
    """Build the constrained merge sequence through max_epsilon."""
    matrix = _validated_distance_array(distance_matrix)
    if not 0.0 <= max_epsilon <= 1.0:
        raise ValueError("epsilon must be between 0 and 1")

    size = matrix.shape[0]
    if size <= 1:
        return [], size

    # Mask self-links with inf so argmin only considers distinct clusters.
    np.fill_diagonal(matrix, np.inf)
    active = np.ones(size, dtype=bool)
    cluster_ids = list(range(size))
    row_min_idx = np.argmin(matrix, axis=1)
    row_min_val = matrix[np.arange(size), row_min_idx]

    next_cluster_id = size
    merges: List[Tuple[int, int, int, float]] = []
    while True:
        left = int(np.argmin(row_min_val))
        distance = float(row_min_val[left])
        if not np.isfinite(distance) or distance > max_epsilon:
            break

        right = int(row_min_idx[left])
        new_cluster = next_cluster_id
        next_cluster_id += 1
        merges.append((cluster_ids[left], cluster_ids[right], new_cluster, distance))
        cluster_ids[left] = new_cluster

        # Enforce max(d(left, k), d(right, k)) == inf => d(new, k) == inf.
        row_left = matrix[left]
        row_right = matrix[right]
        merged_row = np.minimum(row_left, row_right)
        merged_row[np.isinf(row_left) | np.isinf(row_right)] = np.inf
        matrix[left] = merged_row
        matrix[:, left] = merged_row
        matrix[right] = np.inf
        matrix[:, right] = np.inf
        active[right] = False
        row_min_val[right] = np.inf

        dirty = active & np.isfinite(row_min_val) & (
            (row_min_idx == left) | (row_min_idx == right)
        )
        dirty[left] = True
        dirty_indices = np.flatnonzero(dirty)
        if dirty_indices.size:
            sub_idx = np.argmin(matrix[dirty_indices], axis=1)
            row_min_idx[dirty_indices] = sub_idx
            row_min_val[dirty_indices] = matrix[dirty_indices, sub_idx]

    return merges, size


def _clusters_after_merges(
    size: int, merges: Sequence[Tuple[int, int, int, float]], count: int
) -> List[Cluster]:
    active = {index: (index,) for index in range(size)}
    for left, right, new_cluster, _ in merges[:count]:
        members = tuple(sorted(active.pop(left) + active.pop(right)))
        active[new_cluster] = members
    return sorted(active.values(), key=lambda cluster: cluster[0])


def clusterings_at_thresholds(
    distance_matrix: DistanceMatrix, epsilons: Sequence[float]
) -> Dict[float, List[Cluster]]:
    """Compute cluster partitions for multiple thresholds from one merge pass."""
    if not epsilons:
        return {}
    if any(not 0.0 <= epsilon <= 1.0 for epsilon in epsilons):
        raise ValueError("epsilon values must be between 0 and 1")

    unique_epsilons = sorted(set(float(value) for value in epsilons))
    merges, size = _cluster_hierarchy(distance_matrix, unique_epsilons[-1])
    results: Dict[float, List[Cluster]] = {}
    merge_count = 0
    for epsilon in unique_epsilons:
        while (
            merge_count < len(merges)
            and merges[merge_count][3] <= epsilon
        ):
            merge_count += 1
        results[epsilon] = _clusters_after_merges(size, merges, merge_count)
    return results


def constrained_hierarchical_clustering(
    distance_matrix: DistanceMatrix, epsilon: float
) -> List[Cluster]:
    """Cluster indices using constrained single linkage up to epsilon."""
    return clusterings_at_thresholds(distance_matrix, [epsilon])[float(epsilon)]
