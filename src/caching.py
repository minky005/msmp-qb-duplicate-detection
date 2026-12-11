"""Global string and per-parameter dissimilarity caching."""

from dataclasses import dataclass
from typing import AbstractSet, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .data_loader import Product
from .similarities import (
    PairSimilarity,
    calculate_similarity_components,
    dissimilarity_from_components,
)

ParameterKey = Tuple[float, float, float, bool]
DistanceMatrix = Tuple[Tuple[float, ...], ...]
PairComponent = Tuple[int, int, Optional[PairSimilarity]]


@dataclass(frozen=True)
class PairwiseComponentCache:
    """Computed pair components for one fixed alpha/gamma setting."""

    product_count: int
    components: Tuple[PairComponent, ...]


class LocalDissimilarityCache:
    """Keep the most recent pairwise matrix and reuse it across epsilon cuts."""

    def __init__(self) -> None:
        self._key: Optional[Tuple[ParameterKey, Tuple[int, ...]]] = None
        self._matrix: DistanceMatrix = ()

    def get_or_build(
        self,
        products: Sequence[Product],
        parameters: ParameterKey,
        builder: Callable[[], DistanceMatrix],
    ) -> DistanceMatrix:
        key = (parameters, tuple(id(product) for product in products))
        if self._key != key:
            self._matrix = builder()
            self._key = key
        return self._matrix


def build_pairwise_dissimilarity_matrix(
    products: Sequence[Product],
    *,
    alpha: float,
    gamma: float,
    mu: float,
    use_diagonal_filter: bool = False,
) -> DistanceMatrix:
    """Build a symmetric distance matrix from one reusable component pass."""
    components = build_pairwise_component_cache(
        products,
        alpha=alpha,
        gamma=gamma,
        use_diagonal_filter=use_diagonal_filter,
    )
    return build_distance_matrix_from_components(products, components, mu)


def build_pairwise_component_cache(
    products: Sequence[Product],
    *,
    alpha: float,
    gamma: float,
    use_diagonal_filter: bool = False,
    candidate_pairs: Optional[AbstractSet[Tuple[int, int]]] = None,
) -> PairwiseComponentCache:
    """Calculate all pair components (or only candidate pairs) before sweeping mu and epsilon."""
    components: List[PairComponent] = []
    for left in range(len(products)):
        for right in range(left + 1, len(products)):
            if candidate_pairs is not None and (left, right) not in candidate_pairs:
                pair_components = None
            else:
                pair_components = calculate_similarity_components(
                    products[left],
                    products[right],
                    alpha=alpha,
                    gamma=gamma,
                    use_diagonal_filter=use_diagonal_filter,
                )
            components.append((left, right, pair_components))
    return PairwiseComponentCache(len(products), tuple(components))


def build_candidate_distance_matrix(
    products: Sequence[Product],
    candidate_pairs: Iterable[Tuple[int, int]],
    *,
    alpha: float,
    gamma: float,
    mu: float,
    use_diagonal_filter: bool = False,
    pair_cache: Optional[Dict[Tuple[int, int], Optional[PairSimilarity]]] = None,
    product_indices: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """Build an n x n NumPy distance matrix evaluating only candidate pairs."""
    size = len(products)
    if product_indices is not None and len(product_indices) != size:
        raise ValueError("product_indices length must match products")

    matrix = np.full((size, size), np.inf, dtype=np.float64)
    np.fill_diagonal(matrix, 0.0)
    for left, right in candidate_pairs:
        if left == right:
            continue
        if left > right:
            left, right = right, left
        if not (0 <= left < size and 0 <= right < size):
            raise ValueError("Candidate pair index out of range")

        if pair_cache is not None:
            key_left = product_indices[left] if product_indices is not None else left
            key_right = product_indices[right] if product_indices is not None else right
            cache_key = (key_left, key_right) if key_left < key_right else (key_right, key_left)
            if cache_key in pair_cache:
                components = pair_cache[cache_key]
            else:
                components = calculate_similarity_components(
                    products[left],
                    products[right],
                    alpha=alpha,
                    gamma=gamma,
                    use_diagonal_filter=use_diagonal_filter,
                )
                pair_cache[cache_key] = components
        else:
            components = calculate_similarity_components(
                products[left],
                products[right],
                alpha=alpha,
                gamma=gamma,
                use_diagonal_filter=use_diagonal_filter,
            )

        distance = dissimilarity_from_components(
            components,
            len(products[left].features_map),
            len(products[right].features_map),
            mu,
        )
        matrix[left, right] = distance
        matrix[right, left] = distance
    return matrix


def slice_pairwise_component_cache(
    component_cache: PairwiseComponentCache,
    indices: Sequence[int],
) -> PairwiseComponentCache:
    """Select and re-index cached pairs for a unique subset of products."""
    if len(set(indices)) != len(indices):
        raise ValueError("Subset indices must be unique")
    if any(index < 0 or index >= component_cache.product_count for index in indices):
        raise ValueError("Subset index is outside the component cache")

    subset_components: List[PairComponent] = []
    for subset_left, full_left in enumerate(indices):
        for subset_right in range(subset_left + 1, len(indices)):
            full_right = indices[subset_right]
            left, right = sorted((full_left, full_right))
            component_index = (
                left * (2 * component_cache.product_count - left - 1) // 2
                + right
                - left
                - 1
            )
            _, _, components = component_cache.components[component_index]
            subset_components.append((subset_left, subset_right, components))
    return PairwiseComponentCache(len(indices), tuple(subset_components))


def build_distance_matrix_from_components(
    products: Sequence[Product],
    component_cache: PairwiseComponentCache,
    mu: float,
) -> DistanceMatrix:
    """Build a dissimilarity matrix without recomputing pair components."""
    if len(products) != component_cache.product_count:
        raise ValueError("Component cache belongs to a different product set")
    rows = [[0.0] * len(products) for _ in products]
    for left, right, components in component_cache.components:
        distance = dissimilarity_from_components(
            components,
            len(products[left].features_map),
            len(products[right].features_map),
            mu,
        )
        rows[left][right] = distance
        rows[right][left] = distance
    return tuple(tuple(row) for row in rows)
