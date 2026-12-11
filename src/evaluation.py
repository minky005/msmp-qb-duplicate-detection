"""Bootstrap sampling, grid search, and pairwise cluster evaluation."""

import itertools
import random
from collections import Counter
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .caching import (
    PairwiseComponentCache,
    build_distance_matrix_from_components,
    build_pairwise_component_cache,
    slice_pairwise_component_cache,
)
from .clustering import Cluster, clusterings_at_thresholds
from .data_loader import LabeledProduct, Product


@dataclass(frozen=True)
class PairwiseMetrics:
    true_positive: int
    false_positive: int
    true_negative: int
    false_negative: int
    precision: float
    recall: float
    f1: float


@dataclass(frozen=True)
class MSMParameters:
    alpha: float
    gamma: float
    epsilon: float
    mu: float

    @property
    def beta(self) -> float:
        """Beta is fixed at the paper's converged value."""
        return 0.0


@dataclass(frozen=True)
class BootstrapResult:
    parameters: MSMParameters
    test_metrics: PairwiseMetrics
    training_metrics: PairwiseMetrics
    training_size: int
    test_size: int


@dataclass(frozen=True)
class EvaluationSummary:
    bootstrap_results: Tuple[BootstrapResult, ...]
    mean_precision: float
    mean_recall: float
    mean_f1: float


def bootstrap_indices(
    product_count: int,
    rng: random.Random,
    model_ids: Optional[Sequence[str]] = None,
) -> Tuple[List[int], List[int]]:
    """Draw indices with replacement and return unique train/OOS index sets.

    When model_ids is provided, draws are performed at the model_id group level
    stratified by group size so duplicate groups are not split across train and
    test and each split retains ~63.2% / ~36.8% of duplicate groups.
    """
    if product_count < 0:
        raise ValueError("product_count cannot be negative")
    if model_ids is None:
        draws = (
            [rng.randrange(product_count) for _ in range(product_count)]
            if product_count
            else []
        )
        selected = set(draws)
        return sorted(selected), [
            index for index in range(product_count) if index not in selected
        ]

    if len(model_ids) != product_count:
        raise ValueError("model_ids length must match product_count")
    if product_count == 0:
        return [], []

    groups_by_model: Dict[str, List[int]] = {}
    for index, model_id in enumerate(model_ids):
        groups_by_model.setdefault(model_id, []).append(index)

    strata: Dict[int, List[List[int]]] = {}
    for group in groups_by_model.values():
        strata.setdefault(len(group), []).append(group)

    train_indices: List[int] = []
    test_indices: List[int] = []
    for size in sorted(strata):
        groups = strata[size]
        selected_groups = {rng.randrange(len(groups)) for _ in range(len(groups))}
        for group_index, group in enumerate(groups):
            if group_index in selected_groups:
                train_indices.extend(group)
            else:
                test_indices.extend(group)
    return sorted(train_indices), sorted(test_indices)


def pairwise_metrics(
    clusters: Sequence[Cluster],
    model_ids: Sequence[str],
    shops: Optional[Sequence[str]] = None,
) -> PairwiseMetrics:
    """Evaluate product pairs, optionally restricting metrics to cross-shop pairs."""
    if sum(len(cluster) for cluster in clusters) != len(model_ids):
        raise ValueError("Clusters must partition the evaluated products")
    if shops is not None and len(shops) != len(model_ids):
        raise ValueError("shops and model_ids must have equal lengths")
    flattened = [index for cluster in clusters for index in cluster]
    if sorted(flattened) != list(range(len(model_ids))):
        raise ValueError("Clusters must contain each product index exactly once")

    total_pairs = len(model_ids) * (len(model_ids) - 1) // 2
    total_same_model_pairs = sum(
        count * (count - 1) // 2 for count in Counter(model_ids).values()
    )
    true_positive = 0
    predicted_same_cluster_pairs = 0
    for cluster in clusters:
        predicted_pairs = len(cluster) * (len(cluster) - 1) // 2
        same_cluster_labels = Counter(model_ids[index] for index in cluster)
        cluster_true_positives = sum(
            count * (count - 1) // 2
            for count in same_cluster_labels.values()
        )
        if shops is not None:
            cluster_shop_counts = Counter(shops[index] for index in cluster)
            predicted_pairs -= sum(
                count * (count - 1) // 2
                for count in cluster_shop_counts.values()
            )
            label_shop_counts = Counter(
                (model_ids[index], shops[index]) for index in cluster
            )
            cluster_true_positives -= sum(
                count * (count - 1) // 2
                for count in label_shop_counts.values()
            )
        predicted_same_cluster_pairs += predicted_pairs
        true_positive += cluster_true_positives
    if shops is not None:
        same_shop_pairs = sum(
            count * (count - 1) // 2 for count in Counter(shops).values()
        )
        same_shop_gold_pairs = sum(
            count * (count - 1) // 2
            for count in Counter(zip(model_ids, shops)).values()
        )
        total_pairs -= same_shop_pairs
        total_same_model_pairs -= same_shop_gold_pairs
    false_positive = predicted_same_cluster_pairs - true_positive
    false_negative = total_same_model_pairs - true_positive
    true_negative = total_pairs - true_positive - false_positive - false_negative

    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive
        else 0.0
    )
    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative
        else 0.0
    )
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return PairwiseMetrics(
        true_positive,
        false_positive,
        true_negative,
        false_negative,
        precision,
        recall,
        f1,
    )


DEFAULT_ALPHA_VALUES = (0.5, 0.6, 0.7, 0.8, 0.9)
DEFAULT_GAMMA_VALUES = (0.6, 0.7, 0.8, 0.9)
DEFAULT_EPSILON_VALUES = (0.3, 0.4, 0.5, 0.6, 0.7)
DEFAULT_MU_VALUES = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


def _parameter_values(
    values: Optional[Iterable[float]], defaults: Tuple[float, ...]
) -> Tuple[float, ...]:
    result = tuple(values) if values is not None else defaults
    if not result or any(not 0.0 <= value <= 1.0 for value in result):
        raise ValueError("Parameter grid values must be between 0 and 1")
    return result


def _products(labeled_products: Sequence[LabeledProduct]) -> List[Product]:
    return [item.product for item in labeled_products]


def _evaluate_split(
    labeled_products: Sequence[LabeledProduct],
    parameters: MSMParameters,
    component_cache: PairwiseComponentCache,
) -> PairwiseMetrics:
    products = _products(labeled_products)
    matrix = build_distance_matrix_from_components(
        products, component_cache, parameters.mu
    )
    clusters = clusterings_at_thresholds(matrix, [parameters.epsilon])[
        parameters.epsilon
    ]
    return pairwise_metrics(
        clusters,
        [item.model_id for item in labeled_products],
        [item.product.shop for item in labeled_products],
    )


def _best_training_parameters_for_bootstraps(
    labeled_products: Sequence[LabeledProduct],
    bootstrap_splits: Sequence[Tuple[Sequence[int], Sequence[int]]],
    *,
    alpha_values: Tuple[float, ...],
    gamma_values: Tuple[float, ...],
    epsilon_values: Tuple[float, ...],
    mu_values: Tuple[float, ...],
    use_diagonal_filter: bool,
) -> List[BootstrapResult]:
    products = _products(labeled_products)
    split_data = [
        (
            train_indices,
            test_indices,
            [labeled_products[index].product for index in train_indices],
            [labeled_products[index].model_id for index in train_indices],
            [labeled_products[index].product.shop for index in train_indices],
            [labeled_products[index] for index in test_indices],
        )
        for train_indices, test_indices in bootstrap_splits
    ]
    best_parameters: List[Optional[MSMParameters]] = [
        None for _ in bootstrap_splits
    ]
    best_training_metrics: List[Optional[PairwiseMetrics]] = [
        None for _ in bootstrap_splits
    ]
    best_test_metrics: List[Optional[PairwiseMetrics]] = [
        None for _ in bootstrap_splits
    ]

    for alpha, gamma in dict.fromkeys(itertools.product(alpha_values, gamma_values)):
        full_component_cache = build_pairwise_component_cache(
            products,
            alpha=alpha,
            gamma=gamma,
            use_diagonal_filter=use_diagonal_filter,
        )
        for split_index, (
            train_indices,
            test_indices,
            training_products,
            model_ids,
            shops,
            testing,
        ) in enumerate(split_data):
            training_components = slice_pairwise_component_cache(
                full_component_cache, train_indices
            )
            improved_parameters: Optional[MSMParameters] = None

            for mu in mu_values:
                matrix = build_distance_matrix_from_components(
                    training_products, training_components, mu
                )
                partitions = clusterings_at_thresholds(matrix, epsilon_values)
                for epsilon in epsilon_values:
                    metrics = pairwise_metrics(partitions[epsilon], model_ids, shops)
                    if (
                        best_training_metrics[split_index] is None
                        or metrics.f1 > best_training_metrics[split_index].f1
                    ):
                        improved_parameters = MSMParameters(
                            alpha, gamma, epsilon, mu
                        )
                        best_parameters[split_index] = improved_parameters
                        best_training_metrics[split_index] = metrics

            if improved_parameters is not None:
                testing_components = slice_pairwise_component_cache(
                    full_component_cache, test_indices
                )
                best_test_metrics[split_index] = _evaluate_split(
                    testing,
                    improved_parameters,
                    testing_components,
                )

    results = []
    for index, (train_indices, test_indices) in enumerate(bootstrap_splits):
        parameters = best_parameters[index]
        training_metrics = best_training_metrics[index]
        test_metrics = best_test_metrics[index]
        if parameters is None or training_metrics is None or test_metrics is None:
            raise RuntimeError("Grid search did not evaluate any parameter tuple")
        results.append(
            BootstrapResult(
                parameters,
                test_metrics,
                training_metrics,
                len(train_indices),
                len(test_indices),
            )
        )
    return results


def run_bootstrap_evaluation(
    labeled_products: Sequence[LabeledProduct],
    *,
    bootstrap_count: int = 5,
    seed: Optional[int] = None,
    alpha_values: Optional[Iterable[float]] = None,
    gamma_values: Optional[Iterable[float]] = None,
    epsilon_values: Optional[Iterable[float]] = None,
    mu_values: Optional[Iterable[float]] = None,
    fixed_parameters: Optional[MSMParameters] = None,
    use_diagonal_filter: bool = False,
) -> EvaluationSummary:
    """Run bootstrap evaluation using fixed paper parameters or grid-search tuning.

    By default, beta is fixed at 0.0 and grid search explores alpha in
    (0.5, 0.6, 0.7, 0.8, 0.9), gamma in (0.6, 0.7, 0.8, 0.9), mu in
    (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0), and epsilon in
    (0.3, 0.4, 0.5, 0.6, 0.7) (700 combinations). Pass fixed_parameters for
    the paper-parameter sanity check instead.
    """
    if bootstrap_count < 1:
        raise ValueError("bootstrap_count must be positive")
    if not labeled_products:
        raise ValueError("At least one labeled product is required")

    rng = random.Random(seed)
    alpha_grid = _parameter_values(alpha_values, DEFAULT_ALPHA_VALUES)
    gamma_grid = _parameter_values(gamma_values, DEFAULT_GAMMA_VALUES)
    epsilon_grid = _parameter_values(epsilon_values, DEFAULT_EPSILON_VALUES)
    mu_grid = _parameter_values(mu_values, DEFAULT_MU_VALUES)
    model_ids = [item.model_id for item in labeled_products]
    bootstrap_splits = [
        bootstrap_indices(len(labeled_products), rng, model_ids=model_ids)
        for _ in range(bootstrap_count)
    ]
    results = []

    if fixed_parameters is None:
        results = _best_training_parameters_for_bootstraps(
            labeled_products,
            bootstrap_splits,
            alpha_values=alpha_grid,
            gamma_values=gamma_grid,
            epsilon_values=epsilon_grid,
            mu_values=mu_grid,
            use_diagonal_filter=use_diagonal_filter,
        )
    else:
        full_component_cache = build_pairwise_component_cache(
            _products(labeled_products),
            alpha=fixed_parameters.alpha,
            gamma=fixed_parameters.gamma,
            use_diagonal_filter=use_diagonal_filter,
        )
        for train_indices, test_indices in bootstrap_splits:
            training = [labeled_products[index] for index in train_indices]
            testing = [labeled_products[index] for index in test_indices]
            training_components = slice_pairwise_component_cache(
                full_component_cache, train_indices
            )
            testing_components = slice_pairwise_component_cache(
                full_component_cache, test_indices
            )
            best_parameters = fixed_parameters
            training_metrics = _evaluate_split(
                training, best_parameters, training_components
            )
            test_metrics = _evaluate_split(
                testing, best_parameters, testing_components
            )
            results.append(
                BootstrapResult(
                    best_parameters,
                    test_metrics,
                    training_metrics,
                    len(training),
                    len(testing),
                )
            )

    count = float(len(results))
    return EvaluationSummary(
        tuple(results),
        sum(result.test_metrics.precision for result in results) / count,
        sum(result.test_metrics.recall for result in results) / count,
        sum(result.test_metrics.f1 for result in results) / count,
    )
