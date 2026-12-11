import random
import unittest
from unittest.mock import patch

from src.caching import (
    LocalDissimilarityCache,
    build_distance_matrix_from_components,
    build_pairwise_component_cache,
    slice_pairwise_component_cache,
)
from src.data_loader import LabeledProduct, Product
from src import evaluation
from src.evaluation import (
    MSMParameters,
    bootstrap_indices,
    pairwise_metrics,
    run_bootstrap_evaluation,
)


class BootstrapTests(unittest.TestCase):
    def test_sampling_returns_unique_in_sample_and_out_of_sample_indices(self):
        training, testing = bootstrap_indices(20, random.Random(7))

        self.assertEqual(set(training) | set(testing), set(range(20)))
        self.assertFalse(set(training) & set(testing))
        self.assertGreater(len(training), 0)
        self.assertGreater(len(testing), 0)

    def test_stratified_sampling_keeps_model_id_groups_intact(self):
        model_ids = (
            ["s1", "s2", "s3", "s4", "s5"]
            + ["p1", "p1", "p2", "p2", "p3", "p3", "p4", "p4"]
            + ["t1", "t1", "t1", "t2", "t2", "t2"]
        )
        training, testing = bootstrap_indices(
            len(model_ids), random.Random(7), model_ids=model_ids
        )

        self.assertEqual(set(training) | set(testing), set(range(len(model_ids))))
        self.assertFalse(set(training) & set(testing))
        train_models = {model_ids[index] for index in training}
        test_models = {model_ids[index] for index in testing}
        self.assertFalse(train_models & test_models)
        self.assertGreater(len(train_models), 0)
        self.assertGreater(len(test_models), 0)


class PairwiseMetricTests(unittest.TestCase):
    def test_counts_all_four_pair_outcomes(self):
        metrics = pairwise_metrics(
            [(0, 1), (2, 3)],
            ["a", "a", "a", "b"],
        )

        self.assertEqual(
            (
                metrics.true_positive,
                metrics.false_positive,
                metrics.true_negative,
                metrics.false_negative,
            ),
            (1, 1, 2, 2),
        )
        self.assertAlmostEqual(metrics.precision, 0.5)
        self.assertAlmostEqual(metrics.recall, 1.0 / 3.0)
        self.assertAlmostEqual(metrics.f1, 0.4)

    def test_rejects_clusters_that_do_not_partition_the_products(self):
        with self.assertRaisesRegex(ValueError, "partition"):
            pairwise_metrics([(0, 1)], ["a", "b", "c"])

    def test_cross_shop_metrics_ignore_same_shop_pairs(self):
        metrics = pairwise_metrics(
            [(0, 1, 2), (3,)],
            ["model-a", "model-a", "model-a", "model-b"],
            ["shop-a", "shop-a", "shop-b", "shop-b"],
        )

        self.assertEqual(
            (
                metrics.true_positive,
                metrics.false_positive,
                metrics.true_negative,
                metrics.false_negative,
            ),
            (2, 0, 2, 0),
        )
        self.assertEqual(metrics.precision, 1.0)
        self.assertEqual(metrics.recall, 1.0)

    def test_cross_shop_metrics_validate_shop_count(self):
        with self.assertRaisesRegex(ValueError, "equal lengths"):
            pairwise_metrics([(0, 1)], ["a", "a"], ["shop-a"])


class CacheAndBootstrapEvaluationTests(unittest.TestCase):
    def test_local_dissimilarity_cache_reuses_same_matrix(self):
        cache = LocalDissimilarityCache()
        product = Product("amazon.com", "tv", {})
        calls = []

        def build():
            calls.append(True)
            return ((0.0,),)

        first = cache.get_or_build([product], (0.6, 0.0, 0.8, 0.65), build)
        second = cache.get_or_build([product], (0.6, 0.0, 0.8, 0.65), build)

        self.assertIs(first, second)
        self.assertEqual(len(calls), 1)

    def test_sliced_component_cache_matches_fresh_subset_cache(self):
        products = [
            Product("shop-a", "sony television 55", {"size": "55 inch"}),
            Product("shop-b", "sony television 55", {"size": "55 inch"}),
            Product("shop-c", "lg television 65", {"size": "65 inch"}),
            Product("shop-d", "sharp television 42", {"size": "42 inch"}),
        ]
        full_cache = build_pairwise_component_cache(
            products, alpha=0.6, gamma=0.8
        )
        indices = [3, 0, 2]
        subset_products = [products[index] for index in indices]
        sliced_cache = slice_pairwise_component_cache(full_cache, indices)
        fresh_cache = build_pairwise_component_cache(
            subset_products, alpha=0.6, gamma=0.8
        )

        self.assertEqual(
            build_distance_matrix_from_components(
                subset_products, sliced_cache, 0.65
            ),
            build_distance_matrix_from_components(
                subset_products, fresh_cache, 0.65
            ),
        )

    def test_sliced_component_cache_rejects_duplicate_and_invalid_indices(self):
        cache = build_pairwise_component_cache(
            [Product("shop-a", "tv", {}), Product("shop-b", "tv", {})],
            alpha=0.6,
            gamma=0.8,
        )

        with self.assertRaisesRegex(ValueError, "unique"):
            slice_pairwise_component_cache(cache, [0, 0])
        with self.assertRaisesRegex(ValueError, "outside"):
            slice_pairwise_component_cache(cache, [2])

    def test_fixed_parameter_bootstrap_runs_on_small_dataset(self):
        products = [
            LabeledProduct(Product("shop-a", "sony tv 1", {}), "model-a"),
            LabeledProduct(Product("shop-b", "sony tv 1", {}), "model-a"),
            LabeledProduct(Product("shop-c", "lg tv 2", {}), "model-b"),
            LabeledProduct(Product("shop-d", "lg tv 2", {}), "model-b"),
            LabeledProduct(Product("shop-e", "sharp tv 3", {}), "model-c"),
            LabeledProduct(Product("shop-f", "sharp tv 3", {}), "model-c"),
        ]
        parameters = MSMParameters(0.6, 0.8, 0.5, 0.65)

        summary = run_bootstrap_evaluation(
            products,
            bootstrap_count=2,
            seed=3,
            fixed_parameters=parameters,
        )

        self.assertEqual(len(summary.bootstrap_results), 2)
        self.assertGreaterEqual(summary.mean_f1, 0.0)
        self.assertLessEqual(summary.mean_f1, 1.0)

    def test_grid_search_runs_with_a_small_explicit_grid(self):
        products = [
            LabeledProduct(Product("shop-a", "sony tv 1", {}), "model-a"),
            LabeledProduct(Product("shop-b", "sony tv 1", {}), "model-a"),
            LabeledProduct(Product("shop-c", "lg tv 2", {}), "model-b"),
            LabeledProduct(Product("shop-d", "lg tv 2", {}), "model-b"),
            LabeledProduct(Product("shop-e", "sharp tv 3", {}), "model-c"),
            LabeledProduct(Product("shop-f", "sharp tv 3", {}), "model-c"),
        ]

        summary = run_bootstrap_evaluation(
            products,
            bootstrap_count=1,
            seed=3,
            alpha_values=[0.6],
            gamma_values=[0.8],
            epsilon_values=[0.2, 0.5],
            mu_values=[0.4, 0.65],
        )

        self.assertEqual(summary.bootstrap_results[0].parameters.beta, 0.0)
        self.assertIn(summary.bootstrap_results[0].parameters.mu, (0.4, 0.65))

    def test_grid_search_precomputes_components_once_for_each_alpha_gamma(self):
        products = [
            LabeledProduct(Product("shop-a", "sony tv 1", {}), "model-a"),
            LabeledProduct(Product("shop-b", "sony tv 1", {}), "model-a"),
            LabeledProduct(Product("shop-c", "lg tv 2", {}), "model-b"),
            LabeledProduct(Product("shop-d", "lg tv 2", {}), "model-b"),
        ]
        original_builder = evaluation.build_pairwise_component_cache
        with patch(
            "src.evaluation.build_pairwise_component_cache",
            wraps=original_builder,
        ) as component_builder:
            run_bootstrap_evaluation(
                products,
                bootstrap_count=3,
                seed=1,
                alpha_values=[0.6],
                gamma_values=[0.8],
                epsilon_values=[0.2, 0.5],
                mu_values=[0.4, 0.65],
            )

        self.assertEqual(component_builder.call_count, 1)
        self.assertEqual(len(component_builder.call_args.args[0]), len(products))

    def test_fixed_parameter_run_precomputes_full_components_once(self):
        products = [
            LabeledProduct(Product("shop-a", "sony tv 1", {}), "model-a"),
            LabeledProduct(Product("shop-b", "sony tv 1", {}), "model-a"),
            LabeledProduct(Product("shop-c", "lg tv 2", {}), "model-b"),
            LabeledProduct(Product("shop-d", "lg tv 2", {}), "model-b"),
        ]
        with patch(
            "src.evaluation.build_pairwise_component_cache",
            wraps=evaluation.build_pairwise_component_cache,
        ) as component_builder:
            run_bootstrap_evaluation(
                products,
                bootstrap_count=3,
                seed=1,
                fixed_parameters=MSMParameters(0.6, 0.8, 0.5, 0.65),
            )

        self.assertEqual(component_builder.call_count, 1)
        self.assertEqual(len(component_builder.call_args.args[0]), len(products))

    def test_grid_search_with_multiple_alpha_gamma_matches_fixed_parameter_eval(self):
        products = [
            LabeledProduct(Product("shop-a", "sony tv 55", {"size": "55"}), "model-a"),
            LabeledProduct(Product("shop-b", "sony tv 55", {"size": "55"}), "model-a"),
            LabeledProduct(Product("shop-c", "lg tv 65", {"size": "65"}), "model-b"),
            LabeledProduct(Product("shop-d", "lg tv 65", {"size": "65"}), "model-b"),
            LabeledProduct(Product("shop-e", "sharp tv 42", {"size": "42"}), "model-c"),
            LabeledProduct(Product("shop-f", "sharp tv 42", {"size": "42"}), "model-c"),
        ]
        with patch(
            "src.evaluation.build_pairwise_component_cache",
            wraps=evaluation.build_pairwise_component_cache,
        ) as component_builder:
            summary = run_bootstrap_evaluation(
                products,
                bootstrap_count=3,
                seed=5,
                alpha_values=[0.4, 0.6],
                gamma_values=[0.6, 0.8],
                epsilon_values=[0.2, 0.5],
                mu_values=[0.4, 0.65],
            )

        self.assertEqual(component_builder.call_count, 4)
        for index, result in enumerate(summary.bootstrap_results):
            replay = run_bootstrap_evaluation(
                products,
                bootstrap_count=3,
                seed=5,
                fixed_parameters=result.parameters,
            )
            self.assertEqual(
                result.training_metrics,
                replay.bootstrap_results[index].training_metrics,
            )
            self.assertEqual(
                result.test_metrics,
                replay.bootstrap_results[index].test_metrics,
            )

    def test_default_grid_search_uses_restricted_parameter_ranges(self):
        products = [
            LabeledProduct(Product("shop-a", "sony tv 55", {"size": "55"}), "model-a"),
            LabeledProduct(Product("shop-b", "sony tv 55", {"size": "55"}), "model-a"),
            LabeledProduct(Product("shop-c", "lg tv 65", {"size": "65"}), "model-b"),
            LabeledProduct(Product("shop-d", "lg tv 65", {"size": "65"}), "model-b"),
        ]
        with patch(
            "src.evaluation.build_pairwise_component_cache",
            wraps=evaluation.build_pairwise_component_cache,
        ) as component_builder, patch(
            "src.evaluation.clusterings_at_thresholds",
            wraps=evaluation.clusterings_at_thresholds,
        ) as clustering_mock:
            summary = run_bootstrap_evaluation(
                products,
                bootstrap_count=1,
                seed=2,
            )

        observed_ag = [
            (call.kwargs["alpha"], call.kwargs["gamma"])
            for call in component_builder.call_args_list
        ]
        self.assertEqual(
            observed_ag,
            [
                (alpha, gamma)
                for alpha in (0.5, 0.6, 0.7, 0.8, 0.9)
                for gamma in (0.6, 0.7, 0.8, 0.9)
            ],
        )
        self.assertEqual(clustering_mock.call_args_list[0].args[1], (0.3, 0.4, 0.5, 0.6, 0.7))
        # 20 (alpha, gamma) * 7 mu on training + 1 test evaluation for best parameters
        self.assertEqual(clustering_mock.call_count, 20 * 7 + 1)
        chosen = summary.bootstrap_results[0].parameters
        self.assertEqual(chosen.beta, 0.0)
        self.assertIn(chosen.alpha, (0.5, 0.6, 0.7, 0.8, 0.9))
        self.assertIn(chosen.gamma, (0.6, 0.7, 0.8, 0.9))
        self.assertIn(chosen.mu, (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0))
        self.assertIn(chosen.epsilon, (0.3, 0.4, 0.5, 0.6, 0.7))


if __name__ == "__main__":
    unittest.main()
