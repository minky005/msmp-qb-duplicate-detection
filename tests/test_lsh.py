import math
import unittest

from src.caching import build_candidate_distance_matrix
from src.data_loader import LabeledProduct, Product
from src.evaluation import MSMParameters
from src.lsh import (
    FEATURE_EXTRACTORS,
    build_minhash_signatures,
    default_band_row_configs,
    evaluate_all_pairs_baseline,
    evaluate_lsh_candidates,
    extract_bpmg_features,
    extract_msmp_features,
    extract_msmp_plus_features,
    lsh_candidate_pairs,
    run_lsh_sweep,
)


class LSHFeatureExtractorTests(unittest.TestCase):
    def test_msmp_extracts_title_model_words_only(self):
        product = Product(
            "newegg.com",
            "sharp 70 inch 1080p 120hz led hdtv lc70le650u",
            {"weight": "68.3 lbs", "model": "lc70le650u"},
        )
        self.assertEqual(
            extract_msmp_features(product),
            {"1080p", "120hz", "lc70le650u"},
        )

    def test_msmp_plus_cleans_units_and_extracts_kvp_numeric_and_model_words(self):
        product = Product(
            "bestbuy.com",
            "sharp 23 inch 120 hz hdtv lc23le",
            {"weight": "20.8 lbs", "contrast": "50000:1", "model": "lc23le"},
        )
        features = extract_msmp_plus_features(product)
        self.assertIn("23inch", features)
        self.assertIn("120hz", features)
        self.assertIn("lc23le", features)
        self.assertIn("20.8", features)
        self.assertIn("50000:1", features)

    def test_bpmg_extracts_model_3grams_and_key_scoped_physical_specs(self):
        product = Product(
            "newegg.com",
            "samsung 54.6 inch 1080p 120hz 3d led hdtv un55f6300",
            {
                "screen size measured diagonally": "54.6 inch",
                "maximum resolution": "1920 x 1080",
                "aspect ratio": "16 9",
                "power": "ac 120v 60hz",
                "weight": "20.8 lbs",
            },
            brand="samsung",
        )
        features = extract_bpmg_features(product)
        self.assertIn("bpmg", FEATURE_EXTRACTORS)
        self.assertIn("mw3:##u", features)
        self.assertIn("mw3:#un", features)
        self.assertIn("mw3:un5", features)
        self.assertIn("mw3:0##", features)
        # Unit/spec tokens must not be sliced into mw3 3-grams
        self.assertNotIn("mw3:80p", features)
        self.assertNotIn("mw3:0hz", features)
        self.assertNotIn("mw3:inc", features)
        self.assertNotIn("mw3:lbs", features)
        self.assertNotIn("mw3:#3d", features)
        # Key-scoped physical specs
        self.assertIn("brand:samsung", features)
        self.assertIn("diag:55", features)
        self.assertIn("hz:120", features)
        self.assertNotIn("hz:60", features)  # ignored in power KVP
        self.assertIn("res:1080p", features)
        self.assertIn("panel:led", features)
        self.assertIn("aspect:16x9", features)


class MinHashAndBandingTests(unittest.TestCase):
    def test_empty_feature_sets_do_not_collide_in_buckets(self):
        signatures = build_minhash_signatures([set(), set(), {"a1"}], 20, seed=1)
        candidates = lsh_candidate_pairs(signatures, bands=20, rows=1)
        self.assertEqual(candidates, set())

    def test_minhash_and_banding_find_similar_cross_shop_pairs(self):
        sets = [
            {"a1", "b2", "c3", "d4"},
            {"a1", "b2", "c3", "d4"},
            {"a1", "b2", "c3", "d4"},
            {"x9", "y8", "z7", "w6"},
        ]
        shops = ["amazon.com", "amazon.com", "bestbuy.com", "newegg.com"]
        signatures = build_minhash_signatures(sets, 40, seed=7)
        candidates = lsh_candidate_pairs(signatures, bands=10, rows=4, shops=shops)
        # (0, 1) share a shop so they are skipped; (0, 2) and (1, 2) collide.
        self.assertEqual(candidates, {(0, 2), (1, 2)})

    def test_brand_compatible_bucketing_skips_known_brand_conflicts_only(self):
        sets = [
            {"a1", "b2", "c3", "d4"},
            {"a1", "b2", "c3", "d4"},
            {"a1", "b2", "c3", "d4"},
        ]
        shops = ["amazon.com", "bestbuy.com", "newegg.com"]
        brands = ["sony", "samsung", None]
        signatures = build_minhash_signatures(sets, 20, seed=3)
        candidates = lsh_candidate_pairs(
            signatures, bands=5, rows=4, shops=shops, brands=brands
        )
        # (0, 1) is sony vs samsung -> skipped; (0, 2) and (1, 2) involve None -> kept!
        self.assertEqual(candidates, {(0, 2), (1, 2)})

    def test_default_band_row_configs_returns_all_30_divisors_of_720(self):
        configs = default_band_row_configs()
        self.assertEqual(len(configs), 30)
        self.assertEqual(configs[0], (1, 720))
        self.assertEqual(configs[-1], (720, 1))
        self.assertTrue(all(bands * rows == 720 for bands, rows in configs))

    def test_lsh_metrics_compute_pc_pq_f1_star_and_fraction(self):
        model_ids = ["m1", "m1", "m2", "m3"]
        shops = ["shop-a", "shop-b", "shop-a", "shop-b"]
        # Possible cross-shop pairs: (0,1), (0,3), (1,2), (2,3) -> 4 total, 1 true duplicate (0,1)
        metrics = evaluate_lsh_candidates({(0, 1), (0, 3)}, model_ids, shops)
        self.assertEqual(metrics.candidate_count, 2)
        self.assertEqual(metrics.total_possible_pairs, 4)
        self.assertAlmostEqual(metrics.fraction_of_comparisons, 0.5)
        self.assertAlmostEqual(metrics.pair_completeness, 1.0)
        self.assertAlmostEqual(metrics.pair_quality, 0.5)
        self.assertAlmostEqual(metrics.f1_star, 2.0 / 3.0)


class CandidateMatrixAndSweepTests(unittest.TestCase):
    def test_build_candidate_distance_matrix_leaves_non_candidates_infinite(self):
        products = [
            Product("shop-a", "sony 55 inch xbr55", {}),
            Product("shop-b", "sony 55 inch xbr55", {}),
            Product("shop-c", "lg 42 inch ln42", {}),
        ]
        pair_cache = {}
        matrix = build_candidate_distance_matrix(
            products,
            {(0, 1)},
            alpha=0.6,
            gamma=0.8,
            mu=0.65,
            pair_cache=pair_cache,
            product_indices=[10, 20, 30],
        )
        self.assertTrue(math.isfinite(matrix[0, 1]))
        self.assertTrue(math.isinf(matrix[0, 2]))
        self.assertTrue(math.isinf(matrix[1, 2]))
        self.assertIn((10, 20), pair_cache)

    def test_run_lsh_sweep_returns_averaged_results_per_method(self):
        labeled = [
            LabeledProduct(Product("shop-a", "sony 55 inch xbr55a", {}), "m1"),
            LabeledProduct(Product("shop-b", "sony 55 inch xbr55a", {}), "m1"),
            LabeledProduct(Product("shop-c", "lg 42 inch ln4200", {}), "m2"),
            LabeledProduct(Product("shop-d", "lg 42 inch ln4200", {}), "m2"),
            LabeledProduct(Product("shop-e", "sharp 60 inch lc60le", {}), "m3"),
            LabeledProduct(Product("shop-f", "sharp 60 inch lc60le", {}), "m3"),
        ]
        results = run_lsh_sweep(
            labeled,
            {"msmp": extract_msmp_features, "msmp+": extract_msmp_plus_features},
            band_row_configs=[(10, 2), (20, 1)],
            msm_parameters=MSMParameters(0.7, 0.8, 0.4, 0.8),
            bootstrap_count=2,
            seed=42,
        )
        self.assertEqual(set(results.keys()), {"msmp", "msmp+"})
        self.assertEqual(len(results["msmp"]), 2)
        self.assertEqual(len(results["msmp+"]), 2)

        pair_cache = {}
        baseline_f1 = evaluate_all_pairs_baseline(
            labeled,
            msm_parameters=MSMParameters(0.7, 0.8, 0.4, 0.8),
            bootstrap_count=2,
            seed=42,
            pair_cache=pair_cache,
        )
        self.assertGreaterEqual(baseline_f1, 0.0)
        self.assertLessEqual(baseline_f1, 1.0)
        self.assertGreater(len(pair_cache), 0)


if __name__ == "__main__":
    unittest.main()
