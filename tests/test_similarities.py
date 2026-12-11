import unittest

from src.data_loader import Product
from src.similarities import (
    PairSimilarity,
    aggregate_similarity,
    calculate_dissimilarity,
    calculate_similarity_components,
    calc_sim,
    tmwm_sim,
)


class CalcSimTests(unittest.TestCase):
    def test_is_case_and_punctuation_insensitive(self):
        self.assertEqual(calc_sim("Screen-Size / 50", "screen size, 50"), 1.0)

    def test_empty_strings_have_zero_similarity(self):
        self.assertEqual(calc_sim("", ""), 0.0)

    def test_unrelated_strings_have_zero_similarity(self):
        self.assertEqual(calc_sim("abc", "xyz"), 0.0)


class TMWMTests(unittest.TestCase):
    def test_model_number_mismatch_vetoes_titles(self):
        self.assertEqual(
            tmwm_sim("Sony XBR55 television", "Sony XBR65 television", 1.0, 0.0),
            -1.0,
        )

    def test_identical_model_word_matches(self):
        self.assertGreater(
            tmwm_sim("Sony XBR55 television", "Sony XBR55 television", 1.0, 0.0),
            0.0,
        )

    def test_short_unit_and_feature_tokens_do_not_veto_titles(self):
        self.assertGreater(
            tmwm_sim(
                "Samsung 2D TV UN46F6300",
                "Samsung 3D TV UN46F6300",
                1.0,
                0.0,
            ),
            0.0,
        )
        self.assertGreater(
            tmwm_sim(
                "Samsung 60Hz TV UN46F6300",
                "Samsung 120Hz TV UN46F6300",
                1.0,
                0.0,
            ),
            0.0,
        )
        self.assertGreater(
            tmwm_sim("Sony 720p TV", "Sony 1080p TV", 1.0, 0.0),
            0.0,
        )
        self.assertEqual(
            tmwm_sim(
                "Samsung UN46F6300 TV",
                "Samsung UN55F6300 TV",
                1.0,
                0.0,
            ),
            -1.0,
        )


class PairSimilarityTests(unittest.TestCase):
    def make_product(self, shop, title, features, brand=None):
        return Product(shop, title, features, brand)

    def test_same_shop_pair_is_blocked(self):
        left = self.make_product("amazon.com", "TV 55X", {}, "sony")
        right = self.make_product("amazon.com", "TV 55X", {}, "sony")

        self.assertIsNone(
            calculate_similarity_components(
                left, right, alpha=0.6, gamma=0.8
            )
        )

    def test_conflicting_identified_brands_are_blocked(self):
        left = self.make_product("amazon.com", "TV 55X", {}, "Sony")
        right = self.make_product("bestbuy.com", "TV 55X", {}, "LG")

        self.assertIsNone(
            calculate_similarity_components(
                left, right, alpha=0.6, gamma=0.8
            )
        )

    def test_unmatched_feature_values_feed_model_word_similarity(self):
        left = self.make_product(
            "amazon.com", "Sony television", {"Model": "XBR55A"}
        )
        right = self.make_product(
            "bestbuy.com", "Sony television", {"Product code": "XBR55A"}
        )

        result = calculate_similarity_components(
            left, right, alpha=1.0, gamma=1.0
        )

        self.assertIsNotNone(result)
        self.assertEqual(result.matched_feature_count, 0)
        self.assertEqual(result.mw_perc, 1.0)

    def test_key_matching_is_one_to_one(self):
        left = self.make_product(
            "amazon.com", "Sony television", {"Resolution": "1080p"}
        )
        right = self.make_product(
            "bestbuy.com",
            "Sony television",
            {"Resolution": "1080p", "Resolution info": "1080p"},
        )

        result = calculate_similarity_components(
            left, right, alpha=0.5, gamma=0.2
        )

        self.assertIsNotNone(result)
        self.assertEqual(result.matched_feature_count, 1)
        self.assertEqual(result.avg_sim, 1.0)

    def test_title_veto_uses_feature_and_model_word_weights(self):
        components = PairSimilarity(
            avg_sim=0.8,
            matched_feature_count=1,
            mw_perc=0.2,
            title_sim=-1.0,
        )

        self.assertAlmostEqual(aggregate_similarity(components, 2, 4, 0.65), 0.5)

    def test_title_similarity_uses_mu_weight(self):
        components = PairSimilarity(
            avg_sim=0.8,
            matched_feature_count=1,
            mw_perc=0.2,
            title_sim=0.9,
        )

        self.assertAlmostEqual(aggregate_similarity(components, 2, 2, 0.6), 0.74)

    def test_empty_feature_maps_do_not_divide_by_zero(self):
        components = PairSimilarity(
            avg_sim=0.0,
            matched_feature_count=0,
            mw_perc=0.0,
            title_sim=0.8,
        )

        self.assertAlmostEqual(aggregate_similarity(components, 0, 0, 0.65), 0.52)

    def test_dissimilarity_is_infinite_for_same_shop(self):
        left = self.make_product("amazon.com", "Sony television", {})
        right = self.make_product("amazon.com", "Sony television", {})

        self.assertEqual(
            calculate_dissimilarity(
                left, right, alpha=0.6, gamma=0.8, mu=0.65
            ),
            float("inf"),
        )

    def test_diagonal_filter_is_optional(self):
        left = self.make_product(
            "amazon.com", "Sony television", {"screen size": "55 inch"}, "sony"
        )
        right = self.make_product(
            "bestbuy.com", "Sony television", {"screen size": "65 inch"}, "sony"
        )

        self.assertIsNotNone(
            calculate_similarity_components(
                left, right, alpha=0.6, gamma=0.8
            )
        )
        self.assertIsNone(
            calculate_similarity_components(
                left,
                right,
                alpha=0.6,
                gamma=0.8,
                use_diagonal_filter=True,
            )
        )
        self.assertEqual(
            calculate_dissimilarity(
                left,
                right,
                alpha=0.6,
                gamma=0.8,
                mu=0.65,
                use_diagonal_filter=True,
            ),
            float("inf"),
        )


if __name__ == "__main__":
    unittest.main()
