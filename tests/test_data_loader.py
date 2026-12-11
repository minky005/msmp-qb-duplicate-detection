import json
import unittest
from dataclasses import fields
from pathlib import Path
from tempfile import TemporaryDirectory

from src.data_loader import (
    LabeledProduct,
    Product,
    canonicalize_model_id,
    diff_brand,
    diff_diagonal,
    extract_brand,
    load_products,
    normalize_text,
    screen_diagonal,
)


class TextPreprocessingTests(unittest.TestCase):
    def test_normalize_text_lowercases_removes_punctuation_and_collapses_spaces(self):
        self.assertEqual(
            normalize_text("  LG/SONY,  55\"  TV "), "lg sony 55 inch tv"
        )

    def test_normalize_text_standardizes_common_units(self):
        self.assertEqual(normalize_text('55-inches 60 hertz 28-1/2"'), "55 inch 60 hz 28.5 inch")

    def test_normalize_text_preserves_punctuated_model_identifiers(self):
        self.assertEqual(
            normalize_text("Samsung UN55-HU9000 television"),
            "samsung un55hu9000 television",
        )

    def test_screen_diagonal_parses_integer_decimal_and_mixed_fraction(self):
        self.assertEqual(
            screen_diagonal(Product("amazon.com", "tv", {"screen size": "55 inch"})),
            55.0,
        )
        self.assertEqual(
            screen_diagonal(
                Product(
                    "amazon.com",
                    "tv",
                    {"screen size measured diagonally": "28.5 inch"},
                )
            ),
            28.5,
        )
        self.assertEqual(
            screen_diagonal(
                Product(
                    "amazon.com",
                    "tv",
                    {"screen size": "70 inch class 69.5 inch diagonal"},
                )
            ),
            69.5,
        )
        self.assertEqual(
            screen_diagonal(
                Product(
                    "amazon.com",
                    "tv",
                    {"screen size measured diagonally": "28 1 2 inch"},
                )
            ),
            28.5,
        )

    def test_diff_diagonal_requires_both_sizes_and_detects_conflicts(self):
        size55 = Product("amazon.com", "tv", {"screen size": '55"'})
        size65 = Product("bestbuy.com", "tv", {"screen size": "65 inches"})
        unknown = Product("newegg.com", "generic television", {})

        self.assertTrue(diff_diagonal(size55, size65))
        self.assertFalse(
            diff_diagonal(
                Product("amazon.com", "tv", {"screen size": "70 inch"}),
                Product("bestbuy.com", "tv", {"screen size": "69.5 inch"}),
            )
        )
        self.assertFalse(
            diff_diagonal(
                Product(
                    "amazon.com",
                    "tv",
                    {"screen size measured diagonally": "49.125 inch"},
                ),
                Product("bestbuy.com", "tv", {"screen size": "50 inch"}),
            )
        )
        self.assertFalse(diff_diagonal(size55, unknown))
        self.assertFalse(
            diff_diagonal(size55, Product("bestbuy.com", "tv 55 inch", {}))
        )

    def test_brand_feature_is_preferred_over_title(self):
        self.assertEqual(
            extract_brand("Sony 55 inch television", {"Brand": "LG Electronics"}),
            "lg",
        )

    def test_brand_falls_back_to_title(self):
        self.assertEqual(extract_brand("Samsung 55 inch television", {}), "samsung")

    def test_unknown_brand_is_not_inferred(self):
        self.assertIsNone(extract_brand("Generic television", {"Brand": "Unknown"}))

    def test_diff_brand_requires_two_identified_brands(self):
        sony = Product("amazon.com", "Sony TV", {}, "sony")
        unknown = Product("bestbuy.com", "Generic TV", {})
        lg = Product("newegg.com", "LG TV", {}, "lg")

        self.assertFalse(diff_brand(sony, unknown))
        self.assertTrue(diff_brand(sony, lg))

    def test_model_id_canonicalization_ignores_punctuation_and_case(self):
        self.assertEqual(canonicalize_model_id("TC-L47DT50"), "tcl47dt50")
        self.assertEqual(canonicalize_model_id("tcl47dt50"), "tcl47dt50")

    def test_model_id_canonicalization_rejects_empty_identifiers(self):
        with self.assertRaisesRegex(ValueError, "at least one"):
            canonicalize_model_id("---")


class DatasetLoadingTests(unittest.TestCase):
    def test_loader_normalizes_and_keeps_model_id_outside_detection_product(self):
        dataset = {
            "group-1": [
                {
                    "shop": "amazon.com",
                    "title": "SONY/55, Television",
                    "modelID": "group-1",
                    "featuresMap": {"Brand": "Sony", "Screen/Size": "  55\"  inch "},
                }
            ]
        }

        with TemporaryDirectory() as directory:
            path = Path(directory) / "dataset.json"
            path.write_text(json.dumps(dataset), encoding="utf-8")
            loaded = load_products(path)

        self.assertEqual(len(loaded), 1)
        self.assertIsInstance(loaded[0], LabeledProduct)
        self.assertEqual(loaded[0].model_id, "group1")
        self.assertEqual(loaded[0].raw_model_id, "group-1")
        self.assertEqual(loaded[0].product.title, "sony 55 television")
        self.assertEqual(
            dict(loaded[0].product.features_map),
            {"brand": "sony", "screen size": "55 inch"},
        )
        self.assertEqual(loaded[0].product.brand, "sony")
        self.assertNotIn("model_id", {field.name for field in fields(Product)})

    def test_punctuation_variants_share_the_evaluation_label(self):
        dataset = {
            "TC-L47DT50": [
                {
                    "shop": "amazon.com",
                    "title": "Panasonic TC-L47DT50",
                    "modelID": "TC-L47DT50",
                    "featuresMap": {},
                }
            ],
            "TCL47DT50": [
                {
                    "shop": "bestbuy.com",
                    "title": "Panasonic TCL47DT50",
                    "modelID": "TCL47DT50",
                    "featuresMap": {},
                }
            ],
        }

        with TemporaryDirectory() as directory:
            path = Path(directory) / "dataset.json"
            path.write_text(json.dumps(dataset), encoding="utf-8")
            loaded = load_products(path)

        self.assertEqual(loaded[0].model_id, loaded[1].model_id)
        self.assertNotEqual(loaded[0].raw_model_id, loaded[1].raw_model_id)

    def test_raw_label_mode_keeps_punctuation_variants_distinct(self):
        dataset = {
            "TC-L47DT50": [
                {
                    "shop": "amazon.com",
                    "title": "Panasonic TC-L47DT50",
                    "modelID": "TC-L47DT50",
                    "featuresMap": {},
                }
            ],
            "TCL47DT50": [
                {
                    "shop": "bestbuy.com",
                    "title": "Panasonic TCL47DT50",
                    "modelID": "TCL47DT50",
                    "featuresMap": {},
                }
            ],
        }

        with TemporaryDirectory() as directory:
            path = Path(directory) / "dataset.json"
            path.write_text(json.dumps(dataset), encoding="utf-8")
            loaded = load_products(path, label_mode="raw")

        self.assertEqual(
            [product.model_id for product in loaded],
            ["TC-L47DT50", "TCL47DT50"],
        )

    def test_loader_rejects_mismatched_ground_truth_group(self):
        dataset = {
            "group-1": [
                {
                    "shop": "amazon.com",
                    "title": "Sony TV",
                    "modelID": "group-2",
                    "featuresMap": {},
                }
            ]
        }

        with TemporaryDirectory() as directory:
            path = Path(directory) / "dataset.json"
            path.write_text(json.dumps(dataset), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "expected group label"):
                load_products(path)

    def test_default_loader_reads_all_dataset_products(self):
        products = load_products()

        self.assertEqual(len(products), 1624)
        self.assertEqual(
            {product.product.shop for product in products},
            {"amazon.com", "bestbuy.com", "newegg.com", "thenerds.net"},
        )


if __name__ == "__main__":
    unittest.main()
