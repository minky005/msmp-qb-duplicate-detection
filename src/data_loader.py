"""Dataset loading and preprocessing for the MSM replication."""

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Union


TV_BRANDS = (
    "samsung",
    "lg",
    "sony",
    "sharp",
    "panasonic",
    "vizio",
    "toshiba",
    "philips",
    "mitsubishi",
    "sanyo",
    "insignia",
    "rca",
    "magnavox",
    "jvc",
    "hitachi",
    "haier",
    "westinghouse",
    "coby",
    "sunbritetv",
    "tcl",
    "hisense",
    "proscan",
    "element",
    "seiki",
    "sansui",
    "dynex",
    "emerson",
    "supersonic",
    "pioneer",
    "viewsonic",
    "nec",
    "optoma",
    "benq",
)


@dataclass(frozen=True)
class Product:
    """Fields used for duplicate detection; deliberately excludes ground truth."""

    shop: str
    title: str
    features_map: Mapping[str, str]
    brand: Optional[str] = None


@dataclass(frozen=True)
class LabeledProduct:
    """A detection product paired with its evaluation-only ground-truth label."""

    product: Product
    model_id: str
    raw_model_id: Optional[str] = None


def normalize_text(text: str) -> str:
    """Normalize text and common TV measurement units before tokenization."""
    normalized = unicodedata.normalize("NFKC", text).casefold()
    normalized = re.sub(
        r"(?<!\w)(\d+)\s*[-–]\s*(\d+)\s*/\s*(\d+)(?!\d)",
        lambda match: "{:.6g}".format(
            int(match.group(1))
            + int(match.group(2)) / int(match.group(3))
        ),
        normalized,
    )
    normalized = re.sub(r"\bhertz\b|\bhz\b", " hz ", normalized)
    normalized = re.sub(r"\binches\b|\binch\b", " inch ", normalized)
    normalized = re.sub(r'(?<=\d)\s*["″＂]', " inch ", normalized)
    normalized = re.sub(r"\binch(?:\s+inch)+\b", " inch ", normalized)

    def normalize_model_identifier(match: re.Match[str]) -> str:
        parts = re.split(r"[-./_]", match.group(0))
        if all(
            re.search(r"[a-z]", part) and re.search(r"\d", part)
            for part in parts
        ):
            return "".join(parts)
        return match.group(0)

    normalized = re.sub(
        r"(?<![a-z0-9])[a-z0-9]+(?:[-./_][a-z0-9]+)+(?![a-z0-9])",
        normalize_model_identifier,
        normalized,
    )
    cleaned = "".join(
        char
        if char == "." and 0 < index < len(normalized) - 1
        and normalized[index - 1].isdigit()
        and normalized[index + 1].isdigit()
        else " "
        if unicodedata.category(char)[0] in ("P", "S")
        else char
        for index, char in enumerate(normalized)
    )
    return " ".join(cleaned.split())


def canonicalize_model_id(model_id: str) -> str:
    """Normalize case and punctuation in an evaluation-only model identifier."""
    normalized = unicodedata.normalize("NFKC", model_id).casefold()
    canonical = "".join(char for char in normalized if char.isalnum())
    if not canonical:
        raise ValueError("modelID must contain at least one letter or digit")
    return canonical


def _find_known_brand(text: str) -> Optional[str]:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    for brand in sorted(TV_BRANDS, key=len, reverse=True):
        if re.search(r"(?<![a-z0-9])" + re.escape(brand) + r"(?![a-z0-9])", normalized):
            return brand
    return None


def extract_brand(title: str, features_map: Mapping[str, str]) -> Optional[str]:
    """Prefer a recognized Brand feature; otherwise identify a brand in the title."""
    for key, value in features_map.items():
        if normalize_text(key) == "brand":
            brand = _find_known_brand(value)
            if brand:
                return brand
    return _find_known_brand(title)


def diff_brand(product1: Product, product2: Product) -> bool:
    """Return True only when both products have known, different brands."""
    brand1 = product1.brand or extract_brand(product1.title, product1.features_map)
    brand2 = product2.brand or extract_brand(product2.title, product2.features_map)
    return bool(brand1 and brand2 and brand1.casefold() != brand2.casefold())


_SCREEN_DIAGONAL_KEYS = (
    "screen size measured diagonally",
    "screen size",
    "screen size class",
    "display size",
    "diagonal",
)
_DIAGONAL_ROUNDING_TOLERANCE_INCHES = 1.0


def _diagonal_from_text(text: str) -> Optional[float]:
    explicit_diagonal = re.search(
        r"(?<!\d)(\d+(?:\.\d+)?)\s+inch\s+diag(?:onal)?\b", text
    )
    if explicit_diagonal:
        return float(explicit_diagonal.group(1))

    mixed_fraction = re.search(
        r"(?<!\d)(\d+)\s+(\d+)\s+(\d+)\s+inch\b", text
    )
    if mixed_fraction:
        denominator = int(mixed_fraction.group(3))
        if denominator:
            return int(mixed_fraction.group(1)) + (
                int(mixed_fraction.group(2)) / denominator
            )

    measurement = re.search(r"(?<!\d)(\d+(?:\.\d+)?)\s+inch\b", text)
    if measurement:
        return float(measurement.group(1))
    return None


def screen_diagonal(product: Product) -> Optional[float]:
    """Extract screen size in inches from an explicit feature or title value."""
    for wanted_key in _SCREEN_DIAGONAL_KEYS:
        for key, value in product.features_map.items():
            if normalize_text(key) == wanted_key:
                diagonal = _diagonal_from_text(normalize_text(value))
                if diagonal is not None:
                    return diagonal
    return _diagonal_from_text(normalize_text(product.title))


def diff_diagonal(product1: Product, product2: Product) -> bool:
    """Return True for known diagonal conflicts beyond nominal-size rounding."""
    diagonal1 = screen_diagonal(product1)
    diagonal2 = screen_diagonal(product2)
    return (
        diagonal1 is not None
        and diagonal2 is not None
        and abs(diagonal1 - diagonal2) > _DIAGONAL_ROUNDING_TOLERANCE_INCHES
    )


def _dataset_path(path: Optional[Union[str, Path]]) -> Path:
    if path is not None:
        return Path(path).expanduser()

    project_dir = Path(__file__).resolve().parents[1]
    expected_path = project_dir / "data" / "TVs-all-merged.json"
    sibling_path = project_dir.parent / "TVs-all-merged.json"
    if expected_path.is_file():
        return expected_path
    if sibling_path.is_file():
        return sibling_path
    return expected_path


def _required_string(record: Mapping[str, object], key: str, context: str) -> str:
    value = record.get(key)
    if not isinstance(value, str):
        raise ValueError("{} must contain a string {!r}".format(context, key))
    return value


def load_products(
    path: Optional[Union[str, Path]] = None,
    *,
    label_mode: str = "canonical",
) -> List[LabeledProduct]:
    """Load products with raw or canonicalized ModelID evaluation labels."""
    if label_mode not in ("raw", "canonical"):
        raise ValueError("label_mode must be 'raw' or 'canonical'")

    dataset_path = _dataset_path(path)
    with dataset_path.open("r", encoding="utf-8") as dataset_file:
        data = json.load(dataset_file)

    if not isinstance(data, dict):
        raise ValueError("Dataset root must be an object grouped by modelID")

    products = []
    for group_model_id, records in data.items():
        if not isinstance(group_model_id, str) or not isinstance(records, list):
            raise ValueError("Dataset entries must map modelID strings to product lists")
        for record_index, record in enumerate(records):
            context = "Product {} in modelID group {!r}".format(
                record_index, group_model_id
            )
            if not isinstance(record, dict):
                raise ValueError("{} must be an object".format(context))

            model_id = _required_string(record, "modelID", context)
            if model_id != group_model_id:
                raise ValueError(
                    "{} has modelID {!r}, expected group label {!r}".format(
                        context, model_id, group_model_id
                    )
                )
            shop = _required_string(record, "shop", context)
            title = _required_string(record, "title", context)
            raw_features = record.get("featuresMap")
            if not isinstance(raw_features, dict):
                raise ValueError("{} must contain an object 'featuresMap'".format(context))

            features: Dict[str, str] = {}
            for key, value in raw_features.items():
                if not isinstance(key, str) or not isinstance(value, str):
                    raise ValueError(
                        "{} feature keys and values must all be strings".format(context)
                    )
                normalized_key = normalize_text(key)
                normalized_value = normalize_text(value)
                if normalized_key:
                    features[normalized_key] = normalized_value

            normalized_title = normalize_text(title)
            brand = extract_brand(normalized_title, features)
            products.append(
                LabeledProduct(
                    product=Product(
                        shop=shop,
                        title=normalized_title,
                        features_map=features,
                        brand=brand,
                    ),
                    model_id=(
                        model_id
                        if label_mode == "raw"
                        else canonicalize_model_id(model_id)
                    ),
                    raw_model_id=model_id,
                )
            )

    return products
