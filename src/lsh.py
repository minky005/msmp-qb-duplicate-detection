"""Locality-Sensitive Hashing (LSH) preselection for scalable product duplicate detection."""

import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import (
    AbstractSet,
    Callable,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
)

import numpy as np

from .caching import build_candidate_distance_matrix
from .clustering import clusterings_at_thresholds
from .data_loader import LabeledProduct, Product, extract_brand, screen_diagonal
from .evaluation import MSMParameters, PairwiseMetrics, bootstrap_indices, pairwise_metrics
from .similarities import PairSimilarity

CandidatePair = Tuple[int, int]
FeatureExtractor = Callable[[Product], Set[str]]

_TITLE_MODEL_WORD_RE = re.compile(
    r"[a-z0-9]*(?:[0-9]+[^0-9,\s]+|[^0-9,\s]+[0-9]+)[a-z0-9]*"
)
_KVP_NUMERIC_TOKEN_RE = re.compile(r"^\d+(?:\.\d+)?(?:[a-z]+)?$")
_KVP_TRAILING_LETTERS_RE = re.compile(r"[a-z]+$")
_PURE_UNIT_SPEC_TOKEN_RE = re.compile(
    r"^\d+(?:\.\d+)?(?:inch|inches|in|hz|hertz|khz|mhz|ghz|p|i|k|d|"
    r"lbs|lb|kg|g|oz|mm|cm|m|ft|w|watt|watts|v|volt|volts|a|amp|amps|"
    r"db|ms|bit|bits|gb|mb|tb|kb|cd|nit|nits|yr|yrs|year|years|hr|hrs|hour|hours|deg|mah)$"
)
_REFRESH_RATE_RE = re.compile(r"\b(60|120|240|480|600)\s*hz\b")
_RES_1080P_RE = re.compile(r"(?<!\d)1920\s*x\s*1080(?!\d)|\b1080p\b")
_RES_720P_RE = re.compile(
    r"(?<!\d)(?:1280\s*x\s*720|1366\s*x\s*768)(?!\d)|\b720p\b"
)
_RES_2160P_RE = re.compile(r"(?<!\d)3840\s*x\s*2160(?!\d)|\b2160p\b|\b4k\b")
_PANEL_TYPE_RE = re.compile(r"\b(oled|plasma|led|lcd)\b")
_ASPECT_16X9_RE = re.compile(r"(?<!\d)16\s*(?:[:x]\s*|\s+)9(?!\d)")
_ASPECT_4X3_RE = re.compile(r"(?<!\d)4\s*(?:[:x]\s*|\s+)3(?!\d)")


@dataclass(frozen=True)
class LSHMetrics:
    """Preselection evaluation metrics computed immediately after LSH."""

    candidate_count: int
    total_possible_pairs: int
    fraction_of_comparisons: float
    duplicates_found: int
    total_duplicates: int
    pair_completeness: float
    pair_quality: float
    f1_star: float


@dataclass(frozen=True)
class LSHPointResult:
    """Averaged LSH + MSM metrics for one (bands, rows) configuration."""

    bands: int
    rows: int
    signature_length: int
    fraction_of_comparisons: float
    pair_completeness: float
    pair_quality: float
    f1_star: float
    precision: float
    recall: float
    f1: float


def _msmp_plus_clean(text: str) -> str:
    """Attach standardized inch/hz units to preceding numbers per MSMP+ Section 3.1."""
    lowered = text.casefold()
    lowered = re.sub(
        r"(\d+(?:\.\d+)?)\s*[-–]?\s*(?:inches|inch)\b",
        r"\1inch",
        lowered,
    )
    lowered = re.sub(
        r"(\d+(?:\.\d+)?)\s*[-–]?\s*(?:hertz|hz)\b",
        r"\1hz",
        lowered,
    )
    return lowered


def _extract_title_model_words(text: str) -> Set[str]:
    cleaned = text.casefold()
    return {
        match.group(0)
        for token in cleaned.split()
        for match in [_TITLE_MODEL_WORD_RE.fullmatch(token)]
        if match is not None
    }


def extract_msmp_features(product: Product) -> Set[str]:
    """Extract MSMP binary features: model words from the product title only."""
    return _extract_title_model_words(product.title)


def extract_msmp_plus_features(product: Product) -> Set[str]:
    """Extract MSMP+ features: cleaned title model words plus KVP value model/numeric words."""
    cleaned_title = _msmp_plus_clean(product.title)
    features = _extract_title_model_words(cleaned_title)

    for value in product.features_map.values():
        cleaned_value = _msmp_plus_clean(value)
        features.update(_extract_title_model_words(cleaned_value))
        for token in cleaned_value.split():
            if _KVP_NUMERIC_TOKEN_RE.fullmatch(token):
                numeric = _KVP_TRAILING_LETTERS_RE.sub("", token)
                if numeric:
                    features.add(numeric)

    return features


def _add_model_word_3grams(text: str, features: Set[str]) -> None:
    cleaned = _msmp_plus_clean(text)
    for raw_token in cleaned.split():
        stripped_token = raw_token.strip(".,;:()[]{}\"'/-–_")
        if not stripped_token or _PURE_UNIT_SPEC_TOKEN_RE.fullmatch(stripped_token):
            continue
        clean_word = re.sub(r"[^a-z0-9]", "", stripped_token)
        if (
            len(clean_word) < 3
            or _PURE_UNIT_SPEC_TOKEN_RE.fullmatch(clean_word)
            or re.search(r"[a-z]", clean_word) is None
            or re.search(r"[0-9]", clean_word) is None
        ):
            continue
        padded = f"##{clean_word}##"
        for index in range(len(padded) - 2):
            features.add(f"mw3:{padded[index : index + 3]}")


def extract_bpmg_features(product: Product) -> Set[str]:
    """Extract BPMG-LSH features: model-word 3-grams plus key-scoped physical specs."""
    features: Set[str] = set()

    # Part A: Alphanumeric model-word character 3-grams from title and KVP values.
    _add_model_word_3grams(product.title, features)
    for value in product.features_map.values():
        _add_model_word_3grams(value, features)

    # Part B: Key-scoped normalized physical specs.
    brand = product.brand or extract_brand(product.title, product.features_map)
    if brand is not None:
        features.add(f"brand:{brand.casefold()}")

    diagonal = screen_diagonal(product)
    if diagonal is not None:
        features.add(f"diag:{int(round(diagonal))}")

    title_lower = product.title.casefold()
    hz_texts = [title_lower]
    res_texts = [title_lower]
    panel_texts = [title_lower]
    aspect_texts = [title_lower]

    for key, value in product.features_map.items():
        key_lower = key.casefold().strip()
        value_lower = value.casefold()
        if any(term in key_lower for term in ("refresh", "freq", "motion")):
            hz_texts.append(value_lower)
        if "resolution" in key_lower:
            res_texts.append(value_lower)
        if (
            any(
                term in key_lower
                for term in ("tv type", "display", "panel", "backlight", "led technology")
            )
            or key_lower in ("type", "product type")
        ):
            panel_texts.append(value_lower)
        if "aspect" in key_lower:
            aspect_texts.append(value_lower)

    for text in hz_texts:
        for match in _REFRESH_RATE_RE.finditer(text):
            features.add(f"hz:{match.group(1)}")

    for text in res_texts:
        if _RES_1080P_RE.search(text):
            features.add("res:1080p")
        if _RES_720P_RE.search(text):
            features.add("res:720p")
        if _RES_2160P_RE.search(text):
            features.add("res:2160p")

    for text in panel_texts:
        for match in _PANEL_TYPE_RE.finditer(text):
            features.add(f"panel:{match.group(1)}")

    for text in aspect_texts:
        if _ASPECT_16X9_RE.search(text):
            features.add("aspect:16x9")
        if _ASPECT_4X3_RE.search(text):
            features.add("aspect:4x3")

    return features


FEATURE_EXTRACTORS: Dict[str, FeatureExtractor] = {
    "msmp": extract_msmp_features,
    "msmp+": extract_msmp_plus_features,
    "bpmg": extract_bpmg_features,
}


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value == 2:
        return True
    if value % 2 == 0:
        return False
    limit = math.isqrt(value)
    for factor in range(3, limit + 1, 2):
        if value % factor == 0:
            return False
    return True


def _next_prime(minimum: int) -> int:
    candidate = max(2, minimum)
    if candidate > 2 and candidate % 2 == 0:
        candidate += 1
    while not _is_prime(candidate):
        candidate += 2
    return candidate


def build_minhash_signatures(
    feature_sets: Sequence[AbstractSet[str]],
    num_hashes: int,
    *,
    seed: int = 0,
) -> np.ndarray:
    """Build an (num_hashes, len(feature_sets)) MinHash signature matrix from scratch."""
    if num_hashes < 1:
        raise ValueError("num_hashes must be positive")

    product_count = len(feature_sets)
    if product_count == 0:
        return np.empty((num_hashes, 0), dtype=np.int64)

    vocabulary: Dict[str, int] = {}
    encoded_sets: List[np.ndarray] = []
    for features in feature_sets:
        indices = []
        for token in sorted(features):
            token_id = vocabulary.get(token)
            if token_id is None:
                token_id = len(vocabulary)
                vocabulary[token] = token_id
            indices.append(token_id)
        encoded_sets.append(np.array(indices, dtype=np.int64))

    prime = _next_prime(max(len(vocabulary), 2) + 1)
    rng = np.random.default_rng(seed)
    coeff_a = rng.integers(1, prime, size=num_hashes, dtype=np.int64)
    coeff_b = rng.integers(0, prime, size=num_hashes, dtype=np.int64)

    signatures = np.empty((num_hashes, product_count), dtype=np.int64)
    for doc_index, row_ids in enumerate(encoded_sets):
        if row_ids.size == 0:
            # Unique negative sentinel prevents empty products from colliding.
            signatures[:, doc_index] = -(doc_index + 1)
        else:
            hashed = (coeff_a[:, None] * row_ids[None, :] + coeff_b[:, None]) % prime
            signatures[:, doc_index] = hashed.min(axis=1)

    return signatures


def lsh_candidate_pairs(
    signatures: np.ndarray,
    bands: int,
    rows: int,
    *,
    shops: Optional[Sequence[str]] = None,
    brands: Optional[Sequence[Optional[str]]] = None,
) -> Set[CandidatePair]:
    """Band MinHash signatures into (bands x rows) and return unique candidate pairs."""
    if bands < 1 or rows < 1:
        raise ValueError("bands and rows must be positive")
    if signatures.ndim != 2:
        raise ValueError("signatures must be a 2D matrix")
    needed_rows = bands * rows
    if needed_rows > signatures.shape[0]:
        raise ValueError(
            "signatures has {} rows, need at least {} for bands={} * rows={}".format(
                signatures.shape[0], needed_rows, bands, rows
            )
        )

    product_count = signatures.shape[1]
    normalized_shops: Optional[List[str]] = None
    if shops is not None:
        if len(shops) != product_count:
            raise ValueError("shops length must match signature column count")
        normalized_shops = [shop.strip().casefold() for shop in shops]

    normalized_brands: Optional[List[Optional[str]]] = None
    if brands is not None:
        if len(brands) != product_count:
            raise ValueError("brands length must match signature column count")
        normalized_brands = [
            brand.strip().casefold() if brand is not None and brand.strip() else None
            for brand in brands
        ]

    candidates: Set[CandidatePair] = set()
    for band_index in range(bands):
        start = band_index * rows
        band_view = np.ascontiguousarray(signatures[start : start + rows, :].T)
        buckets: Dict[bytes, List[int]] = defaultdict(list)
        for doc_index in range(product_count):
            buckets[band_view[doc_index].tobytes()].append(doc_index)

        for bucket in buckets.values():
            if len(bucket) < 2:
                continue
            for pos_left in range(len(bucket)):
                left = bucket[pos_left]
                for pos_right in range(pos_left + 1, len(bucket)):
                    right = bucket[pos_right]
                    if (
                        normalized_shops is not None
                        and normalized_shops[left] == normalized_shops[right]
                    ):
                        continue
                    if (
                        normalized_brands is not None
                        and normalized_brands[left] is not None
                        and normalized_brands[right] is not None
                        and normalized_brands[left] != normalized_brands[right]
                    ):
                        continue
                    pair = (left, right) if left < right else (right, left)
                    candidates.add(pair)

    return candidates


def evaluate_lsh_candidates(
    candidate_pairs: AbstractSet[CandidatePair],
    model_ids: Sequence[str],
    shops: Sequence[str],
) -> LSHMetrics:
    """Compute PC, PQ, F1*, and fraction of comparisons directly from LSH candidates."""
    product_count = len(model_ids)
    if len(shops) != product_count:
        raise ValueError("shops and model_ids must have equal lengths")

    normalized_shops = [shop.strip().casefold() for shop in shops]
    total_pairs = product_count * (product_count - 1) // 2
    same_shop_pairs = sum(
        count * (count - 1) // 2 for count in Counter(normalized_shops).values()
    )
    total_possible_pairs = total_pairs - same_shop_pairs

    total_same_model = sum(
        count * (count - 1) // 2 for count in Counter(model_ids).values()
    )
    same_shop_gold = sum(
        count * (count - 1) // 2
        for count in Counter(zip(model_ids, normalized_shops)).values()
    )
    total_duplicates = total_same_model - same_shop_gold

    candidate_count = 0
    duplicates_found = 0
    for left, right in candidate_pairs:
        if normalized_shops[left] == normalized_shops[right]:
            continue
        candidate_count += 1
        if model_ids[left] == model_ids[right]:
            duplicates_found += 1

    fraction = (
        candidate_count / total_possible_pairs if total_possible_pairs else 0.0
    )
    pair_completeness = (
        duplicates_found / total_duplicates if total_duplicates else 0.0
    )
    pair_quality = duplicates_found / candidate_count if candidate_count else 0.0
    f1_star = (
        2.0 * pair_completeness * pair_quality / (pair_completeness + pair_quality)
        if pair_completeness + pair_quality
        else 0.0
    )
    return LSHMetrics(
        candidate_count=candidate_count,
        total_possible_pairs=total_possible_pairs,
        fraction_of_comparisons=fraction,
        duplicates_found=duplicates_found,
        total_duplicates=total_duplicates,
        pair_completeness=pair_completeness,
        pair_quality=pair_quality,
        f1_star=f1_star,
    )


DEFAULT_SIGNATURE_LENGTH = 720
BRAND_PARTITIONED_METHODS = frozenset({"bpmg"})


def default_band_row_configs(
    signature_length: Optional[int] = None,
) -> List[Tuple[int, int]]:
    """Return all exact integer divisor pairs (bands, rows) where bands * rows == signature_length."""
    target_length = (
        DEFAULT_SIGNATURE_LENGTH if signature_length is None else signature_length
    )
    if target_length < 1:
        raise ValueError("signature_length must be positive")
    configs: List[Tuple[int, int]] = []
    for rows in range(target_length, 0, -1):
        if target_length % rows == 0:
            bands = target_length // rows
            configs.append((bands, rows))
    return configs


def run_lsh_sweep(
    labeled_products: Sequence[LabeledProduct],
    feature_extractors: Mapping[str, FeatureExtractor],
    *,
    band_row_configs: Optional[Sequence[Tuple[int, int]]] = None,
    msm_parameters: MSMParameters = MSMParameters(0.8, 0.7, 0.3, 0.9),
    bootstrap_count: int = 5,
    seed: Optional[int] = 42,
    use_diagonal_filter: bool = False,
    pair_cache: Optional[Dict[Tuple[int, int], Optional[PairSimilarity]]] = None,
) -> Dict[str, List[LSHPointResult]]:
    """Evaluate LSH preselection + MSM clustering across (b, r) configs and bootstraps."""
    if bootstrap_count < 1:
        raise ValueError("bootstrap_count must be positive")
    if not labeled_products:
        raise ValueError("At least one labeled product is required")

    configs = (
        list(band_row_configs)
        if band_row_configs is not None
        else default_band_row_configs()
    )
    if not configs:
        raise ValueError("At least one (bands, rows) configuration is required")
    max_hashes = max(bands * rows for bands, rows in configs)

    rng = random.Random(seed)
    all_model_ids = [item.model_id for item in labeled_products]
    bootstrap_splits = [
        bootstrap_indices(len(labeled_products), rng, model_ids=all_model_ids)
        for _ in range(bootstrap_count)
    ]

    # Reuse similarity components across all (b, r) configs and methods for the same (alpha, gamma).
    shared_pair_cache = pair_cache if pair_cache is not None else {}
    results_by_method: Dict[str, List[LSHPointResult]] = {}

    for method_name, extractor in feature_extractors.items():
        per_config_lsh: List[List[LSHMetrics]] = [[] for _ in configs]
        per_config_msm: List[List[PairwiseMetrics]] = [[] for _ in configs]

        for split_index, (_, test_indices) in enumerate(bootstrap_splits):
            testing = [labeled_products[index] for index in test_indices]
            test_products = [item.product for item in testing]
            test_model_ids = [item.model_id for item in testing]
            test_shops = [item.product.shop for item in testing]
            test_brands = (
                [product.brand for product in test_products]
                if method_name in BRAND_PARTITIONED_METHODS
                else None
            )

            feature_sets = [extractor(product) for product in test_products]
            sig_seed = (seed if seed is not None else 0) + split_index
            signatures = build_minhash_signatures(
                feature_sets, max_hashes, seed=sig_seed
            )

            for config_index, (bands, rows) in enumerate(configs):
                candidates = lsh_candidate_pairs(
                    signatures,
                    bands,
                    rows,
                    shops=test_shops,
                    brands=test_brands,
                )
                lsh_metrics = evaluate_lsh_candidates(
                    candidates, test_model_ids, test_shops
                )
                per_config_lsh[config_index].append(lsh_metrics)

                distance_matrix = build_candidate_distance_matrix(
                    test_products,
                    candidates,
                    alpha=msm_parameters.alpha,
                    gamma=msm_parameters.gamma,
                    mu=msm_parameters.mu,
                    use_diagonal_filter=use_diagonal_filter,
                    pair_cache=shared_pair_cache,
                    product_indices=test_indices,
                )
                clusters = clusterings_at_thresholds(
                    distance_matrix, [msm_parameters.epsilon]
                )[msm_parameters.epsilon]
                msm_metrics = pairwise_metrics(clusters, test_model_ids, test_shops)
                per_config_msm[config_index].append(msm_metrics)

        averaged: List[LSHPointResult] = []
        count = float(bootstrap_count)
        for config_index, (bands, rows) in enumerate(configs):
            lsh_list = per_config_lsh[config_index]
            msm_list = per_config_msm[config_index]
            averaged.append(
                LSHPointResult(
                    bands=bands,
                    rows=rows,
                    signature_length=bands * rows,
                    fraction_of_comparisons=sum(m.fraction_of_comparisons for m in lsh_list) / count,
                    pair_completeness=sum(m.pair_completeness for m in lsh_list) / count,
                    pair_quality=sum(m.pair_quality for m in lsh_list) / count,
                    f1_star=sum(m.f1_star for m in lsh_list) / count,
                    precision=sum(m.precision for m in msm_list) / count,
                    recall=sum(m.recall for m in msm_list) / count,
                    f1=sum(m.f1 for m in msm_list) / count,
                )
            )
        results_by_method[method_name] = averaged

    return results_by_method


def evaluate_all_pairs_baseline(
    labeled_products: Sequence[LabeledProduct],
    *,
    msm_parameters: MSMParameters = MSMParameters(0.8, 0.7, 0.3, 0.9),
    bootstrap_count: int = 5,
    seed: Optional[int] = 42,
    use_diagonal_filter: bool = False,
    pair_cache: Optional[Dict[Tuple[int, int], Optional[PairSimilarity]]] = None,
) -> float:
    """Compute exact all-pairs (frac=1.0) mean test F1 on the same bootstrap splits."""
    if bootstrap_count < 1:
        raise ValueError("bootstrap_count must be positive")
    if not labeled_products:
        raise ValueError("At least one labeled product is required")

    rng = random.Random(seed)
    all_model_ids = [item.model_id for item in labeled_products]
    bootstrap_splits = [
        bootstrap_indices(len(labeled_products), rng, model_ids=all_model_ids)
        for _ in range(bootstrap_count)
    ]

    shared_pair_cache = pair_cache if pair_cache is not None else {}
    f1_scores: List[float] = []
    for _, test_indices in bootstrap_splits:
        testing = [labeled_products[index] for index in test_indices]
        test_products = [item.product for item in testing]
        test_model_ids = [item.model_id for item in testing]
        test_shops = [item.product.shop for item in testing]
        normalized_shops = [shop.strip().casefold() for shop in test_shops]

        all_cross_shop_pairs = [
            (left, right)
            for left in range(len(test_products))
            for right in range(left + 1, len(test_products))
            if normalized_shops[left] != normalized_shops[right]
        ]
        distance_matrix = build_candidate_distance_matrix(
            test_products,
            all_cross_shop_pairs,
            alpha=msm_parameters.alpha,
            gamma=msm_parameters.gamma,
            mu=msm_parameters.mu,
            use_diagonal_filter=use_diagonal_filter,
            pair_cache=shared_pair_cache,
            product_indices=test_indices,
        )
        clusters = clusterings_at_thresholds(
            distance_matrix, [msm_parameters.epsilon]
        )[msm_parameters.epsilon]
        metrics = pairwise_metrics(clusters, test_model_ids, test_shops)
        f1_scores.append(metrics.f1)

    return sum(f1_scores) / float(len(f1_scores))
