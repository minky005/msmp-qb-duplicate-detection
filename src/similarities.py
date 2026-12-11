"""Similarity components for the Multi-component Similarity Method."""

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Iterable, Optional, Set, Tuple

from .data_loader import Product, diff_brand, diff_diagonal


_MODEL_WORD_PATTERN = re.compile(r"(?=[a-z0-9]*[a-z])(?=[a-z0-9]*[0-9])[a-z0-9]+")
_UNIT_MODEL_WORD_PATTERN = re.compile(r"[0-9]+(?:hz|khz|mhz|ghz)")


@dataclass(frozen=True)
class PairSimilarity:
    """Computed components for a pair that passes the hard constraints."""

    avg_sim: float
    matched_feature_count: int
    mw_perc: float
    title_sim: float


def _normalize_chars(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"[\W_]+", "", normalized, flags=re.UNICODE)


def _tokens(text: str) -> Tuple[str, ...]:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    normalized = re.sub(r"[\W_]+", " ", normalized, flags=re.UNICODE)
    return tuple(normalized.split())


@lru_cache(maxsize=250000)
def _calc_sim_normalized(normalized1: str, normalized2: str) -> float:
    if not normalized1 and not normalized2:
        return 0.0
    grams1 = Counter(
        ("##" + normalized1 + "##")[index:index + 3]
        for index in range(len("##" + normalized1 + "##") - 2)
    )
    grams2 = Counter(
        ("##" + normalized2 + "##")[index:index + 3]
        for index in range(len("##" + normalized2 + "##") - 2)
    )
    total = sum(grams1.values()) + sum(grams2.values())
    if total == 0:
        return 0.0

    shared = sum((grams1 & grams2).values())
    return (2.0 * shared) / total


def calc_sim(s1: str, s2: str) -> float:
    """Return cached multiset 3-gram similarity after removing punctuation/space."""
    normalized1 = _normalize_chars(s1)
    normalized2 = _normalize_chars(s2)
    if normalized1 > normalized2:
        normalized1, normalized2 = normalized2, normalized1
    return _calc_sim_normalized(normalized1, normalized2)


def calc_sim_cache_info():
    """Expose global string-cache statistics for performance diagnostics."""
    return _calc_sim_normalized.cache_info()


def clear_calc_sim_cache() -> None:
    """Clear the bounded global string-similarity cache."""
    _calc_sim_normalized.cache_clear()


def _levenshtein_distance(left: str, right: str) -> int:
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for left_index, left_char in enumerate(left, start=1):
        current = [left_index]
        for right_index, right_char in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[right_index] + 1,
                    previous[right_index - 1] + (left_char != right_char),
                )
            )
        previous = current
    return previous[-1]


def _levenshtein_similarity(left: str, right: str) -> float:
    longest = max(len(left), len(right))
    if longest == 0:
        return 1.0
    return 1.0 - (_levenshtein_distance(left, right) / longest)


def _model_words(text: str) -> Set[str]:
    return {
        token
        for token in _tokens(text)
        if _MODEL_WORD_PATTERN.fullmatch(token)
    }


def _model_word_parts(word: str) -> Tuple[str, str]:
    letters = "".join(re.findall(r"[a-z]+", word))
    digits = "".join(re.findall(r"[0-9]+", word))
    return letters, digits


def _is_model_id_token(word: str, letters: str, digits: str) -> bool:
    """Return True for alphanumeric model IDs rather than short unit tokens."""
    if len(letters) < 2 or len(digits) < 2:
        return False
    return _UNIT_MODEL_WORD_PATTERN.fullmatch(word) is None


def _cosine_similarity(left: str, right: str) -> float:
    left_counts = Counter(_tokens(left))
    right_counts = Counter(_tokens(right))
    if not left_counts or not right_counts:
        return 0.0

    dot_product = sum(
        count * right_counts.get(token, 0)
        for token, count in left_counts.items()
    )
    left_norm = sum(count * count for count in left_counts.values()) ** 0.5
    right_norm = sum(count * count for count in right_counts.values()) ** 0.5
    return dot_product / (left_norm * right_norm)


def tmwm_sim(
    title1: str, title2: str, alpha: float, beta: float
) -> float:
    """Compute title/model-word similarity, returning -1 for a veto."""
    cosine = _cosine_similarity(title1, title2)
    if cosine > alpha:
        return 1.0

    model_words1 = _model_words(title1)
    model_words2 = _model_words(title2)
    pairs = [
        (word1, word2, _model_word_parts(word1), _model_word_parts(word2))
        for word1 in model_words1
        for word2 in model_words2
    ]

    for word1, word2, (letters1, digits1), (letters2, digits2) in pairs:
        if (
            _is_model_id_token(word1, letters1, digits1)
            and _is_model_id_token(word2, letters2, digits2)
            and _levenshtein_distance(letters1, letters2)
            / max(len(letters1), len(letters2), 1)
            < 0.5
            and digits1 != digits2
        ):
            return -1.0

    word_pair_similarities = [
        _levenshtein_similarity(word1, word2)
        for word1 in model_words1
        for word2 in model_words2
    ]
    initial_similarity = cosine
    if word_pair_similarities:
        initial_similarity = (
            cosine + sum(word_pair_similarities) / len(word_pair_similarities)
        ) / 2.0

    matching_pair_similarities = [
        _levenshtein_similarity(word1, word2)
        for word1, word2, (letters1, digits1), (letters2, digits2) in pairs
        if (
            _levenshtein_distance(letters1, letters2)
            / max(len(letters1), len(letters2), 1)
            < 0.5
            and digits1 == digits2
        )
    ]
    if matching_pair_similarities:
        initial_similarity = (
            initial_similarity
            + sum(matching_pair_similarities) / len(matching_pair_similarities)
        ) / 2.0

    return initial_similarity if initial_similarity > beta else -1.0


def _model_words_in_features(features: Iterable[Tuple[str, str]]) -> Set[str]:
    return {
        model_word
        for _, value in features
        for model_word in _model_words(value)
    }


def _average_feature_similarity(
    features1: Dict[str, str],
    features2: Dict[str, str],
    gamma: float,
) -> Tuple[float, int, Set[str], Set[str]]:
    unmatched1 = list(features1.items())
    unmatched2 = list(features2.items())
    total_weighted_similarity = 0.0
    total_weight = 0.0
    matched_count = 0

    for key1, value1 in features1.items():
        for index2, (key2, value2) in enumerate(unmatched2):
            key_similarity = calc_sim(key1, key2)
            if key_similarity > gamma:
                total_weighted_similarity += key_similarity * calc_sim(value1, value2)
                total_weight += key_similarity
                matched_count += 1
                unmatched2.pop(index2)
                unmatched1.remove((key1, value1))
                break

    average_similarity = (
        total_weighted_similarity / total_weight if total_weight > 0 else 0.0
    )
    return (
        average_similarity,
        matched_count,
        set(key for key, _ in unmatched1),
        set(key for key, _ in unmatched2),
    )


def calculate_similarity_components(
    product1: Product,
    product2: Product,
    *,
    alpha: float,
    gamma: float,
    use_diagonal_filter: bool = False,
) -> Optional[PairSimilarity]:
    """Calculate step-2 components, or return None for an infinite-distance pair.

    A ``None`` result means the pair shares a shop, has conflicting identified
    brands, or violates the optional diagonal filter. Callers should represent
    its dissimilarity as infinity and skip the remaining calculations.
    """
    if product1.shop.strip().casefold() == product2.shop.strip().casefold():
        return None

    if diff_brand(product1, product2):
        return None

    if use_diagonal_filter and diff_diagonal(product1, product2):
        return None

    features1 = dict(product1.features_map)
    features2 = dict(product2.features_map)
    average_similarity, matched_count, unmatched_keys1, unmatched_keys2 = (
        _average_feature_similarity(features1, features2, gamma)
    )

    remaining1 = [
        (key, value)
        for key, value in features1.items()
        if key in unmatched_keys1
    ]
    remaining2 = [
        (key, value)
        for key, value in features2.items()
        if key in unmatched_keys2
    ]
    model_words1 = _model_words_in_features(remaining1)
    model_words2 = _model_words_in_features(remaining2)
    union = model_words1 | model_words2
    mw_percentage = len(model_words1 & model_words2) / len(union) if union else 0.0

    return PairSimilarity(
        avg_sim=average_similarity,
        matched_feature_count=matched_count,
        mw_perc=mw_percentage,
        title_sim=tmwm_sim(product1.title, product2.title, alpha, 0.0),
    )


def aggregate_similarity(
    components: PairSimilarity,
    feature_count1: int,
    feature_count2: int,
    mu: float,
) -> float:
    """Combine step-2 components into hSim using the specified MSM weights."""
    if feature_count1 < 0 or feature_count2 < 0:
        raise ValueError("Feature counts cannot be negative")
    if not 0.0 <= mu <= 1.0:
        raise ValueError("mu must be between 0 and 1")

    minimum_feature_count = min(feature_count1, feature_count2)
    feature_weight = (
        components.matched_feature_count / minimum_feature_count
        if minimum_feature_count
        else 0.0
    )

    if components.title_sim == -1:
        return (
            feature_weight * components.avg_sim
            + (1.0 - feature_weight) * components.mw_perc
        )

    title_feature_weight = (1.0 - mu) * feature_weight
    model_word_weight = 1.0 - mu - title_feature_weight
    return (
        title_feature_weight * components.avg_sim
        + model_word_weight * components.mw_perc
        + mu * components.title_sim
    )


def dissimilarity_from_components(
    components: Optional[PairSimilarity],
    feature_count1: int,
    feature_count2: int,
    mu: float,
) -> float:
    """Convert cached components to dissimilarity, preserving hard constraints."""
    if components is None:
        return float("inf")
    return 1.0 - aggregate_similarity(
        components, feature_count1, feature_count2, mu
    )


def calculate_dissimilarity(
    product1: Product,
    product2: Product,
    *,
    alpha: float,
    gamma: float,
    mu: float,
    use_diagonal_filter: bool = False,
) -> float:
    """Return pairwise dissimilarity, or infinity for a hard-constraint pair."""
    components = calculate_similarity_components(
        product1,
        product2,
        alpha=alpha,
        gamma=gamma,
        use_diagonal_filter=use_diagonal_filter,
    )
    return dissimilarity_from_components(
        components,
        len(product1.features_map),
        len(product2.features_map),
        mu,
    )
