"""Command-line entry point for MSM bootstrap experiments."""

import argparse
from typing import List, Optional

from src.data_loader import load_products
from src.evaluation import MSMParameters, run_bootstrap_evaluation


PAPER_PARAMETERS = MSMParameters(
    alpha=0.6,
    gamma=0.8,
    epsilon=0.5,
    mu=0.65,
)


def _parse_grid_values(value: str) -> List[float]:
    try:
        values = [float(part.strip()) for part in value.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "grid values must be comma-separated numbers"
        ) from error
    if not values or any(not 0.0 <= item <= 1.0 for item in values):
        raise argparse.ArgumentTypeError("grid values must be between 0 and 1")
    return values


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bootstraps",
        type=int,
        default=5,
        help="number of bootstrap samples (default: 5)",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--grid-search",
        action="store_true",
        help=(
            "tune alpha, gamma, epsilon, and mu on each training split; "
            "beta is fixed at 0.0"
        ),
    )
    parser.add_argument(
        "--grid-values",
        type=_parse_grid_values,
        default=None,
        help=(
            "comma-separated values shared by alpha, gamma, epsilon, and mu; "
            "defaults to alpha=(0.5..0.9), gamma=(0.6..0.9), "
            "mu=(0.4..1.0), epsilon=(0.3..0.7)"
        ),
    )
    parser.add_argument("--data", default=None, help="path to dataset JSON")
    parser.add_argument(
        "--label-mode",
        choices=("raw", "canonical"),
        default="raw",
        help=(
            "evaluation labels: raw ModelIDs for paper reproduction (default), "
            "or punctuation/case-normalized aliases"
        ),
    )
    parser.add_argument(
        "--use-diagonal-filter",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="block pairs with conflicting known screen diagonal sizes",
    )
    arguments = parser.parse_args(argv)

    products = load_products(arguments.data, label_mode=arguments.label_mode)
    summary = run_bootstrap_evaluation(
        products,
        bootstrap_count=arguments.bootstraps,
        seed=arguments.seed,
        alpha_values=arguments.grid_values,
        gamma_values=arguments.grid_values,
        epsilon_values=arguments.grid_values,
        mu_values=arguments.grid_values,
        fixed_parameters=None if arguments.grid_search else PAPER_PARAMETERS,
        use_diagonal_filter=arguments.use_diagonal_filter,
    )
    print("Products: {}".format(len(products)))
    print("Evaluation labels: {}".format(arguments.label_mode))
    print("Pair evaluation: cross-shop pairs only")
    print("Bootstraps: {}".format(len(summary.bootstrap_results)))
    print(
        "Mean test precision: {:.4f}; recall: {:.4f}; F1: {:.4f}".format(
            summary.mean_precision, summary.mean_recall, summary.mean_f1
        )
    )
    for index, result in enumerate(summary.bootstrap_results, start=1):
        print(
            "Bootstrap {}: train={} test={} params={} "
            "test(P={:.4f}, R={:.4f}, F1={:.4f})".format(
                index,
                result.training_size,
                result.test_size,
                result.parameters,
                result.test_metrics.precision,
                result.test_metrics.recall,
                result.test_metrics.f1,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())