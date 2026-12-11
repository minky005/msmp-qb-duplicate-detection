"""Run LSH + MSM experiments and generate the 4 comparison plots."""

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data_loader import load_products
from src.evaluation import MSMParameters
from src.lsh import (
    FEATURE_EXTRACTORS,
    LSHPointResult,
    default_band_row_configs,
    evaluate_all_pairs_baseline,
    run_lsh_sweep,
)


_METHOD_LABELS = {
    "msmp": "MSMP",
    "msmp+": "MSMP+",
    "bpmg": "MSMP-QB",
    "msmp-qb": "MSMP-QB",
}


def _display_label(method_name: str) -> str:
    return _METHOD_LABELS.get(method_name, method_name.upper())


def _plot_metric(
    results_by_method: Dict[str, List[LSHPointResult]],
    *,
    metric_attr: str,
    ylabel: str,
    title: Optional[str],
    output_path: Path,
    baseline_value: Optional[float] = None,
    baseline_label: str = "MSM",
    xlim: Optional[Tuple[float, float]] = None,
    ylim_top: Optional[float] = None,
    legend_loc: str = "best",
    inset_xlim: Optional[Tuple[float, float]] = None,
    inset_bounds: Tuple[float, float, float, float] = (0.46, 0.20, 0.50, 0.46),
) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 3.9))
    for method_name, points in results_by_method.items():
        ordered = sorted(points, key=lambda point: point.fraction_of_comparisons)
        xs = [point.fraction_of_comparisons for point in ordered]
        ys = [getattr(point, metric_attr) for point in ordered]
        ax.plot(
            xs,
            ys,
            marker="o",
            markersize=4.2,
            linewidth=2.0,
            label=_display_label(method_name),
        )

    if baseline_value is not None:
        ax.axhline(
            baseline_value,
            linestyle="--",
            linewidth=1.8,
            color="black",
            label=f"{baseline_label} ({baseline_value:.3f})",
        )

    ax.set_xlabel("Fraction of comparisons", fontsize=13)
    ax.set_ylabel(ylabel, fontsize=13)
    if title:
        ax.set_title(title, fontsize=13.5, pad=7)
    if xlim is not None:
        ax.set_xlim(*xlim)
    else:
        ax.set_xlim(0.0, 1.0)
    if ylim_top is not None:
        ax.set_ylim(0.0, ylim_top)
    else:
        ax.set_ylim(bottom=0.0)
    ax.tick_params(axis="both", labelsize=11)
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(
        loc=legend_loc,
        fontsize=10.5,
        framealpha=0.92,
        handlelength=1.6,
        borderpad=0.35,
        labelspacing=0.28,
    )

    if inset_xlim is not None:
        inset_ax = ax.inset_axes(list(inset_bounds))
        for method_name, points in results_by_method.items():
            ordered = sorted(points, key=lambda point: point.fraction_of_comparisons)
            xs = [point.fraction_of_comparisons for point in ordered]
            ys = [getattr(point, metric_attr) for point in ordered]
            inset_ax.plot(xs, ys, marker="o", markersize=3.4, linewidth=1.7)
        if baseline_value is not None:
            inset_ax.axhline(
                baseline_value,
                linestyle="--",
                linewidth=1.4,
                color="black",
            )
        inset_ax.set_xlim(*inset_xlim)
        if ylim_top is not None:
            inset_ax.set_ylim(0.0, ylim_top)
        else:
            inset_ax.set_ylim(bottom=0.0)
        mid_tick = 0.5 * (inset_xlim[0] + inset_xlim[1])
        inset_ax.set_xticks([inset_xlim[0], mid_tick, inset_xlim[1]])
        inset_ax.set_xticklabels(
            [f"{inset_xlim[0]:.2f}", f"{mid_tick:.3f}".rstrip("0").rstrip("."), f"{inset_xlim[1]:.2f}"]
        )
        inset_ax.set_title("Zoom (0–0.05)", fontsize=10.5, pad=3)
        inset_ax.tick_params(axis="both", labelsize=9.5)
        inset_ax.grid(True, linestyle=":", alpha=0.55)

    fig.tight_layout(pad=0.6)
    fig.savefig(output_path, dpi=300)
    fig.savefig(output_path.with_suffix(".pdf"))
    plt.close(fig)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["msmp", "msmp+", "bpmg"],
        choices=sorted(FEATURE_EXTRACTORS.keys()),
        help="LSH feature representations to compare",
    )
    parser.add_argument("--bootstraps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--signature-length",
        type=int,
        default=None,
        help="Fixed signature length n for exact (b, r) divisor sweep (default: 720)",
    )
    parser.add_argument("--alpha", type=float, default=0.8)
    parser.add_argument("--gamma", type=float, default=0.7)
    parser.add_argument("--epsilon", type=float, default=0.3)
    parser.add_argument("--mu", type=float, default=0.9)
    parser.add_argument(
        "--use-diagonal-filter",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--baseline-f1",
        type=float,
        default=None,
        help="Optional full-MSM baseline F1 reference line for the F1 plot",
    )
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Regenerate the 4 plots immediately from <output-dir>/lsh_results.json",
    )
    parser.add_argument(
        "--zoom-inset",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include low-fraction (0-0.05) zoom insets on F1* and F1 plots (default: True)",
    )
    parser.add_argument(
        "--titles",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Show plot titles (use --no-titles if LaTeX subcaptions provide titles)",
    )
    arguments = parser.parse_args(argv)

    t0 = time.time()
    output_dir = Path(arguments.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_json_path = output_dir / "lsh_results.json"

    stored_baseline_f1: Optional[float] = None
    if arguments.plot_only:
        raw_results = json.loads(results_json_path.read_text(encoding="utf-8"))
        if "methods" in raw_results and isinstance(raw_results["methods"], dict):
            stored_baseline_f1 = raw_results.get("baseline_f1")
            method_map = raw_results["methods"]
        else:
            method_map = raw_results
        results = {
            method: [LSHPointResult(**point) for point in points]
            for method, points in method_map.items()
        }
    else:
        products = load_products(label_mode="raw")
        extractors = {name: FEATURE_EXTRACTORS[name] for name in arguments.methods}
        configs = default_band_row_configs(arguments.signature_length)
        msm_params = MSMParameters(
            alpha=arguments.alpha,
            gamma=arguments.gamma,
            epsilon=arguments.epsilon,
            mu=arguments.mu,
        )
        shared_pair_cache = {}
        results = run_lsh_sweep(
            products,
            extractors,
            band_row_configs=configs,
            msm_parameters=msm_params,
            bootstrap_count=arguments.bootstraps,
            seed=arguments.seed,
            use_diagonal_filter=arguments.use_diagonal_filter,
            pair_cache=shared_pair_cache,
        )
        stored_baseline_f1 = (
            arguments.baseline_f1
            if arguments.baseline_f1 is not None
            else evaluate_all_pairs_baseline(
                products,
                msm_parameters=msm_params,
                bootstrap_count=arguments.bootstraps,
                seed=arguments.seed,
                use_diagonal_filter=arguments.use_diagonal_filter,
                pair_cache=shared_pair_cache,
            )
        )
        serializable = {
            "baseline_f1": stored_baseline_f1,
            "methods": {
                method: [point.__dict__ for point in points]
                for method, points in results.items()
            },
        }
        results_json_path.write_text(
            json.dumps(serializable, indent=2), encoding="utf-8"
        )

    baseline_f1 = arguments.baseline_f1
    if baseline_f1 is None:
        if stored_baseline_f1 is not None:
            baseline_f1 = stored_baseline_f1
        else:
            baseline_f1 = 0.5062 if arguments.use_diagonal_filter else 0.530237

    zoom_range = (0.0, 0.05) if arguments.zoom_inset else None

    _plot_metric(
        results,
        metric_attr="pair_completeness",
        ylabel="Pair completeness (PC)",
        title="Pair Completeness (PC)" if arguments.titles else None,
        output_path=output_dir / "plot_pc.png",
        ylim_top=1.05,
        legend_loc="lower right",
    )
    _plot_metric(
        results,
        metric_attr="pair_quality",
        ylabel="Pair quality (PQ)",
        title="Pair Quality (PQ)" if arguments.titles else None,
        output_path=output_dir / "plot_pq.png",
        xlim=(0.0, 0.25),
        ylim_top=1.02,
        legend_loc="upper right",
    )
    _plot_metric(
        results,
        metric_attr="f1_star",
        ylabel="F1*-measure",
        title="LSH F1*-Measure" if arguments.titles else None,
        output_path=output_dir / "plot_f1_star.png",
        ylim_top=0.50,
        legend_loc="upper right",
        inset_xlim=zoom_range,
        inset_bounds=(0.20, 0.24, 0.44, 0.56),
    )
    _plot_metric(
        results,
        metric_attr="f1",
        ylabel="F1-measure",
        title="Final MSM F1-Measure" if arguments.titles else None,
        output_path=output_dir / "plot_f1.png",
        baseline_value=baseline_f1,
        ylim_top=0.58,
        legend_loc="lower left",
        inset_xlim=zoom_range,
        inset_bounds=(0.48, 0.14, 0.48, 0.52),
    )

    elapsed = time.time() - t0
    print(f"Completed in {elapsed:.1f}s. Saved plots and JSON to {output_dir}/")
    for method, points in results.items():
        print(f"\n=== {_display_label(method)} ===")
        for point in sorted(points, key=lambda item: item.fraction_of_comparisons):
            print(
                f"b={point.bands:3d} r={point.rows:3d} | frac={point.fraction_of_comparisons:.4f} "
                f"PC={point.pair_completeness:.4f} PQ={point.pair_quality:.4f} "
                f"F1*={point.f1_star:.4f} | MSM F1={point.f1:.4f} "
                f"(P={point.precision:.4f}, R={point.recall:.4f})"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
