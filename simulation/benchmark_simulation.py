"""Monte-Carlo validation of the proposed benchmarking framework (Section 4 of the paper).

The script reproduces every number of the evaluation section:
  * Table 2             - worked example (non-informative versus informative model),
  * Table 3 / Fig. 1    - probability of correct selection (PCS) in scenarios S1-S4,
  * stability analysis  - mean and standard deviation of the metrics for a calibrated model,
  * Section 4.4         - validation of the statistical comparison protocol.

Only numpy and matplotlib are required.

Usage:
    python benchmark_simulation.py [--repetitions 10000] [--protocol-repetitions 2000] [--seed 2026]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

NUM_CLASSES = 5
CLASS_PRIOR = np.array([0.50, 0.20, 0.15, 0.10, 0.05])
TEST_SET_SIZES = (10, 20, 30, 50)
SCENARIOS = ("S1", "S2", "S3a", "S3b", "S4")

SEPARABILITY = 1.5
WEAK_SEPARABILITY = 1.0
OVERCONFIDENT_TEMPERATURE = 0.5
UNDERCONFIDENT_TEMPERATURE = 2.0

CONVENTIONAL_ECE_BINS = 15
FIXED_ACE_RANGES = 10

PROTOCOL_TEST_SET_SIZE = 30
PROTOCOL_RUN_COUNTS = (10, 20, 30)
PROTOCOL_SEPARABILITY_GAINS = (0.0, 0.25, 0.5)
PROTOCOL_RUN_SD = 0.1
EXACT_WILCOXON_LIMIT = 25
SIGNIFICANCE_LEVEL = 0.05

TIE_TOLERANCE = 1e-9

# Metric name -> True if higher values are better.
HIGHER_IS_BETTER: dict[str, bool] = {
    "Accuracy": True,
    "Macro-precision": True,
    "Macro-recall": True,
    "Macro-F1": True,
    "Macro cPrecision": True,
    "Macro cRecall": True,
    "Macro cF1": True,
    "ECE (B=15)": False,
    "ECE (B=R(N))": False,
    "ACE (R=10)": False,
    "ACE (R=R(N))": False,
    "Brier score": False,
}

Results = dict[str, dict]


# --------------------------------------------------------------------------- data generation


def number_of_ranges(test_set_size: int) -> int:
    """Return R = ceil(N^(1/3)), computed exactly as the smallest integer with R**3 >= N."""
    ranges = 1
    while ranges**3 < test_set_size:
        ranges += 1
    return ranges


def stratified_counts(test_set_size: int, prior: np.ndarray) -> np.ndarray:
    """Per-class sample counts with at least one sample per class; the remainder goes to the majority class."""
    counts = np.maximum(1, np.floor(test_set_size * prior).astype(int))
    counts[np.argmax(prior)] += test_set_size - counts.sum()
    return counts


def draw_labels(rng: np.random.Generator, repetitions: int, test_set_size: int, prior: np.ndarray) -> np.ndarray:
    """Draw stratified test sets of shape (repetitions, N) with an independently shuffled sample order."""
    base = np.repeat(np.arange(prior.size), stratified_counts(test_set_size, prior))
    return rng.permuted(np.tile(base, (repetitions, 1)), axis=1)


def one_hot(labels: np.ndarray, num_classes: int) -> np.ndarray:
    return np.eye(num_classes)[labels]


def expand_to(value: float | np.ndarray, ndim: int) -> np.ndarray:
    """Append singleton axes so that a per-test-set or per-run parameter broadcasts over samples and classes."""
    array = np.asarray(value, dtype=float)
    return array.reshape(array.shape + (1,) * (ndim - array.ndim))


def latent_scores(rng: np.random.Generator, labels: np.ndarray, separability: float | np.ndarray) -> np.ndarray:
    """Draw z_i ~ N(mu * e_{y_i}, I) for every sample."""
    scores = rng.standard_normal(labels.shape + (NUM_CLASSES,))
    return scores + expand_to(separability, scores.ndim) * one_hot(labels, NUM_CLASSES)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=-1, keepdims=True)


def bayes_predictor(
    scores: np.ndarray,
    separability: float | np.ndarray,
    temperature: float = 1.0,
    prior: np.ndarray | None = CLASS_PRIOR,
) -> np.ndarray:
    """Predictor of Eq. (34): the exact posterior for temperature 1; prior=None gives the class-balanced model."""
    logits = expand_to(separability, scores.ndim) * scores
    if prior is not None:
        logits = logits + np.log(prior)
    return softmax(logits / temperature)


def prior_predictor(labels: np.ndarray, prior: np.ndarray) -> np.ndarray:
    """Non-informative predictor that outputs the class proportions for every sample."""
    return np.broadcast_to(prior, labels.shape + (prior.size,))


def permute_alternatives(rng: np.random.Generator, probabilities: np.ndarray) -> np.ndarray:
    """Randomly permute the probabilities of the non-predicted classes of every sample (scenario S2)."""
    num_classes = probabilities.shape[-1]
    is_top = np.arange(num_classes) == probabilities.argmax(axis=-1, keepdims=True)
    natural_order = np.argsort(np.where(is_top, -1.0, np.arange(num_classes)), axis=-1)[..., 1:]
    random_order = np.argsort(np.where(is_top, -1.0, rng.random(probabilities.shape)), axis=-1)[..., 1:]
    permuted = probabilities.copy()
    np.put_along_axis(permuted, natural_order, np.take_along_axis(probabilities, random_order, axis=-1), axis=-1)
    return permuted


# --------------------------------------------------------------------------- metrics (Section 2)


def safe_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Element-wise division returning 0 where the denominator is 0 (zero_division = 0 convention)."""
    numerator = np.asarray(numerator, dtype=float)
    denominator = np.asarray(denominator, dtype=float)
    result = np.zeros(np.broadcast(numerator, denominator).shape)
    return np.divide(numerator, denominator, out=result, where=denominator > 0)


def discrimination_metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, np.ndarray]:
    """Accuracy and the macro-averaged threshold-based and probabilistic metrics of Section 2.4."""
    num_classes = probabilities.shape[-1]
    predictions = probabilities.argmax(axis=-1)
    per_class: dict[str, list[np.ndarray]] = {name: [] for name in ("P", "R", "F1", "cP", "cR", "cF1")}
    undefined_precision = np.zeros(labels.shape[:-1])
    for k in range(num_classes):
        is_true = labels == k
        is_predicted = predictions == k
        tp = np.sum(is_true & is_predicted, axis=-1)
        fp = np.sum(~is_true & is_predicted, axis=-1)
        fn = np.sum(is_true & ~is_predicted, axis=-1)
        undefined_precision += (tp + fp) == 0
        per_class["P"].append(safe_divide(tp, tp + fp))
        per_class["R"].append(safe_divide(tp, tp + fn))
        per_class["F1"].append(safe_divide(2 * tp, 2 * tp + fp + fn))

        confidence = probabilities[..., k]
        confidence_tp = np.sum(confidence * is_true, axis=-1)
        confidence_fp = np.sum(confidence * ~is_true, axis=-1)
        c_precision = safe_divide(confidence_tp, confidence_tp + confidence_fp)
        c_recall = safe_divide(confidence_tp, np.sum(is_true, axis=-1))
        per_class["cP"].append(c_precision)
        per_class["cR"].append(c_recall)
        per_class["cF1"].append(safe_divide(2 * c_precision * c_recall, c_precision + c_recall))

    macro = {name: np.mean(values, axis=0) for name, values in per_class.items()}
    return {
        "Accuracy": np.mean(predictions == labels, axis=-1),
        "Macro-precision": macro["P"],
        "Macro-recall": macro["R"],
        "Macro-F1": macro["F1"],
        "Macro cPrecision": macro["cP"],
        "Macro cRecall": macro["cR"],
        "Macro cF1": macro["cF1"],
        "Undefined precision": undefined_precision,
    }


def expected_calibration_error(labels: np.ndarray, probabilities: np.ndarray, bins: int) -> np.ndarray:
    """Top-label ECE with the equal-width bins (0, 1/B], ..., ((B-1)/B, 1] (Eq. 18)."""
    confidence = probabilities.max(axis=-1)
    correct = (probabilities.argmax(axis=-1) == labels).astype(float)
    bin_index = np.clip(np.ceil(confidence * bins).astype(int) - 1, 0, bins - 1)
    in_bin = bin_index[..., None] == np.arange(bins)
    gap_per_bin = np.sum(in_bin * (correct - confidence)[..., None], axis=-2)
    return np.sum(np.abs(gap_per_bin), axis=-1) / labels.shape[-1]


def adaptive_calibration_error(labels: np.ndarray, probabilities: np.ndarray, ranges: int) -> np.ndarray:
    """Class-wise ACE with R equal-mass ranges (Eq. 21); ties are broken by the random sample order."""
    test_set_size = labels.shape[-1]
    num_classes = probabilities.shape[-1]
    sizes = np.full(ranges, test_set_size // ranges)
    sizes[: test_set_size % ranges] += 1
    starts = np.concatenate(([0], np.cumsum(sizes)[:-1]))
    total = np.zeros(labels.shape[:-1])
    for k in range(num_classes):
        order = np.argsort(probabilities[..., k], axis=-1, kind="stable")
        residual = np.take_along_axis((labels == k) - probabilities[..., k], order, axis=-1)
        total += np.sum(np.abs(np.add.reduceat(residual, starts, axis=-1)) / sizes, axis=-1)
    return total / (num_classes * ranges)


def brier_score(labels: np.ndarray, probabilities: np.ndarray) -> np.ndarray:
    """Multiclass Brier score (Eq. 22)."""
    squared_error = (probabilities - one_hot(labels, probabilities.shape[-1])) ** 2
    return np.mean(np.sum(squared_error, axis=-1), axis=-1)


def evaluate(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, np.ndarray]:
    """All metrics compared in Section 4, evaluated on every test set of the batch."""
    adapted = number_of_ranges(labels.shape[-1])
    metrics = discrimination_metrics(labels, probabilities)
    metrics["ECE (B=15)"] = expected_calibration_error(labels, probabilities, CONVENTIONAL_ECE_BINS)
    metrics["ECE (B=R(N))"] = expected_calibration_error(labels, probabilities, adapted)
    metrics["ACE (R=10)"] = adaptive_calibration_error(labels, probabilities, FIXED_ACE_RANGES)
    metrics["ACE (R=R(N))"] = adaptive_calibration_error(labels, probabilities, adapted)
    metrics["Brier score"] = brier_score(labels, probabilities)
    return metrics


# --------------------------------------------------------------------------- Wilcoxon signed-rank test (Section 2.6.1)


def standard_normal_cdf(value: float) -> float:
    return 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))


def average_ranks(values: np.ndarray) -> np.ndarray:
    """Ranks starting at 1; tied values receive the mean of the ranks they occupy."""
    _, inverse, counts = np.unique(np.round(values, 9), return_inverse=True, return_counts=True)
    first_rank = np.cumsum(counts) - counts + 1
    return (first_rank + (counts - 1) / 2)[inverse]


def exact_wilcoxon_p(ranks: np.ndarray, positive_rank_sum: float) -> float:
    """Exact two-sided p-value conditional on the observed (possibly tied) ranks."""
    doubled_ranks = np.rint(2 * ranks).astype(int)
    distribution = np.zeros(doubled_ranks.sum() + 1)
    distribution[0] = 1.0
    for rank in doubled_ranks:
        shifted = np.zeros_like(distribution)
        shifted[rank:] = distribution[:-rank]
        distribution += shifted
    distribution /= distribution.sum()
    observed = int(round(2 * positive_rank_sum))
    lower_tail = distribution[: observed + 1].sum()
    upper_tail = distribution[observed:].sum()
    return min(1.0, 2.0 * min(lower_tail, upper_tail))


def wilcoxon_signed_rank_p(differences: np.ndarray) -> float:
    """Two-sided p-value: exact for at most 25 non-zero differences, continuity-corrected z otherwise."""
    nonzero = differences[np.abs(differences) > TIE_TOLERANCE]
    n = nonzero.size
    if n == 0:
        return 1.0
    ranks = average_ranks(np.abs(nonzero))
    positive_rank_sum = float(ranks[nonzero > 0].sum())
    if n <= EXACT_WILCOXON_LIMIT:
        return exact_wilcoxon_p(ranks, positive_rank_sum)
    mean = n * (n + 1) / 4
    sd = math.sqrt(n * (n + 1) * (2 * n + 1) / 24)
    statistic = min(positive_rank_sum, n * (n + 1) / 2 - positive_rank_sum)
    z = (statistic - mean - 0.5 * np.sign(statistic - mean)) / sd
    return min(1.0, 2.0 * standard_normal_cdf(-abs(z)))


# --------------------------------------------------------------------------- experiments (Section 4)


def scenario_models(scenario: str, rng: np.random.Generator, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the predicted probabilities of model A and of model B, which is better by construction."""
    if scenario == "S1":
        balanced = bayes_predictor(latent_scores(rng, labels, WEAK_SEPARABILITY), WEAK_SEPARABILITY, prior=None)
        return prior_predictor(labels, CLASS_PRIOR), balanced
    if scenario == "S2":
        calibrated = bayes_predictor(latent_scores(rng, labels, SEPARABILITY), SEPARABILITY)
        return permute_alternatives(rng, calibrated), calibrated
    if scenario in ("S3a", "S3b"):
        scores = latent_scores(rng, labels, SEPARABILITY)
        temperature = OVERCONFIDENT_TEMPERATURE if scenario == "S3a" else UNDERCONFIDENT_TEMPERATURE
        return bayes_predictor(scores, SEPARABILITY, temperature), bayes_predictor(scores, SEPARABILITY)
    if scenario == "S4":
        weaker = bayes_predictor(latent_scores(rng, labels, WEAK_SEPARABILITY), WEAK_SEPARABILITY)
        stronger = bayes_predictor(latent_scores(rng, labels, SEPARABILITY), SEPARABILITY)
        return weaker, stronger
    raise ValueError(f"Unknown scenario: {scenario}")


def compare_models(metrics_a: dict[str, np.ndarray], metrics_b: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    """Fractions of test sets on which B is better, A is better, or both tie, and the resulting PCS."""
    summary = {}
    for name, higher_is_better in HIGHER_IS_BETTER.items():
        value_a, value_b = metrics_a[name], metrics_b[name]
        is_tie = np.isclose(value_a, value_b, rtol=0.0, atol=TIE_TOLERANCE)
        is_b_better = ~is_tie & ((value_b > value_a) if higher_is_better else (value_b < value_a))
        summary[name] = {
            "pcs": float(np.mean(is_b_better) + 0.5 * np.mean(is_tie)),
            "b_better": float(np.mean(is_b_better)),
            "a_better": float(np.mean(~is_tie & ~is_b_better)),
            "tie": float(np.mean(is_tie)),
        }
    return summary


def run_selection_experiment(rng: np.random.Generator, repetitions: int) -> Results:
    """Probability of correct selection for every scenario and test-set size (Table 3, Fig. 1)."""
    results: Results = {}
    for scenario in SCENARIOS:
        results[scenario] = {}
        for size in TEST_SET_SIZES:
            labels = draw_labels(rng, repetitions, size, CLASS_PRIOR)
            model_a, model_b = scenario_models(scenario, rng, labels)
            results[scenario][str(size)] = compare_models(evaluate(labels, model_a), evaluate(labels, model_b))
    return results


def run_stability_experiment(rng: np.random.Generator, repetitions: int) -> Results:
    """Mean and standard deviation of every metric for the perfectly calibrated model of S3."""
    results: Results = {}
    for size in TEST_SET_SIZES:
        labels = draw_labels(rng, repetitions, size, CLASS_PRIOR)
        metrics = evaluate(labels, bayes_predictor(latent_scores(rng, labels, SEPARABILITY), SEPARABILITY))
        results[str(size)] = {
            name: {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1))}
            for name, values in metrics.items()
        }
    return results


def simulate_runs(
    rng: np.random.Generator, run_labels: np.ndarray, separability: float, run_sd: float
) -> np.ndarray:
    """Macro-F1 of independently trained runs (one per seed) evaluated on a fixed test set."""
    run_separability = separability + run_sd * rng.standard_normal(run_labels.shape[:-1])
    scores = latent_scores(rng, run_labels, run_separability)
    return discrimination_metrics(run_labels, bayes_predictor(scores, run_separability))["Macro-F1"]


def run_protocol_experiment(rng: np.random.Generator, repetitions: int) -> Results:
    """Decisions of a single-run comparison and of the Wilcoxon test on repeated runs (Section 4.4)."""
    max_runs = max(PROTOCOL_RUN_COUNTS)
    results: Results = {}
    for gain in PROTOCOL_SEPARABILITY_GAINS:
        labels = draw_labels(rng, repetitions, PROTOCOL_TEST_SET_SIZE, CLASS_PRIOR)
        run_labels = np.broadcast_to(labels[:, None, :], (repetitions, max_runs, PROTOCOL_TEST_SET_SIZE))
        macro_f1_a = simulate_runs(rng, run_labels, SEPARABILITY, PROTOCOL_RUN_SD)
        macro_f1_b = simulate_runs(rng, run_labels, SEPARABILITY + gain, PROTOCOL_RUN_SD)

        first_a, first_b = macro_f1_a[:, 0], macro_f1_b[:, 0]
        is_tie = np.isclose(first_a, first_b, rtol=0.0, atol=TIE_TOLERANCE)
        rejection_rates = {}
        for runs in PROTOCOL_RUN_COUNTS:
            p_values = np.array(
                [wilcoxon_signed_rank_p(macro_f1_b[r, :runs] - macro_f1_a[r, :runs]) for r in range(repetitions)]
            )
            rejection_rates[str(runs)] = float(np.mean(p_values < SIGNIFICANCE_LEVEL))
        results[f"{gain:.2f}"] = {
            "single_run": {
                "b_selected": float(np.mean(~is_tie & (first_b > first_a))),
                "a_selected": float(np.mean(~is_tie & (first_a > first_b))),
                "tie": float(np.mean(is_tie)),
            },
            "wilcoxon_rejection_rate": rejection_rates,
        }
    return results


def worked_example() -> Results:
    """Table 2: non-informative model A versus informative model B (K = 3, N = 20)."""
    labels = np.array([0] * 14 + [1] * 4 + [2] * 2)
    predictions = np.array([0] * 8 + [1] * 3 + [2] * 3 + [0] * 1 + [1] * 3 + [2] * 2)
    model_a = np.tile([0.7, 0.2, 0.1], (labels.size, 1))
    model_b = np.full((labels.size, 3), 0.175)
    model_b[np.arange(labels.size), predictions] = 0.65

    table: Results = {}
    for name, probabilities in (("A", model_a), ("B", model_b)):
        metrics = discrimination_metrics(labels, probabilities)
        table[name] = {
            "Accuracy": float(metrics["Accuracy"]),
            "Macro-precision": float(metrics["Macro-precision"]),
            "Macro-recall": float(metrics["Macro-recall"]),
            "Macro-F1": float(metrics["Macro-F1"]),
            "Macro cF1": float(metrics["Macro cF1"]),
            "ECE": float(expected_calibration_error(labels, probabilities, CONVENTIONAL_ECE_BINS)),
            "Brier score": float(brier_score(labels, probabilities)),
        }
    return table


# --------------------------------------------------------------------------- output


def plot_probability_of_correct_selection(selection: Results, path: Path) -> None:
    """Fig. 1: PCS versus test-set size for scenarios S1 and S3a."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matplotlib.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 7})
    styles = {
        "Accuracy": ("tab:gray", "s", "Accuracy"),
        "Macro-F1": ("tab:blue", "o", "Macro-F1"),
        "Macro cF1": ("tab:orange", "^", "MacrocF1"),
        "ECE (B=15)": ("tab:red", "v", r"ECE ($B=15$)"),
        "ECE (B=R(N))": ("tab:pink", "<", r"ECE ($B=\lceil N^{1/3}\rceil$)"),
        "ACE (R=10)": ("tab:purple", "x", r"ACE ($R=10$)"),
        "ACE (R=R(N))": ("tab:green", "D", r"ACE ($R=\lceil N^{1/3}\rceil$)"),
        "Brier score": ("black", "*", "Brier score"),
    }
    panels = (
        ("S1", "(a) S1: informativeness", ("Accuracy", "Macro-F1", "Macro cF1", "Brier score")),
        (
            "S3a",
            "(b) S3a: overconfidence",
            ("Macro cF1", "ECE (B=15)", "ECE (B=R(N))", "ACE (R=10)", "ACE (R=R(N))", "Brier score"),
        ),
    )
    figure, axes = plt.subplots(1, 2, figsize=(3.5, 2.5), sharey=True)
    for axis, (scenario, title, metric_names) in zip(axes, panels):
        for name in metric_names:
            color, marker, label = styles[name]
            values = [selection[scenario][str(size)][name]["pcs"] for size in TEST_SET_SIZES]
            axis.plot(TEST_SET_SIZES, values, color=color, marker=marker, markersize=3, linewidth=1, label=label)
        axis.axhline(0.5, color="gray", linestyle=":", linewidth=0.8)
        axis.set_title(title, fontsize=7)
        axis.set_xlabel("Test-set size $N$")
        axis.set_xticks(TEST_SET_SIZES)
        axis.set_ylim(-0.03, 1.03)
        axis.grid(alpha=0.3, linewidth=0.5)
    axes[0].set_ylabel("PCS")

    handles, labels = [], []
    for axis in axes:
        for handle, label in zip(*axis.get_legend_handles_labels()):
            if label not in labels:
                handles.append(handle)
                labels.append(label)
    figure.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=6)
    figure.tight_layout(rect=(0, 0.22, 1, 1))
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def print_summary(results: Results) -> None:
    print("Table 2 (worked example)")
    for model, metrics in results["worked_example"].items():
        print(f"  {model}: " + ", ".join(f"{name}={value:.4f}" for name, value in metrics.items()))

    print("\nPCS (N = 10 / 20 / 30 / 50)")
    for scenario, by_size in results["selection"].items():
        print(f"  {scenario}")
        for name in HIGHER_IS_BETTER:
            values = " / ".join(f"{by_size[str(size)][name]['pcs']:.3f}" for size in TEST_SET_SIZES)
            a_better = " / ".join(f"{by_size[str(size)][name]['a_better']:.3f}" for size in TEST_SET_SIZES)
            print(f"    {name:<18} PCS {values}   A preferred {a_better}")

    print("\nStability of the calibrated model (mean +/- sd)")
    for size, metrics in results["stability"].items():
        print(f"  N = {size}: " + ", ".join(f"{name}={m['mean']:.3f}+/-{m['sd']:.3f}" for name, m in metrics.items()))

    print("\nComparison protocol (macro-F1, N = 30)")
    for gain, outcome in results["protocol"].items():
        print(f"  gain {gain}: single run {outcome['single_run']}, Wilcoxon rejection {outcome['wilcoxon_rejection_rate']}")


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repetitions", type=int, default=10_000, help="test sets per scenario and size")
    parser.add_argument("--protocol-repetitions", type=int, default=2_000, help="repetitions of Section 4.4")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--results", type=Path, default=script_dir / "results.json")
    parser.add_argument("--figure", type=Path, default=script_dir.parent / "fig_pcs.pdf")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    results: Results = {
        "settings": {
            "seed": args.seed,
            "repetitions": args.repetitions,
            "protocol_repetitions": args.protocol_repetitions,
            "class_prior": CLASS_PRIOR.tolist(),
            "test_set_sizes": list(TEST_SET_SIZES),
        },
        "worked_example": worked_example(),
        "selection": run_selection_experiment(rng, args.repetitions),
        "stability": run_stability_experiment(rng, args.repetitions),
        "protocol": run_protocol_experiment(rng, args.protocol_repetitions),
    }
    args.results.write_text(json.dumps(results, indent=2), encoding="utf-8")
    plot_probability_of_correct_selection(results["selection"], args.figure)
    print_summary(results)


if __name__ == "__main__":
    main()
