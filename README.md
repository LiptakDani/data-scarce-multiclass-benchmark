# Data-scarce multiclass benchmark

Simulation code and results for the paper **"A Framework for Comparing Multiclass Classifiers under Data Scarcity"** (submitted to *Expert Systems with Applications*).

A single Monte-Carlo script reproduces every number in the paper's evaluation (Section 4):

| Paper item | Content | Key in `results.json` |
|---|---|---|
| Table 2 | Worked example: non-informative model A versus informative model B (K = 3, N = 20) | `worked_example` |
| Table 3, Fig. 1 | Probability of correct selection (PCS) in scenarios S1–S4 | `selection` |
| Section 4.3, *Stability* | Mean and standard deviation of every metric for the calibrated model of S3 | `stability` |
| Section 4.4 | Validation of the statistical comparison protocol (single run versus Wilcoxon test) | `protocol` |

## Contents

```
simulation/benchmark_simulation.py   Monte-Carlo simulation (all experiments)
simulation/results.json              results reported in the paper (default settings)
fig_pcs.pdf                          Fig. 1 of the paper
requirements.txt                     Python dependencies
```

## Requirements

- Python ≥ 3.9
- NumPy ≥ 1.20
- Matplotlib (used only for the figure)

Tested with Python 3.14.3, NumPy 2.4.4 and Matplotlib 3.11.0.

```
pip install -r requirements.txt
```

## Usage

```
python simulation/benchmark_simulation.py
```

| Option | Default | Meaning |
|---|---|---|
| `--repetitions` | 10000 | Test sets per scenario and test-set size |
| `--protocol-repetitions` | 2000 | Repetitions of the protocol experiment (Section 4.4) |
| `--seed` | 2026 | Seed of the NumPy random generator |
| `--results` | `simulation/results.json` | Output JSON file |
| `--figure` | `fig_pcs.pdf` (repository root) | Output figure |

With the default settings, the run takes about 20 seconds on a desktop computer. The regenerated `results.json` is byte-identical to the committed file, and the regenerated figure is pixel-identical to `fig_pcs.pdf` (only the PDF creation date differs). A summary of all results is printed to the console.

## Simulation setup

- Five classes with prior (0.50, 0.20, 0.15, 0.10, 0.05) and stratified test sets of size N ∈ {10, 20, 30, 50}.
- Latent Gaussian class scores with separability μ; the predictor is the exact posterior (Eq. 34 of the paper), optionally with temperature scaling T.
- In every scenario, model B is better than model A by construction:

| Scenario | Model A | Model B |
|---|---|---|
| S1 | Non-informative predictor that always outputs the class prior | Informative, class-balanced model (μ = 1.0) |
| S2 | Calibrated model with randomly permuted probabilities of the non-predicted classes | Calibrated model (μ = 1.5) |
| S3a | Overconfident model (T = 0.5) | Calibrated model (μ = 1.5) |
| S3b | Underconfident model (T = 2.0) | Calibrated model (μ = 1.5) |
| S4 | Weaker model (μ = 1.0) | Stronger model (μ = 1.5) |

Compared metrics: accuracy; macro-precision, macro-recall and macro-F1; the proposed macro cPrecision, cRecall and cF1; ECE with B = 15 and B = R(N) bins; ACE with R = 10 and R = R(N) ranges; and the multiclass Brier score.

## Structure of `results.json`

- `settings`: seed, repetitions, class prior and test-set sizes.
- `worked_example[model][metric]`: metric values of models A and B (Table 2).
- `selection[scenario][N][metric]`:
  - `b_better`, `a_better`, `tie`: fractions of test sets on which each outcome occurs.
  - `pcs = b_better + 0.5 · tie` (Table 3 lists N = 20; Fig. 1 plots S1 and S3a for all N).
- `stability[N][metric]`: `mean` and `sd` over the test sets for the calibrated model. `Undefined precision` is the average number of classes whose precision is undefined.
- `protocol[gain]`, where `gain` is the separability advantage of model B (0.00, 0.25, 0.50):
  - `single_run`: fractions of single-run comparisons that select B, select A, or tie.
  - `wilcoxon_rejection_rate[runs]`: rejection rate of the two-sided Wilcoxon signed-rank test at α = 0.05 with 10, 20 or 30 runs.

## License

MIT; see [LICENSE](LICENSE).

## Citation

The citation will be added after publication.
