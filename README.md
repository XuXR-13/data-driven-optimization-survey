# Code for "An Idiosyncratic Perspective on Modeling Principles for Data-driven Optimization"

This repository contains the code and the results of the numerical Illustrations in the paper.

- `code`: one script for each Illustration. `common.py` and `learners.py` contain the functions shared by the scripts.
- `fig`: the figures (`.png`) and the results behind them (`.csv`).

## Requirements

Python 3.9 or later with

- numpy, matplotlib, joblib
- scipy 1.7 or later
- scikit-learn (only for Illustration 11)
- numba (only for Illustrations 16 - 19)

```
pip install numpy "scipy>=1.7" matplotlib joblib scikit-learn numba
```

## How to run

```
cd code
python ill07-expost-exante.py
```

Each script runs the simulation, writes the results to a csv file in `fig` and draws the figures from this file.
Some scripts take a long time. To draw the figures from the csv file without running the simulation again, add `--plot`:

```
python ill04-dof.py --plot
```

| Illustration | Title | Script | Time (2 cores) | `--plot` |
|---|---|---|---|---|
| 4 | More degrees of freedom = slower convergence, less misspecification | `ill04-dof.py` | 50 minutes | yes |
| 5 | Bias-variance trade-off in DRO | `ill05-dro-bv.py` | 15 minutes | yes |
| 6 | Conservativeness against sampling uncertainty is a Sisyphean task | `ill06-sisyphean.py` | < 1 minute | no |
| 7 | Ex-post or ex-ante | `ill07-expost-exante.py` | < 1 minute | no |
| 10 | Impact of unobserved covariates | `ill10-unobserved-covariates.py` | < 1 minute | no |
| 11 | Over-fitting in a large number of useless covariates | `ill11-useless-covariates.py` | 3 minutes | yes |
| 12 | Extreme points are unstable to perturbations of the objective | `ill12-perturb-instability.py` | < 1 minute | no |
| 13 | Non-uniform importance of estimated values | `ill13-non-uniform-importance.py` | < 1 minute | no |
| 14 | Non-alignment in prediction and optimization directions | `ill14-non-align.py` | 2 minutes | yes |
| 15 | Necessity of controlling accuracy in IEO | `ill15-ieo-accuracy.py` | < 1 minute | no |
| 16 | FPtP improves upon PTO | `ill16-FPtP-vs-PTO.py` | 1 hour | yes |
| 17 | FPtP improves with prediction | `ill17-FPtP-improvement.py` | 5 minutes | yes |
| 18 | How do FPtP, Ens-ETO and Jit-ETO compare on ensemble models? | `ill18-different-FPtP.py` | 1 hour | yes |
| 19 | Dangers of forgoing learning relationship between y and z | `ill19-task-vs-inverse.py` | 2 minutes | yes |
| 20 | Inverse optimization with ex-ante oracle decisions | `ill20-ex-ante-inverse.py` | 3 minutes | yes |

The other Illustrations have no code.

## Notes

- The setting of each Illustration is at the top of its script.
- In the csv files, a column that ends with `_ci95` is the half-width of the 95% confidence interval.
- The random seeds are fixed. The results can still differ slightly between computers and versions of numpy. The differences are much smaller than the
  confidence intervals.
