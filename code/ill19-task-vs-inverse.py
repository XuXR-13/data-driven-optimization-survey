# Illustration 19: Dangers of forgoing learning relationship between y and z
# Knapsack of Illustration 15 (two routes). End-to-end learning with a classification tree is compared with inverse
# optimization with the linear learner h(y) = B y. Both learn from (y^n, x*(z^n)).
# Output: fig/ill19-task-vs-inverse.png, fig/ill19-task-vs-inverse.csv
# Run:    python ill19-task-vs-inverse.py            (about 2 minutes with 2 cores)
#         python ill19-task-vs-inverse.py --plot     (figure only, from the csv)
import sys

import numpy as np
from joblib import Parallel, delayed

from common import GREEN, RED, line_plot, load_csv, log_x, save_csv, save_fig
from learners import grow_tree, predict_tree

# ---------- setting ----------
# z = B y + eps with B = diag(1, 1.5), y ~ U[0,3]^2 and eps ~ N(0, I). A decision is True for route b, False for route a.
B = np.array([1.0, 1.5])
Y_MAX = 3.0
NS = [25, 50, 100, 200, 400, 800, 1600, 3200, 6400]      # training observations
N_TEST = 100                             # new covariates
N_REP = 1000                             # pairs of training and testing sets
LEAVES = (1, 2, 5, 10, 20, 50, 100, 200)                 # smallest leaf size of the tree (chosen by cross-validation)
SEED = 20261228


# ---------- end-to-end learning ----------
def grow(Y, x, leaf):
    """Classification tree. For 0/1 labels, the squared error in grow_tree is the Gini impurity."""
    return grow_tree(Y, x[:, None].astype(float), np.argsort(Y, axis=0), np.ones(len(Y), np.int64), leaf)


def decide_tree(tree, Y):
    """The most frequent route in the leaf."""
    return predict_tree(tree, Y)[:, 0] > 0.5


def fit_tree(Y, x, rng):
    """The leaf size has the fewest wrong routes in 5-fold cross-validation (the largest one if there are ties)."""
    N = len(Y)
    leaves = [leaf for leaf in LEAVES if leaf <= N // 3]
    wrong = np.zeros(len(leaves))
    for fold in np.array_split(rng.permutation(N), 5):
        rest = np.setdiff1d(np.arange(N), fold)
        wrong += [np.sum(decide_tree(grow(Y[rest], x[rest], leaf), Y[fold]) != x[fold]) for leaf in leaves]
    return grow(Y, x, max(leaf for leaf, w in zip(leaves, wrong) if w == wrong.min()))


# ---------- inverse optimization ----------
def fit_inverse(Y, x):
    """min_B sum_n ||x*(B y^n) - x*(z^n)||. The decision x*(B y) is b if y2 <= omega y1 (or the opposite, "above"), so we
    count the wrong routes for omega between any two slopes y2^n / y1^n. omega is the midpoint of the best interval."""
    slope = Y[:, 1] / Y[:, 0]
    i = np.argsort(slope)
    slope, x = slope[i], x[i]
    # wrong[k]: number of wrong routes if b is picked for the k lowest slopes
    wrong = np.r_[0, np.cumsum(~x)] + x.sum() - np.r_[0, np.cumsum(x)]
    above = len(x) - wrong.max() < wrong.min()
    k = int(np.argmax(wrong) if above else np.argmin(wrong))
    low, high = slope[k - 1] if k > 0 else 0.0, slope[k] if k < len(x) else np.inf
    return (low + high) / 2 if np.isfinite(high) else 2 * low, above


def decide_inverse(fit, Y):
    omega, above = fit
    return (Y[:, 1] <= omega * Y[:, 0]) != above


# ---------- experiment ----------
def regret(x, Y):
    """Ex-ante regret, averaged over the new covariates."""
    h = Y * B
    return np.mean(np.where(x, h[:, 1], h[:, 0]) - h.min(axis=1))


def replicate(r, N):
    """Regrets of End-to-end and Inverse on pair r. The training set is the first N of 6,400 observations."""
    rng = np.random.default_rng([SEED, r])
    Y = rng.uniform(0.0, Y_MAX, (NS[-1], 2))
    z = Y * B + rng.standard_normal((NS[-1], 2))
    Y_new = rng.uniform(0.0, Y_MAX, (N_TEST, 2))
    Y, z = Y[:N], z[:N]
    x = z[:, 1] < z[:, 0]                                        # ex-post oracle x*(z^n)
    tree = fit_tree(Y, x, np.random.default_rng([SEED + 1, r, N]))
    return regret(decide_tree(tree, Y_new), Y_new), regret(decide_inverse(fit_inverse(Y, x), Y_new), Y_new)


def simulate():
    out = np.array([Parallel(n_jobs=-1)(delayed(replicate)(r, N) for r in range(N_REP)) for N in NS])
    save_csv("ill19-task-vs-inverse", ["N"], NS, ["End_to_end", "Inverse"], out)


def plot():
    t = load_csv("ill19-task-vs-inverse")
    fig, ax = line_plot(NS, [(t["End_to_end"], "End-to-end", RED, "o", "-"), (t["Inverse"], "Inverse", GREEN, "s", "-")],
                        "Sample size $N$", "Average ex-ante regret", "upper right")
    log_x(ax, NS[::2])
    ax.set_ylim(-0.006, 0.2)
    ax.set_yticks([0.0, 0.05, 0.1, 0.15, 0.2])
    save_fig(fig, "ill19-task-vs-inverse")


if __name__ == "__main__":
    if "--plot" not in sys.argv:
        simulate()
    plot()
