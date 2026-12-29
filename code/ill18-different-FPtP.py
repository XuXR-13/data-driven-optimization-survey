# Illustration 18: How do FPtP, Ens-ETO and Jit-ETO compare on ensemble models?
# Non-linear case (newsvendor) of Illustration 16 with the same random forest.
# Output: fig/ill18-different-FPtP_{a_size,b_noise}.png, fig/ill18-different-FPtP.csv
# Run:    python ill18-different-FPtP.py            (about 1 hour with 2 cores)
#         python ill18-different-FPtP.py --plot     (figures only, from the csv)
import sys

import numpy as np
from joblib import Parallel, delayed

from common import (BLUE, CR, GREEN, RED, exante_regret, h_sine, line_plot, load_csv, log_x, newsvendor_pair, save_csv,
                    save_fig)
from learners import predict_tree, predict_trees, random_forest, train_trees, weights_trees

# ---------- setting ----------
I = 100                                  # Ens-ETO: number of trees; Jit-ETO: number of samples of artificial noise
SIGMAS = np.arange(11) / 20              # sd of the artificial noise in Jit-ETO: 0, 0.05, ..., 0.5
SIGMA_0 = 0.2                            # the best sigma for every N in figure (a), used in both figures
NS = [50, 100, 200, 400, 800]            # figure (a): N with delta = 0.5
DELTAS = np.arange(11) / 10              # figure (b): delta with N = 200
N_REP = 1000                             # pairs of training and testing sets (100 new covariates each)


def order(values, weights):
    """argmin_x sum_i w^i c(x, value^i) for each row: the weighted 3/4 quantile (all weights are positive)."""
    i = np.argsort(values, axis=1)
    cdf = np.cumsum(np.take_along_axis(weights, i, axis=1), axis=1)
    k = np.argmax(cdf >= (CR - 1e-9) * cdf[:, [-1]], axis=1)
    return np.take_along_axis(values, i, axis=1)[np.arange(len(k)), k]


def replicate(r, N, delta, sigmas):
    """Regrets of FPtP, Ens-ETO and Jit-ETO on pair r, shape (sigma, 3)."""
    Y, z, Y_new = newsvendor_pair(r, N, delta)
    rng = np.random.default_rng([2070, r, N])
    trees, votes = train_trees(random_forest, Y, z[:, None], rng)
    n = len(Y_new)
    # FPtP: past demands z^n with weights w^n(y)
    x_fptp = order(np.tile(z, (n, 1)), weights_trees(trees, votes, Y, Y_new))
    # Ens-ETO: predictions h^i(y) of the trees with equal weights
    x_ens = order(np.hstack([predict_tree(tree, Y_new) for tree in trees]), np.full((n, I), 1 / I))
    # Jit-ETO: predictions h(y + noise^i) of the forest, weighted by the density of the noise ~ N(0, sigma^2 I_3)
    noise = rng.standard_normal((n, I, 3))
    density = np.exp(-(noise ** 2).sum(axis=2) / 2)
    regret = []
    for sigma in sigmas:
        Y_jit = Y_new[:, None] + sigma * noise
        x_jit = order(predict_trees(trees, votes, Y_jit.reshape(-1, 3)).reshape(n, I), density)
        regret.append([exante_regret(x, h_sine(Y_new), delta) for x in (x_fptp, x_ens, x_jit)])
    return regret


def simulate():
    x, out = [], []
    for N, delta in [(N, 0.5) for N in NS] + [(200, delta) for delta in DELTAS if delta != 0.5]:
        sigmas = SIGMAS if delta == 0.5 else [SIGMA_0]           # all sigmas are only tried in figure (a)
        regret = np.array(Parallel(n_jobs=-1)(delayed(replicate)(r, N, delta, sigmas) for r in range(N_REP)))
        x += [(N, delta, sigma) for sigma in sigmas]
        out += list(regret.transpose(1, 0, 2))
    save_csv("ill18-different-FPtP", ["N", "delta", "sigma"], x, ["FPtP", "Ens_ETO", "Jit_ETO"], np.array(out))


def plot():
    t = load_csv("ill18-different-FPtP")
    t = np.sort(t[t["sigma"] == SIGMA_0], order=["N", "delta"])
    a, b = t[t["delta"] == 0.5], t[t["N"] == 200]
    top = max(a["FPtP"].max(), b["Jit_ETO"].max())
    for d, x, xlabel, legend, suffix in ((a, NS, "Sample size $N$", "upper right", "a_size"),
                                         (b, DELTAS, r"Noise scale $\delta$", "upper center", "b_noise")):
        fig, ax = line_plot(x, [(d["FPtP"], "FPtP", GREEN, "s", "-"), (d["Ens_ETO"], "Ens-ETO", BLUE, "^", "-"),
                                (d["Jit_ETO"], "Jit-ETO", RED, "o", "-")], xlabel, "Average ex-ante regret", legend)
        if x is NS:
            log_x(ax, NS)
        else:
            ax.set_xticks(DELTAS[::2])
        ax.set_ylim(-0.03 * top, 1.08 * top)
        save_fig(fig, "ill18-different-FPtP_" + suffix)


if __name__ == "__main__":
    if "--plot" not in sys.argv:
        simulate()
    plot()
