# Illustration 16: FPtP improves upon PTO
# PTO and FPtP with the same learner (random forest, AdaBoost or LS-SVM), under a linear and a non-linear cost.
# Output: fig/ill16-FPtP-vs-PTO_{a_forest,b_adaboost,c_lssvm}.png, fig/ill16-FPtP-vs-PTO.csv
# Run:    python ill16-FPtP-vs-PTO.py            (about 1 hour with 2 cores)
#         python ill16-FPtP-vs-PTO.py --plot     (figures only, from the csv)
import sys

import numpy as np
from joblib import Parallel, delayed

from common import (GREEN, RED, exante_regret, h_sine, load_csv, log_x, newsvendor_pair, plt, save_csv, save_fig,
                    weighted_order)
from learners import train

# ---------- setting ----------
# linear case:     knapsack of Illustration 13, z_m = h_m(y) + eps_m
# non-linear case: newsvendor of Illustration 7 with h(y) = 5 + 1.5 sin(pi y1) + 1.25 y2 - 0.75 y3
XI = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
SIGMA = 0.5                              # sd of the noise in both cases
NS = [50, 100, 200, 400, 800]            # training observations
N_TEST = 100                             # new covariates
N_REP = 1000                             # pairs of training and testing sets
LEARNERS = ["forest", "adaboost", "lssvm"]


def h_knapsack(y):
    u = 4.0 * (y - XI)
    return np.exp(u) - u


def knapsack_regret(z_hat, h):
    """Ex-ante regret of picking the supplier with the lowest z_hat, averaged over the new covariates."""
    return np.mean(h[np.arange(len(h)), z_hat.argmin(axis=1)] - h.min(axis=1))


def replicate(r, N):
    """Regrets on pair r, shape (case, learner, model). The training set is the first N of 800 observations."""
    regret = np.zeros((2, 3, 2))

    # linear case: FPtP minimizes x' sum_n w^n(y) z^n
    rng = np.random.default_rng([2067, r])
    y, y_new = rng.uniform(size=(800, 1)), rng.uniform(size=(N_TEST, 1))
    z = h_knapsack(y) + SIGMA * rng.standard_normal((800, 5))
    y, z, h = y[:N], z[:N], h_knapsack(y_new)
    rng = np.random.default_rng([2068, r, N])
    for i, learner in enumerate(LEARNERS):
        z_hat, W = train(learner, y, z, y_new, rng)
        regret[0, i] = knapsack_regret(z_hat, h), knapsack_regret(W @ z, h)

    # non-linear case: FPtP minimizes sum_n w^n(y) c(x, z^n)
    Y, z, Y_new = newsvendor_pair(r, N, SIGMA)
    h = h_sine(Y_new)
    rng = np.random.default_rng([2070, r, N])
    for i, learner in enumerate(LEARNERS):
        z_hat, W = train(learner, Y, z[:, None], Y_new, rng)
        regret[1, i] = exante_regret(z_hat[:, 0], h, SIGMA), exante_regret(weighted_order(W, z), h, SIGMA)
    return regret


def simulate():
    out = np.array([Parallel(n_jobs=-1)(delayed(replicate)(r, N) for r in range(N_REP)) for N in NS])
    models = [f"{case}_{learner}_{model}" for case in ("linear", "nonlinear") for learner in LEARNERS for model in ("PTO", "FPtP")]
    save_csv("ill16-FPtP-vs-PTO", ["N"], NS, models, out.reshape(len(NS), N_REP, 12))


def plot():
    t = load_csv("ill16-FPtP-vs-PTO")
    top = max(t[f"nonlinear_{learner}_PTO"].max() for learner in LEARNERS)
    for learner, suffix in zip(LEARNERS, ("a_forest", "b_adaboost", "c_lssvm")):
        fig, ax = plt.subplots(figsize=(2.25, 2.05))
        for model, color, marker, shift in (("PTO", RED, "o", 0.0), ("FPtP", GREEN, "s", 3.2)):
            style = dict(color=color, lw=1.4, marker=marker, ms=2.4)
            ax.plot(NS, t[f"nonlinear_{learner}_{model}"], **style)
            ax.plot(NS, t[f"linear_{learner}_{model}"], ls=(shift, (3.2, 3.2)), **style)
        # legend: color = model, line style = case
        ax.plot([], [], color=RED, lw=1.4, marker="o", ms=2.4, label="PTO")
        ax.plot([], [], color=GREEN, lw=1.4, marker="s", ms=2.4, label="FPtP")
        ax.plot([], [], color="0.3", lw=1.4, label="Non-linear")
        ax.plot([], [], color="0.3", lw=1.4, ls=(0, (3.2, 3.2)), label="Linear")
        log_x(ax, NS)
        ax.set_ylim(-0.03 * top, 1.35 * top)
        ax.set_xlabel("Sample size $N$")
        ax.set_ylabel("Average ex-ante regret")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right", ncol=2, fontsize=6, handlelength=1.8, handletextpad=0.4, labelspacing=0.3,
                  columnspacing=0.8, borderpad=0.3, frameon=True, framealpha=0.95)
        save_fig(fig, "ill16-FPtP-vs-PTO_" + suffix)


if __name__ == "__main__":
    if "--plot" not in sys.argv:
        simulate()
    plot()
