# Illustration 17: Improving FPtP with prediction
# Non-linear case of Illustration 16 with N = 200. FPtP uses the support alpha h(y) + (1 - alpha) z^n instead of z^n.
# Output: fig/ill17-FPtP-improvement.png, fig/ill17-FPtP-improvement.csv
# Run:    python ill17-FPtP-improvement.py            (about 5 minutes with 2 cores)
#         python ill17-FPtP-improvement.py --plot     (figure only, from the csv)
import sys

import numpy as np
from joblib import Parallel, delayed

from common import (BLUE, GREEN, RED, exante_regret, h_sine, line_plot, load_csv, newsvendor_pair, save_csv, save_fig,
                    weighted_order)
from learners import train

# ---------- setting ----------
SIGMA = 0.5                              # sd of the noise
N = 200                                  # training observations
N_REP = 1000                             # pairs of training and testing sets (100 new covariates each)
ALPHAS = np.linspace(0.0, 1.0, 21)       # alpha = 0 is FPtP and alpha = 1 is PTO
LEARNERS = ["forest", "adaboost", "lssvm"]


def replicate(r):
    """Regrets on pair r, shape (alpha, learner). Same data and learners as in Illustration 16."""
    Y, z, Y_new = newsvendor_pair(r, N, SIGMA)
    h = h_sine(Y_new)
    rng = np.random.default_rng([2070, r, N])
    regret = np.zeros((len(ALPHAS), 3))
    for i, learner in enumerate(LEARNERS):
        z_hat, W = train(learner, Y, z[:, None], Y_new, rng)
        x_pto, x_fptp = z_hat[:, 0], weighted_order(W, z)
        # c(a + b x, a + b z) = (p_c - p_s) a + b c(x, z) for b >= 0, so moving the support moves the order in the same way
        for j, alpha in enumerate(ALPHAS):
            regret[j, i] = exante_regret(alpha * x_pto + (1 - alpha) * x_fptp, h, SIGMA)
    return regret


def simulate():
    out = np.array(Parallel(n_jobs=-1)(delayed(replicate)(r) for r in range(N_REP)))
    save_csv("ill17-FPtP-improvement", ["alpha"], ALPHAS, LEARNERS, out.transpose(1, 0, 2))


def plot():
    t = load_csv("ill17-FPtP-improvement")
    fig, ax = line_plot(ALPHAS, [(t["forest"], "Random forest", RED, "o", "-"), (t["adaboost"], "AdaBoost", GREEN, "o", "-"),
                                 (t["lssvm"], "LS-SVM", BLUE, "o", "-")], r"$\alpha$", "Average ex-ante regret")
    ax.set_xlim(-0.025, 1.025)
    save_fig(fig, "ill17-FPtP-improvement")


if __name__ == "__main__":
    if "--plot" not in sys.argv:
        simulate()
    plot()
