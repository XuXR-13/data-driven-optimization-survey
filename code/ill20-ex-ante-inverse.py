# Illustration 20: Inverse optimization with ex-ante oracle decisions
# Newsvendor of Illustration 7 with delta = 2 and a linear learner. Inverse optimization learns from the ex-post oracle
# decisions or from the ex-ante oracle decisions, which are estimated by R-ETO.
# Output: fig/ill20-ex-ante-inverse.png, fig/ill20-ex-ante-inverse.csv
# Run:    python ill20-ex-ante-inverse.py            (about 3 minutes with 2 cores)
#         python ill20-ex-ante-inverse.py --plot     (figure only, from the csv)
import sys

import numpy as np
from joblib import Parallel, delayed
from scipy.optimize import linprog

from common import (GREEN, RED, exante_regret, fit_ols, h_linear, line_plot, load_csv, log_x, predict_ols, saa_order,
                    sample_y, save_csv, save_fig)

# ---------- setting ----------
DELTA = 2.0                              # noise scale
NS = [25, 50, 100, 200, 400, 800, 1600, 3200, 6400]      # training observations
N_TEST = 100                             # new covariates
N_REP = 1000                             # pairs of training and testing sets
SEED = 2097


def fit_inverse(Y, x):
    """min_h sum_n |x*(h(y^n)) - x^n| with h(y) = b0 + b'y. For the newsvendor x*(z) = z, so this is a least absolute
    deviation regression. We solve its dual, max u'x s.t. X'u = 0, -1 <= u <= 1, and b are the multipliers of X'u = 0."""
    X = np.column_stack([np.ones(len(x)), Y])
    return -linprog(-x, A_eq=X.T, b_eq=np.zeros(4), bounds=(-1.0, 1.0), method="highs").eqlin.marginals


def replicate(r, N):
    """Regrets on pair r. The training set is the first N of 6,400 observations."""
    rng = np.random.default_rng([SEED, r])
    Y, xi = sample_y(rng, NS[-1])[:N], rng.standard_normal(NS[-1])[:N]
    Y_new = sample_y(rng, N_TEST)
    z = h_linear(Y) + DELTA * xi
    # decisions to learn from
    x_expost = z                                                 # x*(z^n) = z^n
    b = fit_ols(Y, z)
    x_exante = predict_ols(b, Y) + saa_order(z - predict_ols(b, Y))          # R-ETO at y^n; b is not used after this
    # inverse optimization, then order h(y) at the new covariates
    return [exante_regret(predict_ols(fit_inverse(Y, x), Y_new), h_linear(Y_new), DELTA) for x in (x_expost, x_exante)]


def simulate():
    out = np.array([Parallel(n_jobs=-1)(delayed(replicate)(r, N) for r in range(N_REP)) for N in NS])
    save_csv("ill20-ex-ante-inverse", ["N"], NS, ["Inverse_expost", "Inverse_exante"], out)


def plot():
    t = load_csv("ill20-ex-ante-inverse")
    fig, ax = line_plot(NS, [(t["Inverse_expost"], "Inverse, ex-post", RED, "o", "-"),
                             (t["Inverse_exante"], "Inverse, ex-ante", GREEN, "s", "-")],
                        "Sample size $N$", "Average ex-ante regret", "upper right")
    log_x(ax, NS[::2])
    ax.set_ylim(-0.042, 1.4)
    ax.set_yticks([0.0, 0.5, 1.0])
    save_fig(fig, "ill20-ex-ante-inverse")


if __name__ == "__main__":
    if "--plot" not in sys.argv:
        simulate()
    plot()
