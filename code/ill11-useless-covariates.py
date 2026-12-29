# Illustration 11: Useless covariates
# Newsvendor of Illustration 7 with delta = 2. K covariates that have no effect on the demand are added to the
# regression, which is fitted by OLS or by Lasso.
# Output: fig/ill11-useless-covariates_{a_expost,b_exante}.png, fig/ill11-useless-covariates.csv
# Run:    python ill11-useless-covariates.py            (about 3 minutes with 2 cores)
#         python ill11-useless-covariates.py --plot     (figures only, from the csv)
import sys
import warnings

import numpy as np
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LassoCV

from common import (GREEN, RED, exante_regret, expost_regret, fit_ols, h_linear, line_plot, load_csv, predict_ols,
                    saa_order, sample_y, save_csv, save_fig)

# ---------- setting ----------
DELTA = 2.0                              # noise scale
KS = np.arange(0, 151, 25)               # number of useless covariates, all U[0,1]
N = 200                                  # training observations
N_TEST = 100                             # new covariates
N_REP = 1000                             # pairs of training and testing sets
SEED = 2057


def fit_lasso(X, z):
    """The penalty is chosen by 5-fold cross-validation from 30 values between lam_max and lam_max / 1000,
    where lam_max is the smallest penalty that sets all coefficients to 0."""
    lam_max = np.abs((X - X.mean(axis=0)).T @ (z - z.mean())).max() / len(z)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        fit = LassoCV(cv=5, alphas=np.geomspace(lam_max, lam_max / 1000, 30), max_iter=10000).fit(X, z)
    return np.append(fit.intercept_, fit.coef_)


def replicate(r):
    """Regrets on pair r, shape (K, 8)."""
    rng = np.random.default_rng([SEED, r])
    Y, Y_new = sample_y(rng, N), sample_y(rng, N_TEST)
    z = h_linear(Y) + DELTA * rng.standard_normal(N)
    U, U_new = rng.uniform(size=(N, KS[-1])), rng.uniform(size=(N_TEST, KS[-1]))
    h = h_linear(Y_new)
    out = []
    for K in KS:
        # the first K useless covariates are added
        X, X_new = np.column_stack([Y, U[:, :K]]), np.column_stack([Y_new, U_new[:, :K]])
        row = []
        for fit in (fit_ols, fit_lasso):
            b = fit(X, z)
            x_pto = predict_ols(b, X_new)
            x_eto = x_pto + saa_order(z - predict_ols(b, X))
            row += [regret(x, h, DELTA) for regret in (expost_regret, exante_regret) for x in (x_pto, x_eto)]
        out.append(row)
    return out


def simulate():
    out = np.array(Parallel(n_jobs=-1)(delayed(replicate)(r) for r in range(N_REP)))
    models = [f"{regret}_{model}_{fit}" for fit in ("OLS", "Lasso") for regret in ("expost", "exante") for model in ("PTO", "ETO")]
    save_csv("ill11-useless-covariates", ["K"], KS, models, out.transpose(1, 0, 2))


def plot():
    t = load_csv("ill11-useless-covariates")
    for key, suffix, ylabel in (("expost", "a_expost", "Average ex-post regret"),
                                ("exante", "b_exante", "Average ex-ante regret")):
        fig, ax = line_plot(KS, [(t[key + "_PTO_OLS"], "PTO, OLS", RED, "o", "-"),
                                 (t[key + "_PTO_Lasso"], "PTO, Lasso", RED, "o", "--"),
                                 (t[key + "_ETO_OLS"], "ETO, OLS", GREEN, "o", "-"),
                                 (t[key + "_ETO_Lasso"], "ETO, Lasso", GREEN, "o", "--")],
                            "Number of useless covariates $K$", ylabel)
        ax.set_xticks(KS)
        ax.set_xlim(-3.75, 153.75)
        save_fig(fig, "ill11-useless-covariates_" + suffix)


if __name__ == "__main__":
    if "--plot" not in sys.argv:
        simulate()
    plot()
