# Illustration 14: Non-alignment in prediction and optimization directions
# Knapsack with 5 suppliers and linear costs. At the OLS estimates, we compare the direction d1 of the Lasso penalty with
# the direction d2 that reduces the expected cost.
# Output: fig/ill14-non-align_{a_theta,b_regret,c_prediction}.png, fig/ill14-non-align_{theta,lambda}.csv
# Run:    python ill14-non-align.py            (about 2 minutes)
#         python ill14-non-align.py --plot     (figures only, from the csv)
import sys

import numpy as np

from common import BLUE, GREEN, RED, line_plot, load_csv, plt, save_csv, save_fig, save_table

# ---------- setting ----------
# z = beta0 + beta y + eps with y ~ U[0,1] and eps ~ N(0, 25 I)
BETA0 = np.array([1.04, 1.36, 2.0, 2.96, 4.24])
BETA = np.array([3.2, 1.6, 0.0, -1.6, -3.2])
SIGMA = 5.0
N_W = 9                                  # covariates w ~ U[0,1]^9 that have no effect on z
N = 200                                  # training observations
M = 2000                                 # training sets
LAMBDAS = np.arange(21) / 20             # Lasso penalties 0, 0.05, ..., 1
LAMBDA_B = 0.35                          # penalty in figure (b)
SEED = 20261222


def expected_cost(a, b):
    """E[z' x_hat(y, w)] under the true model. For each row of a (one draw of w), x_hat picks the supplier with the lowest
    a_m + b_m y. The integral over y is exact, as the pick only changes where two lines cross."""
    i, j = np.triu_indices(5, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        cross = (a[:, j] - a[:, i]) / (b[i] - b[j])
    cross = np.clip(np.where(np.isfinite(cross), cross, 0.0), 0.0, 1.0)
    ends = np.sort(np.column_stack([np.zeros(len(a)), cross, np.ones(len(a))]), axis=1)
    middle = 0.5 * (ends[:, :-1] + ends[:, 1:])
    pick = (a[:, None, :] + middle[:, :, None] * b).argmin(axis=2)
    return np.mean(np.sum(BETA0[pick] * np.diff(ends, axis=1) + BETA[pick] * np.diff(ends ** 2, axis=1) / 2, axis=1))


COST_ANTE = expected_cost(BETA0[None], BETA)                     # ex-ante oracle

# E[phi phi'] for phi = (1, y, w), used for the prediction error
G = np.full((2 + N_W, 2 + N_W), 0.25)
G[0, :] = G[:, 0] = 0.5
np.fill_diagonal(G, 1.0 / 3.0)
G[0, 0] = 1.0
B_TRUE = np.zeros((2 + N_W, 5))                                  # true coefficients of (1, y, w)
B_TRUE[0], B_TRUE[1] = BETA0, BETA


def simulate():
    rng = np.random.default_rng(SEED)
    w = np.random.default_rng(1).uniform(0.0, 1.0, (500, N_W))   # 500 draws of w for the expected cost
    theta, regret_b, error = np.zeros(M), np.zeros(M), np.zeros((len(LAMBDAS), M, 2))
    for r in range(M):
        X = np.column_stack([np.ones(N), rng.uniform(0.0, 1.0, (N, 1 + N_W))])       # (1, y, w)
        z = BETA0 + np.outer(X[:, 1], BETA) + SIGMA * rng.standard_normal((N, 5))

        # orthonormalize the columns of X, so that U'U / N = I and X = U T^{-1}
        Q, R = np.linalg.qr(X)
        sign = np.sign(np.diag(R))
        U, T = np.sqrt(N) * Q * sign, np.sqrt(N) * np.linalg.inv((R.T * sign).T)

        # OLS on the orthonormal covariates, 11 x 5 coefficients (the first row is the intercept)
        b_ols = U.T @ z / N

        def cost(b):
            b = T @ b                                            # coefficients of (1, y, w)
            return expected_cost(b[0] + w @ b[2:], b[1])

        def prediction_error(b):
            """E[(h_hat_m(y, w) - z_m)^2] for a new observation, averaged over the 5 suppliers as in Illustration 13.
            It is the squared error to the true h_m(y) plus the variance of the noise."""
            d = T @ b - B_TRUE
            return np.einsum("im,ij,jm->", d, G, d) / 5 + SIGMA ** 2

        # d1: direction of the Lasso penalty; d2: negative gradient of the expected cost (finite differences)
        d1, d2 = -np.sign(b_ols), np.zeros_like(b_ols)
        for i in np.ndindex(*b_ols.shape):
            step = np.zeros_like(b_ols)
            step[i] = 1e-5
            d2[i] = -(cost(b_ols + step) - cost(b_ols - step)) / 2e-5
        theta[r] = np.degrees(np.arccos(np.sum(d1 * d2) / np.linalg.norm(d1) / np.linalg.norm(d2)))

        # Lasso: with orthonormal covariates, it shrinks every OLS coefficient by lambda
        lasso = lambda lam: np.sign(b_ols) * np.maximum(np.abs(b_ols) - lam, 0.0)
        regret_b[r] = cost(lasso(LAMBDA_B)) - COST_ANTE
        for k, lam in enumerate(LAMBDAS):
            error[k, r] = prediction_error(lasso(lam)), prediction_error(b_ols)
    save_table("ill14-non-align_theta", ["theta", "regret_Lasso"], np.column_stack([theta, regret_b]))
    save_csv("ill14-non-align_lambda", ["lambda"], LAMBDAS, ["error_Lasso", "error_OLS"], error)


def plot():
    t = load_csv("ill14-non-align_theta")
    # (a) PDF of theta
    fig, ax = plt.subplots(figsize=(3.1, 2.0))
    bins = np.arange(65, 116)
    ax.hist(t["theta"], bins=bins, density=True, histtype="stepfilled", color=BLUE, alpha=0.25)
    ax.hist(t["theta"], bins=bins, density=True, histtype="step", color=BLUE, lw=1.0)
    ax.set_xlim(65, 115)
    ax.set_ylim(bottom=0)
    ax.set_xlabel(r"$\theta$ (degrees)")
    ax.set_ylabel("PDF")
    ax.grid(alpha=0.3)
    save_fig(fig, "ill14-non-align_a_theta")
    # (b) theta against the regret of Lasso
    fig, ax = plt.subplots(figsize=(3.1, 2.0))
    ax.scatter(t["theta"], t["regret_Lasso"], s=3, color=BLUE, alpha=0.5, linewidths=0)
    ax.set_xlim(65, 115)
    ax.set_xlabel(r"$\theta$ (degrees)")
    ax.set_ylabel("Ex-ante regret")
    ax.grid(alpha=0.3)
    save_fig(fig, "ill14-non-align_b_regret")
    # (c) prediction error against lambda
    t = load_csv("ill14-non-align_lambda")
    fig, ax = line_plot(LAMBDAS, [(t["error_OLS"], "OLS", RED, "o", "-"), (t["error_Lasso"], "Lasso", GREEN, "s", "-")],
                        r"$\lambda$", "Average prediction error", "lower right")
    ax.margins(x=0.04, y=0.08)
    save_fig(fig, "ill14-non-align_c_prediction")


if __name__ == "__main__":
    if "--plot" not in sys.argv:
        simulate()
    plot()
