# Illustration 13: Non-uniform importance of estimated values
# Contextual knapsack: pick the cheapest of 5 suppliers. PTO with OLS is compared with PTO with weighted OLS, where
# the two suppliers with the lowest predicted costs have a larger weight.
# Output: fig/ill13-non-uniform-importance_{a_error,b_regret}.png, fig/ill13-non-uniform-importance.csv
import numpy as np
from matplotlib.lines import Line2D

from common import GREEN, RED, line_plot, load_csv, log_x, save_csv, save_fig

# ---------- setting ----------
# cost of supplier m: z_m = h_m(y) + eps_m, h_m(y) = exp(4 (y - xi_m)) - 4 (y - xi_m), eps_m ~ N(0, 0.5^2), y ~ U[0,1]
XI = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
SIGMA = 0.5
WEIGHT = 21.0                            # weight of the two suppliers with the lowest predicted costs (others: 1)
NS = [25, 50, 100, 200, 400, 800, 1600, 3200, 6400]
N_TEST = 200                             # testing observations
N_REP = 1000                             # pairs of training and testing sets
SEED = 20261217


def h(y):
    u = 4.0 * (y[:, None] - XI)
    return np.exp(u) - u


def features(y):
    return np.column_stack([np.ones(len(y)), y, y * y])


def wls(X, z, w):
    """Weighted least squares for each supplier. z and w have shape (N, 5); returns coefficients of shape (5, 3)."""
    A = np.einsum("nm,ni,nj->mij", w, X, X)
    b = np.einsum("nm,ni,nm->mi", w, X, z)
    return np.linalg.solve(A, b[..., None])[..., 0]


def two_lowest(costs):
    """True for the two lowest costs in each row."""
    return np.argsort(np.argsort(costs, axis=1), axis=1) < 2


def simulate():
    out = np.zeros((len(NS), N_REP, 6))
    for r, seed in enumerate(np.random.SeedSequence(SEED).generate_state(N_REP)):
        rng = np.random.default_rng(seed)
        y = rng.uniform(0.0, 1.0, NS[-1])
        z = h(y) + SIGMA * rng.standard_normal((NS[-1], 5))
        y_test = rng.uniform(0.0, 1.0, N_TEST)
        h_test = h(y_test)
        z_test = h_test + SIGMA * rng.standard_normal((N_TEST, 5))
        X, X_test = features(y), features(y_test)
        cheapest_two = two_lowest(h_test)
        for i, N in enumerate(NS):
            # OLS, and weighted OLS with the weights from the OLS predictions
            b_ols = wls(X[:N], z[:N], np.ones((N, 5)))
            weights = np.where(two_lowest(X[:N] @ b_ols.T), WEIGHT, 1.0)
            b_weighted = wls(X[:N], z[:N], weights)
            row = []
            for b in (b_ols, b_weighted):
                z_hat = X_test @ b.T
                error = (z_hat - z_test) ** 2
                pick = z_hat.argmin(axis=1)                      # PTO picks the lowest predicted cost
                regret = h_test[np.arange(N_TEST), pick] - h_test.min(axis=1)        # ex-ante regret
                row += [error.mean(), error[cheapest_two].mean(), regret.mean()]
            out[i, r] = row
    save_csv("ill13-non-uniform-importance", ["N"], NS,
             ["error_all_OLS", "error_two_OLS", "regret_OLS", "error_all_weighted", "error_two_weighted", "regret_weighted"],
             out)


def plot():
    t = load_csv("ill13-non-uniform-importance")
    ticks = [25, 100, 400, 1600, 6400]

    # (a) color: OLS or weighted; line style: all suppliers or the two cheapest
    fig, ax = line_plot(NS, [(t["error_all_OLS"], None, RED, "o", "-"), (t["error_two_OLS"], None, RED, "o", "--"),
                             (t["error_all_weighted"], None, GREEN, "s", "-"), (t["error_two_weighted"], None, GREEN, "s", "--")],
                        "Sample size $N$", "Average prediction error", legend=None)
    log_x(ax, ticks)
    ax.margins(x=0.04)
    ax.set_ylim(0.0, 1.148)
    style = dict(fontsize=7, handlelength=2.2, labelspacing=0.3, borderpad=0.3, borderaxespad=0.3, frameon=True,
                 framealpha=0.95)
    line = lambda color, marker, ls: Line2D([], [], color=color, marker=marker, ms=2.4, lw=1.5, ls=ls)
    first = ax.legend([line(RED, "o", "-"), line(GREEN, "s", "-")], ["OLS", "Weighted"], loc="lower left", **style)
    ax.legend([line("0.3", None, "-"), line("0.3", None, "--")], ["All suppliers", "Cheapest two"], loc="lower right", **style)
    ax.add_artist(first)
    save_fig(fig, "ill13-non-uniform-importance_a_error")

    # (b)
    fig, ax = line_plot(NS, [(t["regret_OLS"], "OLS", RED, "o", "-"), (t["regret_weighted"], "Weighted", GREEN, "s", "-")],
                        "Sample size $N$", "Average ex-ante regret", "lower left")
    log_x(ax, ticks)
    ax.margins(x=0.04)
    ax.set_ylim(0.013576, 0.132114)
    save_fig(fig, "ill13-non-uniform-importance_b_regret")


if __name__ == "__main__":
    simulate()
    plot()
