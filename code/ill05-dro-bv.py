# Illustration 5: Bias-variance trade-off in DRO
# Mean-variance portfolio, DRO with the type-2 Wasserstein ball of radius rho around the empirical distribution.
# Output: fig/ill05-dro-bv_{a_distribution,b_decision,c_cost}.png, fig/ill05-dro-bv.csv
# Run:    python ill05-dro-bv.py            (about 15 minutes with 2 cores)
#         python ill05-dro-bv.py --plot     (figures only, from the csv)
import sys

import numpy as np
from joblib import Parallel, delayed
from scipy.optimize import brentq, minimize

from common import BLUE, GREEN, RED, load_csv, plt, save_fig, save_table

# ---------- setting ----------
D = 10                                   # assets
GAMMA = 1.5                              # risk weight
N = 200                                  # observations in each training set
M = 1000                                 # training sets
RHOS = np.r_[0.0, np.geomspace(0.005, 2.0, 15)]          # Wasserstein radii, rho = 0 is SAA
SEED = 20261205

# true returns: z_d = mu_d + f + sigma_d xi_d with f ~ N(0, 0.15^2) and xi_d ~ N(0, 1)
_rng = np.random.default_rng(2026)       # mu and sigma are drawn once
MU = _rng.uniform(0.04, 0.16, D)
SIGMA = _rng.uniform(0.10, 0.30, D)
SIGMA_F = 0.15
COV = SIGMA_F ** 2 * np.ones((D, D)) + np.diag(SIGMA ** 2)


def sample(rng, m, n):
    """m training sets of n observations."""
    f = SIGMA_F * rng.standard_normal((m, n, 1))
    return MU + f + SIGMA * rng.standard_normal((m, n, D))


def C(x):
    """True cost gamma Var(x'z) - E[x'z]"""
    return GAMMA * x @ COV @ x - MU @ x


def ex_ante_oracle():
    """min C(x) over the simplex: x_d = (mu_d - tau)^+ / (2 gamma sigma_d^2), with tau such that sum_d x_d = 1."""
    x = lambda tau: np.maximum(MU - tau, 0.0) / (2 * GAMMA * SIGMA ** 2)
    return x(brentq(lambda tau: x(tau).sum() - 1.0, MU.min() - 10.0, MU.max()))


# ---------- DRO ----------
def solve_dro(mu_hat, cov_hat, rho, x0):
    """The reformulation in the text has an inner minimum over lambda. We solve the same problem written with
    c in R instead of lambda, because it is convex in (x, c):
        min_{x, c} gamma (sqrt(x' cov_hat x + (mu_hat' x - c)^2) + rho ||x||)^2 - c + 1 / (4 gamma)"""
    def objective(v):
        x, c = v[:-1], v[-1]
        Sx, q = cov_hat @ x, mu_hat @ x - c
        root, norm = np.sqrt(x @ Sx + q * q), np.linalg.norm(x)
        t = root + rho * norm
        gradient = np.append(2 * GAMMA * t * ((Sx + q * mu_hat) / root + rho * x / norm), 2 * GAMMA * t * (-q / root) - 1.0)
        return GAMMA * t * t - c + 1.0 / (4 * GAMMA), gradient

    res = minimize(objective, np.append(x0, mu_hat @ x0 + 1.0 / (2 * GAMMA)), jac=True, method="SLSQP",
                   bounds=[(0.0, None)] * D + [(None, None)],
                   constraints={"type": "eq", "fun": lambda v: v[:-1].sum() - 1.0, "jac": lambda v: np.append(np.ones(D), 0.0)},
                   options={"ftol": 1e-14, "maxiter": 1000})
    x = np.maximum(res.x[:-1], 0.0)
    return x / x.sum()


def worst_case(Z, x, rho):
    """Support points of the worst-case distribution Q* at x: each z^n moves along x, with weight 1/N."""
    mu_hat = Z.mean(axis=0)
    dev = (Z - mu_hat) @ x                                       # x'(z^n - mu_hat)
    s, h = np.sqrt(np.mean(dev ** 2)), rho * np.linalg.norm(x)
    if rho == 0.0:
        return Z
    # t = lambda / ||x||^2 at the optimal multiplier lambda; the movement uses the whole budget rho
    t = brentq(lambda t: 1 / (4 * t * t) + (GAMMA * s / (t - GAMMA)) ** 2 - h * h, GAMMA * (1 + 1e-12), GAMMA + 1e8)
    move = -1 / (2 * t) + GAMMA / (t - GAMMA) * dev
    return Z + np.outer(move, x / (x @ x))


def solve_all(Z):
    """DRO decisions and worst-case distributions on one training set, for every radius."""
    mu_hat = Z.mean(axis=0)
    cov_hat = (Z - mu_hat).T @ (Z - mu_hat) / N
    x, X = np.full(D, 1.0 / D), []
    for rho in RHOS:
        x = solve_dro(mu_hat, cov_hat, rho, x)
        X.append(x)
    return np.array(X)


# ---------- MMD with the Gaussian kernel k(z, z') = exp(-||z - z'||^2 / (2 ell^2)) ----------
def mean_k_P(z, ell):
    """E k(z, Z) for Z ~ P = N(MU, COV), in closed form."""
    A = ell ** 2 * np.eye(D) + COV
    dz = z - MU
    return ell ** D / np.sqrt(np.linalg.det(A)) * np.exp(-0.5 * np.einsum("ij,ij->i", dz @ np.linalg.inv(A), dz))


def sum_k_block(A, start, stop, ell):
    """Sum of k over the pairs (i, j) with i in the block. Pairs with j > stop are counted twice."""
    def k(B, C):
        G = -2.0 * (B @ C.T)
        G += (B * B).sum(1)[:, None]
        G += (C * C).sum(1)[None, :]
        return np.exp(G * np.float32(-0.5 / ell ** 2))
    B = A[start:stop]
    total = float(k(B, B).sum(dtype=np.float64))
    for j in range(stop, len(A), 20000):
        total += 2.0 * float(k(B, A[j:j + 20000]).sum(dtype=np.float64))
    return total


def mmd_decomposition(atoms, ell):
    """atoms (M, N, D): support points of Q*_1, ..., Q*_M, and Q_bar is their mixture.
    Returns MMD^2(Q_bar, P), average of MMD^2(Q*_m, Q_bar), average of MMD^2(Q*_m, P)."""
    flat = atoms.reshape(-1, D)
    k_QP = mean_k_P(flat, ell).mean()                                                # E k(Q_bar, P)
    k_PP = ell ** D / np.sqrt(np.linalg.det(ell ** 2 * np.eye(D) + 2 * COV))         # E k(P, P)
    k_QQ = np.mean([np.exp(-0.5 * np.sum((z[:, None] - z[None]) ** 2, axis=2) / ell ** 2).mean() for z in atoms])
    A = (flat - MU).astype(np.float32)
    blocks = Parallel(n_jobs=-1)(delayed(sum_k_block)(A, i, min(i + 500, len(A)), ell) for i in range(0, len(A), 500))
    k_bar = sum(blocks) / len(A) ** 2                                                # E k(Q_bar, Q_bar)
    return k_bar - 2 * k_QP + k_PP, k_QQ - k_bar, k_QQ - 2 * k_QP + k_PP


# ---------- experiment ----------
def simulate():
    data = sample(np.random.default_rng(SEED), M, N)             # the same training sets for every radius
    X = np.array(Parallel(n_jobs=-1)(delayed(solve_all)(Z) for Z in data))           # (M, radius, D)
    x_ante = ex_ante_oracle()
    # bandwidth of the kernel: median distance between two draws from P
    rng = np.random.default_rng(SEED + 1)
    ell = np.median(np.linalg.norm(sample(rng, 1, 4000)[0] - sample(rng, 1, 4000)[0], axis=1))

    rows = []
    for j, rho in enumerate(RHOS):
        x, x_bar = X[:, j], X[:, j].mean(axis=0)
        # (a) distribution
        a = mmd_decomposition(np.array([worst_case(Z, x_m, rho) for Z, x_m in zip(data, x)]), ell)
        # (b) decision
        b = (np.sum((x_bar - x_ante) ** 2), np.mean(np.sum((x - x_bar) ** 2, axis=1)),
             np.mean(np.sum((x - x_ante) ** 2, axis=1)))
        # (c) cost
        C_mean = np.mean([C(x_m) for x_m in x])
        c = C(x_bar) - C(x_ante), C_mean - C(x_bar), C_mean - C(x_ante)
        rows.append((rho, *a, *b, *c))
    save_table("ill05-dro-bv", ["rho"] + [p + s for p in "abc" for s in ("_bias", "_variance", "_total")], rows)


# ---------- figures ----------
def plot():
    t = load_csv("ill05-dro-bv")
    for p, suffix, labels, ylabel in (
            ("a", "a_distribution", ("Bias$^2$", "Variance", "MSE"), "Squared MMD"),
            ("b", "b_decision", ("Bias$^2$", "Variance", "MSE"), "Squared distance"),
            ("c", "c_cost", ("Bias", "Variance", "Expected regret"), "Extra cost")):
        total = t[p + "_total"]
        fig, ax = plt.subplots(figsize=(2.25, 2.05))
        ax.plot(t["rho"], t[p + "_bias"], color=RED, lw=1.4, marker="o", ms=2.4, label=labels[0])
        ax.plot(t["rho"], t[p + "_variance"], color=GREEN, lw=1.4, marker="o", ms=2.4, label=labels[1])
        ax.plot(t["rho"], total, color=BLUE, lw=1.6, marker="s", ms=2.6, label=labels[2])
        ax.set_xscale("symlog", linthresh=0.005, linscale=0.35)
        ax.set_xlim(-0.0008, 2.6)
        ax.set_xticks([0, 0.01, 0.1, 1])
        ax.set_xticklabels(["0", "0.01", "0.1", "1"])
        ax.xaxis.set_minor_locator(plt.NullLocator())
        if p == "a":
            ax.set_yscale("log")
        else:
            ax.set_ylim(bottom=0)
        # dashed line at the best radius
        i, bottom = np.argmin(total), ax.get_ylim()[0]
        ax.vlines(t["rho"][i], bottom, total[i], colors="k", linestyles="--", lw=0.9, zorder=5)
        ax.set_ylim(bottom=bottom)
        ax.set_xlabel(r"Wasserstein radius $\rho$")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left", fontsize=6, handlelength=1.3, handletextpad=0.4, labelspacing=0.3, borderpad=0.3,
                  markerscale=0.8, frameon=True, framealpha=0.95)
        save_fig(fig, "ill05-dro-bv_" + suffix)


if __name__ == "__main__":
    if "--plot" not in sys.argv:
        simulate()
    plot()
