# Illustration 4: More degrees of freedom = slower convergence
# Newsvendor. The demand distribution is estimated by a normal distribution, KO (3 normal kernels) or SAA,
# in three cases: all are well-specified / the normal family is wrong / both the normal family and KO are wrong.
# Output: fig/ill04-dof_{1,2,3}{a_cdf,b_regret}.png, fig/ill04-dof.csv
# Run:    python ill04-dof.py            (about 50 minutes with 2 cores)
#         python ill04-dof.py --plot     (figures only, from the csv)
import sys

import numpy as np
from joblib import Parallel, delayed
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from scipy import special
from scipy.optimize import brentq

from common import BLUE, GREEN, RED, line_plot, load_csv, log_x, save_csv, save_fig

# ---------- setting ----------
P_C, P_S = 1.0, 50.0
CR = 1 - P_C / P_S                       # critical ratio 0.98
# true demand: mixture with parts (weight, mean, sd); sd = 0 is a point mass
CASES = {1: [(1.0, 30.0, 5.0)],
         2: [(0.97, 30.0, 5.0), (0.03, 52.0, 4.0)],
         3: [(0.97, 30.0, 5.0), (0.03, 52.0, 0.0)]}
NS = [25, 50, 100, 200, 400, 800, 1600, 3200, 6400, 12800]
N_REP = 1000                             # data sets for each case
L = 3                                    # number of kernels in KO
MIN_SD = 1.0                             # smallest sd of a kernel
SEED = 20261217


def normal_pdf(x, m, s):
    return np.exp(-0.5 * ((x - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))


# ---------- true distribution ----------
def F(x, case):
    """P(z <= x)"""
    return sum(w * (special.ndtr((x - m) / s) if s > 0 else (x >= m)) for w, m, s in CASES[case])


def F_left(x, case):
    """P(z < x)"""
    return sum(w * (special.ndtr((x - m) / s) if s > 0 else (x > m)) for w, m, s in CASES[case])


def f(x, case):
    """Density without the point mass."""
    return sum(w * normal_pdf(x, m, s) for w, m, s in CASES[case] if s > 0)


def C(x, case):
    """Expected cost: (p_c - p_s) x + p_s E[(x - z)^+]"""
    over = sum(w * ((x - m) * special.ndtr((x - m) / s) + s ** 2 * normal_pdf(x, m, s) if s > 0 else max(x - m, 0.0))
               for w, m, s in CASES[case])
    return (P_C - P_S) * x + P_S * over


def ex_ante_order(case):
    """98% quantile of the true distribution, by bisection."""
    lo, hi = 0.0, 100.0
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if F(mid, case) >= CR else (mid, hi)
    return hi


def sample(case, n, rng):
    w, m, s = np.array(CASES[case]).T
    k = rng.choice(len(w), n, p=w)
    return m[k] + s[k] * rng.standard_normal(n)


# ---------- KS distance sup_z |F_hat(z) - F(z)| ----------
GRID = np.linspace(-20.0, 100.0, 2401)


def ks_smooth(F_hat, f_hat, case):
    """Normal and KO: the largest gap is where f_hat = f (found by bisection) or at the point mass."""
    gap = f_hat(GRID) - f(GRID, case)
    i = np.nonzero(gap[:-1] * gap[1:] < 0)[0]
    a, b, sign = GRID[i], GRID[i + 1], np.sign(gap[i])
    for _ in range(30):
        c = 0.5 * (a + b)
        same = np.sign(f_hat(c) - f(c, case)) == sign
        a, b = np.where(same, c, a), np.where(same, b, c)
    x = np.concatenate([GRID, 0.5 * (a + b), [m for _, m, s in CASES[case] if s == 0]])
    return max(np.abs(F_hat(x) - F(x, case)).max(), np.abs(F_hat(x) - F_left(x, case)).max())


def ks_saa(z, case):
    """SAA (z sorted): check both sides of every jump."""
    x = np.unique(np.concatenate([z, [m for _, m, s in CASES[case] if s == 0]]))
    right = np.searchsorted(z, x, side="right") / len(z)
    left = np.searchsorted(z, x, side="left") / len(z)
    return max(np.abs(right - F(x, case)).max(), np.abs(left - F_left(x, case)).max())


# ---------- KO: weights, centres and sds of the kernels by maximum likelihood (EM) ----------
def e_step(z, m, s, w):
    """Log-likelihood (without the constant) and the share of each kernel in each observation."""
    log_p = np.log(w) - np.log(s) - 0.5 * ((z[:, None] - m) / s) ** 2
    top = log_p.max(axis=1, keepdims=True)
    r = np.exp(log_p - top)
    total = r.sum(axis=1, keepdims=True)
    return float(np.sum(top[:, 0] + np.log(total[:, 0]))), r / total


def em(z, m, s, w):
    N, old = len(z), -np.inf
    for _ in range(2000):
        loglik, r = e_step(z, m, s, w)
        # M step, with sd >= 1
        n = r.sum(axis=0) + 1e-300
        w = np.maximum(n / N, 1e-12)
        w /= w.sum()
        m = (r * z[:, None]).sum(axis=0) / n
        s = np.sqrt(np.maximum((r * (z[:, None] - m) ** 2).sum(axis=0) / n, MIN_SD ** 2))
        if loglik - old < 1e-7 * N:
            break
        old = loglik
    return e_step(z, m, s, w)[0], m, s, w        # the log-likelihood of the returned parameters


def fit_ko(z, rng, previous):
    """Best of several starting points (previous = fit on the smaller data set)."""
    s0, w0 = np.full(L, max(z.std() / L, MIN_SD)), np.full(L, 1 / L)
    starts = [(np.quantile(z, [1 / 6, 0.5, 5 / 6]), s0, w0), (np.quantile(z, [0.25, 0.75, 0.99]), s0, w0)]
    if previous is not None:
        starts.append(previous)
    if len(z) <= 200:
        starts += [(rng.choice(z, L, replace=False), s0, w0) for _ in range(2)]
    fits = [em(z, *start) for start in starts]
    _, m, s, w = max(fits, key=lambda fit: fit[0])
    i = np.argsort(m)
    return m[i], s[i], w[i]


# ---------- experiment ----------
def replicate(case, seed):
    """One data set. Returns the KS distance and the regret, shape (N, estimator, 2)."""
    rng = np.random.default_rng(seed)
    z_all = sample(case, NS[-1], rng)
    C_ante = C(ex_ante_order(case), case)
    out = np.zeros((len(NS), 3, 2))
    ko = None
    for i, N in enumerate(NS):
        z = z_all[:N]                    # the first N observations
        # normal family (maximum likelihood)
        mu, sd = z.mean(), z.std()
        x = mu + sd * special.ndtri(CR)
        out[i, 0] = ks_smooth(lambda t: special.ndtr((t - mu) / sd), lambda t: normal_pdf(t, mu, sd), case), C(x, case) - C_ante
        # KO
        ko = fit_ko(z, rng, ko)
        m, s, w = ko
        F_ko = lambda t: np.sum(w * special.ndtr((np.asarray(t)[..., None] - m) / s), axis=-1)
        f_ko = lambda t: np.sum(w * normal_pdf(np.asarray(t)[..., None], m, s), axis=-1)
        x = brentq(lambda t: F_ko(t) - CR, -200, 400, xtol=1e-10)
        out[i, 1] = ks_smooth(F_ko, f_ko, case), C(x, case) - C_ante
        # SAA
        z = np.sort(z)
        x = z[int(np.ceil(CR * N)) - 1]
        out[i, 2] = ks_saa(z, case), C(x, case) - C_ante
    return out


def simulate():
    jobs = [(case, seed) for case in CASES for seed in np.random.SeedSequence(SEED + case).generate_state(N_REP)]
    out = Parallel(n_jobs=-1)(delayed(replicate)(case, int(seed)) for case, seed in jobs)
    out = np.array(out).reshape(3, N_REP, len(NS), 6)            # (case, data set, N, estimator x measure)
    save_csv("ill04-dof", ["case", "N"], [(case, N) for case in CASES for N in NS],
             ["KS_normal", "regret_normal", "KS_KO", "regret_KO", "KS_SAA", "regret_SAA"],
             out.transpose(0, 2, 1, 3).reshape(-1, N_REP, 6))


# ---------- figures ----------
YLIM = {(1, "KS"): (9.534e-4, 0.20368), (2, "KS"): (1.5652e-3, 0.19937), (3, "KS"): (2.657e-3, 0.19568),
        (1, "regret"): (1.8236e-4, 2.8982), (2, "regret"): (6.9565e-3, 6.563), (3, "regret"): (-0.004, 9.8681)}


def plot():
    t = load_csv("ill04-dof")
    for case in CASES:
        for key, suffix, ylabel in (("KS", "a_cdf", "Average CDF error"), ("regret", "b_regret", "Average regret")):
            d = t[t["case"] == case]
            fig, ax = line_plot(NS, [(d[key + "_normal"], "Parametric family (normal)", RED, "o", "-"),
                                     (d[key + "_KO"], "KO ($L=3$)", GREEN, "s", "-"),
                                     (d[key + "_SAA"], "SAA", BLUE, "^", "-")],
                                "Sample size $N$", ylabel, "lower left")
            log_x(ax, [25, 100, 400, 1600, 6400])
            ax.margins(x=0.04)
            if (case, key) == (3, "regret"):                     # SAA reaches 0: linear axis below 0.01
                ax.set_yscale("symlog", linthresh=0.01, linscale=0.5)
                ax.yaxis.set_major_locator(FixedLocator([0, 0.01, 0.1, 1]))
                ax.yaxis.set_major_formatter(FuncFormatter(
                    lambda v, _: "0" if v == 0 else r"$\mathdefault{10^{%d}}$" % round(np.log10(v))))
                ax.yaxis.set_minor_locator(NullLocator())
            else:
                ax.set_yscale("log")
                ax.minorticks_off()
            ax.set_ylim(*YLIM[case, key])
            save_fig(fig, "ill04-dof_%d%s" % (case, suffix))


if __name__ == "__main__":
    if "--plot" not in sys.argv:
        simulate()
    plot()
