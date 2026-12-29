# Functions shared by the illustrations.
# Packages: numpy, scipy, matplotlib, joblib; scikit-learn for ill11; numba for ill16 - ill19.
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fig")
os.makedirs(FIG, exist_ok=True)


# ---------- newsvendor of Illustration 7 (also used in 10, 11, 16, 17, 18 and 20) ----------
# cost c(x, z) = p_c x - p_s min(x, z)
P_C, P_S = 1.0, 4.0
CR = (P_S - P_C) / P_S                   # critical ratio 3/4


def sample_y(rng, size):
    """Covariates: y1 ~ U[0,1], y2 ~ Bernoulli(0.3), y3 ~ Bernoulli(2/7)."""
    y1 = rng.uniform(0.0, 1.0, size)
    y2 = rng.binomial(1, 0.3, size).astype(float)
    y3 = rng.binomial(1, 2.0 / 7.0, size).astype(float)
    return np.stack([y1, y2, y3], axis=-1)


def h_linear(Y):
    """True h(y) in Illustrations 7, 11 and 20."""
    return 20.0 + 6.0 * Y[..., 0] + 5.0 * Y[..., 1] - 3.0 * Y[..., 2]


def h_sine(Y):
    """True h(y) in Illustrations 16, 17 and 18."""
    return 5.0 + 1.5 * np.sin(np.pi * Y[..., 0]) + 1.25 * Y[..., 1] - 0.75 * Y[..., 2]


def newsvendor_pair(r, N, delta):
    """Pair r in Illustrations 16, 17 and 18: N training observations (Y, z) and 100 new covariates."""
    rng = np.random.default_rng([2069, r])
    Y, Y_new = sample_y(rng, 800), sample_y(rng, 100)
    z = h_sine(Y) + delta * rng.standard_normal(800)
    return Y[:N], z[:N], Y_new


def cost(x, z):
    return P_C * x - P_S * np.minimum(x, z)


def expected_cost(x, h, delta):
    """E[c(x, z)] for z ~ N(h, delta^2), in closed form."""
    if delta == 0.0:
        return cost(x, h)
    k = (x - h) / delta
    return (P_C - P_S) * h + delta * (P_S * norm.pdf(k) + k * (P_S * norm.cdf(k) - (P_S - P_C)))


def expost_regret(x, h, delta):
    """E[c(x, z) - c(z, z)], averaged over the new covariates. The ex-post oracle orders z."""
    return np.mean(expected_cost(x, h, delta) - (P_C - P_S) * h)


def exante_regret(x, h, delta):
    """E[c(x, z)] - E[c(x_ante, z)], averaged over the new covariates.
    The ex-ante oracle orders the 3/4 quantile of z given y."""
    x_ante = h + delta * norm.ppf(CR)
    return np.mean(expected_cost(x, h, delta) - expected_cost(x_ante, h, delta))


def saa_order(z):
    """argmin_x (1/N) sum_n c(x, z^n): the smallest z^n whose empirical CDF is at least 3/4."""
    return np.sort(z)[int(np.ceil(CR * len(z))) - 1]


def weighted_order(W, z):
    """argmin_x sum_n w^n c(x, z^n) for each row of W. The sum is piecewise linear in x with kinks at z^n,
    so it is enough to compare x = z^1, ..., z^N. Weights can be negative, but each row sums to 1."""
    i = np.argsort(z)
    x, W = z[i], W[:, i]
    sales = np.cumsum(W * x, axis=1) + x * (1.0 - np.cumsum(W, axis=1))      # sum_n w^n min(x, z^n)
    return x[np.argmin(P_C * x - P_S * sales, axis=1)]


# ---------- OLS with an intercept ----------
def fit_ols(Y, z):
    return np.linalg.lstsq(np.column_stack([np.ones(len(z)), Y]), z, rcond=None)[0]


def predict_ols(b, Y):
    return b[0] + Y @ b[1:]


# ---------- results (csv files in the fig folder) ----------
def save_table(name, header, rows):
    np.savetxt(os.path.join(FIG, name + ".csv"), rows, fmt="%.8g", delimiter=",", header=",".join(header), comments="")


def save_csv(name, keys, x, models, a):
    """One row for each x: average of every model over the pairs and half-width of its 95% confidence interval.
    a has shape (len(x), number of pairs, number of models)."""
    mean, ci = a.mean(axis=1), 1.96 * a.std(axis=1, ddof=1) / np.sqrt(a.shape[1])
    rows = np.column_stack([x, np.stack([mean, ci], axis=2).reshape(len(mean), -1)])
    save_table(name, keys + [m + s for m in models for s in ("", "_ci95")], rows)


def load_csv(name):
    return np.genfromtxt(os.path.join(FIG, name + ".csv"), delimiter=",", names=True)


# ---------- figures ----------
RED, GREEN, BLUE = "#c0392b", "#1e8449", "#1f4e79"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "TeX Gyre Termes"],
                     "mathtext.fontset": "stix", "font.size": 9})


def line_plot(x, lines, xlabel, ylabel, legend="upper left"):
    """lines: list of (values, label, color, marker, line style). legend: its place, or None."""
    fig, ax = plt.subplots(figsize=(3.1, 2.0))
    for values, label, color, marker, ls in lines:
        ax.plot(x, values, color=color, ls=ls, lw=1.5, marker=marker, ms=2.4, label=label)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    if legend is not None:
        ax.legend(loc=legend, fontsize=7, handlelength=1.6, frameon=True, framealpha=0.95)
    return fig, ax


def log_x(ax, ticks):
    ax.set_xscale("log")
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.xaxis.set_minor_locator(plt.NullLocator())


def save_fig(fig, name, pad=1.08):
    fig.tight_layout(pad=pad)
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=220)
    plt.close(fig)
