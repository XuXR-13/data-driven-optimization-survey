# Illustration 15: Necessity of controlling accuracy in IEO
# Pick the cheaper of two routes a and b. PTO and IEO both fit h(y) = B y with a diagonal B. Some data points have a
# wrong label: the noise makes the route with the higher expected cost look cheaper.
# Output: fig/ill15-ieo-accuracy_{a_ieo,b_regret}.png, fig/ill15-ieo-accuracy.csv
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.integrate import simpson

from common import BLUE, GREEN, RED, line_plot, load_csv, plt, save_csv, save_fig

# ---------- setting ----------
# z = B y + eps with B = diag(1, 1.5), y ~ U[0,3]^2 and eps ~ N(0, I)
B = np.array([1.0, 1.5])
OMEGA = B[0] / B[1]                      # b is cheaper in expectation if and only if y2 <= (2/3) y1
Y_MAX = 3.0
N = 100                                  # data points in each data set
N_WRONG = 20                             # data points with a wrong label
LEFT = [20, 15, 10, 5, 0]                # wrong labels left in figure (b)
N_REP = 1000                             # data sets in figure (b)
SEED = 20261222


def wrong_label(y, z):
    return (z[:, 1] < z[:, 0]) != (y[:, 1] <= OMEGA * y[:, 0])


def draw_data_sets():
    """Data sets with exactly 20 wrong labels (the others are thrown away). The first one is used in figure (a)."""
    data, seed = [], SEED
    while len(data) < N_REP:
        rng = np.random.default_rng(seed)
        y, eps = rng.uniform(0.0, Y_MAX, (N, 2)), rng.standard_normal((N, 2))
        if wrong_label(y, y * B + eps).sum() == N_WRONG:
            data.append((y, eps, seed))
        seed += 1
    return data


# ---------- PTO and IEO ----------
# With h(y) = diag(b_a, b_b) y, the decision is b if and only if y2 <= omega y1, where omega = b_a / b_b.
# (Negative b_a and b_b give the opposite rule, which always has a higher observed cost here.)
def pto(y, z):
    """OLS without intercept for each route."""
    return (y * z).sum(axis=0) / (y ** 2).sum(axis=0)


def ieo(y, z):
    """All omega in [low, high) that minimize the average observed cost (1/N) sum_n z^n' x*(y^n).
    The cost only changes when omega passes a slope y2^n / y1^n, so it is enough to check every slope."""
    slopes = np.sort(y[:, 1] / y[:, 0])
    omegas = np.r_[0.0, slopes]
    costs = [np.where(y[:, 1] / y[:, 0] <= omega, z[:, 1], z[:, 0]).mean() for omega in omegas]
    k = int(np.argmin(costs))
    return omegas[k], omegas[k + 1] if k < N else np.inf


def regret(omega):
    """Ex-ante regret of the decision "b if y2 <= omega y1": the integral of |h_a(y) - h_b(y)| between the lines
    y2 = omega y1 and y2 = (2/3) y1, divided by the area of [0,3]^2."""
    y1 = np.linspace(0.0, Y_MAX, 4001)
    low, high = np.minimum(min(omega, OMEGA) * y1, Y_MAX), np.minimum(max(omega, OMEGA) * y1, Y_MAX)
    inner = B[1] / 2 * (high ** 2 - low ** 2) - B[0] * y1 * (high - low)
    return abs(simpson(inner, x=y1)) / Y_MAX ** 2


def correct_labels(y, eps, seed, left):
    """Costs when only `left` wrong labels remain: the noise of the other wrong points changes its sign."""
    points = np.random.default_rng(seed + 1).permutation(np.flatnonzero(wrong_label(y, y * B + eps)))
    eps = eps.copy()
    eps[points[:N_WRONG - left]] *= -1
    return y * B + eps


def simulate(data):
    out = np.zeros((len(LEFT), N_REP, 2))
    for r, (y, eps, seed) in enumerate(data):
        for j, left in enumerate(LEFT):
            z = correct_labels(y, eps, seed, left)
            b_a, b_b = pto(y, z)
            low, high = ieo(y, z)
            out[j, r] = regret(b_a / b_b), regret((low + high) / 2)      # IEO: midpoint of its solutions
    save_csv("ill15-ieo-accuracy", ["wrong_labels"], LEFT, ["PTO", "IEO"], out)


# ---------- figures ----------
LEGEND = dict(fontsize=7, handlelength=1.6, handletextpad=0.5, labelspacing=0.3, borderpad=0.4, frameon=True,
              framealpha=0.95)


def plot_ieo(y, eps):
    """(a) Decisions of IEO on the first data set."""
    z = y * B + eps
    low, high = ieo(y, z)
    print("first data set: PTO estimates B = diag(%.3f, %.3f)" % tuple(pto(y, z)))
    print("first data set: IEO gives %.3f <= omega < %.3f" % (low, high))

    fig, ax = plt.subplots(figsize=(3.1, 2.0))
    e0, e1 = -0.08, Y_MAX + 0.08         # the box of the figure is a little larger than [0,3]^2
    x = np.array([e0, e1])
    ax.fill_between(x, high * x, e1, color=BLUE, alpha=0.10, lw=0)
    ax.fill_between(x, e0, OMEGA * x, color=GREEN, alpha=0.10, lw=0)
    x = np.array([0, e1])
    ax.fill_between(x, OMEGA * x, low * x, color=RED, alpha=0.38, lw=0)      # wrong for all omega
    ax.fill_between(x, low * x, high * x, color=RED, alpha=0.14, lw=0)       # wrong for some omega
    ax.plot(x, OMEGA * x, color="k", lw=1.3)
    ax.plot(x, low * x, color=RED, lw=1.3, ls="--")
    ax.plot(x, high * x, color=RED, lw=1.3, ls="--")
    # data points
    wrong, b_cheaper = wrong_label(y, z), z[:, 1] < z[:, 0]
    for points, marker, color in ((~b_cheaper & ~wrong, "o", BLUE), (b_cheaper & ~wrong, "s", GREEN)):
        ax.plot(y[points, 0], y[points, 1], ls="none", marker=marker, ms=1.7, mfc=color, mec="k", mew=0.2, zorder=5)
    ax.plot(y[wrong, 0], y[wrong, 1], ls="none", marker="x", ms=3.0, mew=0.6, color="k", zorder=6)
    ax.set_xlim(e0, e1)
    ax.set_ylim(e0, e1)
    ax.set_aspect("equal")
    ax.set_xticks([0, 1, 2, 3])
    ax.set_yticks([0, 1, 2, 3])
    ax.set_xlabel("Covariate $y_1$")
    ax.set_ylabel("Covariate $y_2$")
    handles = [Line2D([], [], color="k", lw=1.3, label="True boundary"),
               Line2D([], [], color=RED, lw=1.3, ls="--", label="IEO boundaries"),
               Patch(facecolor=BLUE, alpha=0.10, lw=0, label="Pick $a$"),
               Patch(facecolor=GREEN, alpha=0.10, lw=0, label="Pick $b$"),
               Patch(facecolor=RED, alpha=0.38, lw=0, label=r"Wrong for all $\omega$"),
               Patch(facecolor=RED, alpha=0.14, lw=0, label=r"Wrong for some $\omega$"),
               Line2D([], [], ls="none", marker="o", ms=2.6, mfc=BLUE, mec="k", mew=0.3, label="Observed: $a$ cheaper"),
               Line2D([], [], ls="none", marker="s", ms=2.6, mfc=GREEN, mec="k", mew=0.3, label="Observed: $b$ cheaper"),
               Line2D([], [], ls="none", marker="x", ms=3.0, mew=0.6, color="k", label="Wrong label")]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.03, 0.5), **LEGEND)
    save_fig(fig, "ill15-ieo-accuracy_a_ieo")


def plot_regret():
    """(b) Regret against the number of wrong labels."""
    t = load_csv("ill15-ieo-accuracy")
    fig, ax = line_plot(LEFT, [(t["PTO"], "PTO", BLUE, "^", "-"), (t["IEO"], "IEO", RED, "o", "-")],
                        "Number of wrong labels", "Average ex-ante regret", legend=None)
    ax.set_xticks(sorted(LEFT))
    ax.set_yticks([0, 0.005, 0.01])
    ax.legend(loc="upper left", **LEGEND)
    save_fig(fig, "ill15-ieo-accuracy_b_regret")


if __name__ == "__main__":
    data = draw_data_sets()
    simulate(data)
    plot_ieo(*data[0][:2])
    plot_regret()
