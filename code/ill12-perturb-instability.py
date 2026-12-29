# Illustration 12: Instability to perturbations
# Linear problem min_x x'z over a pentagon X. The vertex x* = (0, 0) is optimal if and only if 0 <= theta(z) <= 30 degrees.
# We compare theta of the true cost with theta of the PTO prediction.
# Output: fig/ill12-perturb-instability_{a_setup,b_theta}.png, fig/ill12-perturb-instability.csv
import numpy as np

from common import BLUE, RED, plt, save_fig, save_table

# ---------- setting ----------
N = 200                                  # training observations
M = 1000                                 # training sets
SIGMA = 1.5                              # sd of the noise
Y = np.linspace(0.25, 0.75, N)           # covariates, the same in every training set
SEED = 20261218


def unit(degrees):
    return np.array([np.cos(np.radians(degrees)), np.sin(np.radians(degrees))])


# true model z = beta0 + beta y + noise
BETA0 = 2 * unit(20)                     # (1.88, 0.68)
BETA = 2 * unit(70) - 2 * unit(20)       # (-1.20, 1.20)
# pentagon X: the two edges at x* = (0, 0) have directions 330 and 120 degrees
VERTICES = np.array([[0.0, 0.0], 3 * unit(330), [4.2, 0.6], [2.8, 3.0], 2 * unit(120)])


def theta(z):
    """x* is optimal if and only if the angle of z is between 30 and 60 degrees. theta is this angle minus 30."""
    angle = np.degrees(np.arctan2(z[..., 1], z[..., 0]))
    return (angle - 30.0 + 180.0) % 360.0 - 180.0


def simulate():
    """True costs (N, 2) and PTO predictions (M, N, 2) at the training covariates."""
    rng = np.random.default_rng(SEED)
    X = np.column_stack([np.ones(N), Y])
    z_true = BETA0 + np.outer(Y, BETA)
    z_hat = np.empty((M, N, 2))
    for m in range(M):
        z = z_true + SIGMA * rng.standard_normal((N, 2))
        z_hat[m] = X @ np.linalg.lstsq(X, z, rcond=None)[0]      # OLS
    # wrong decision: the prediction leads to another vertex than x*
    wrong = np.argmin(z_hat @ VERTICES.T, axis=-1) != 0
    print("share of wrong decisions: %.2f%%" % (100 * wrong.mean()))
    save_table("ill12-perturb-instability", ["N", "M", "sigma", "share_wrong_decisions"], [[N, M, SIGMA, wrong.mean()]])
    return z_true, z_hat


def plot_setup():
    fig, ax = plt.subplots(figsize=(3.1, 2.0))
    ax.fill(*(0.6 * VERTICES).T, facecolor="none", edgecolor="k", lw=1.0)
    ax.plot(0, 0, "ko", ms=2.5)
    ax.text(0.15, 0.12, r"$x^*$")
    ax.text(1.2, 0.6, r"$\mathcal{X}$", fontsize=11)
    # region where x* is optimal, drawn for -z
    for angle, label, side in ((210, r"$\theta=0^\circ$", -90), (240, r"$\theta=30^\circ$", 90)):
        end = 2.5 * unit(angle)
        ax.plot([0, end[0]], [0, end[1]], color="0.5", ls="--", lw=0.9)
        ax.text(*(end + 0.4 * unit(angle + side)), label, color="0.35", ha="center", va="center", fontsize=7.5)
    ax.set_aspect("equal")
    ax.set_xlim(-3.86, 3.58)
    ax.set_ylim(-2.75, 2.05)
    ax.axis("off")
    save_fig(fig, "ill12-perturb-instability_a_setup", pad=0.1)


def plot_theta(theta_true, theta_hat):
    fig, ax = plt.subplots(figsize=(3.1, 2.0))
    bins = np.arange(-20.0, 51.0, 2.0)
    ax.hist(theta_hat, bins=bins, density=True, histtype="stepfilled", color=BLUE, alpha=0.2)
    ax.hist(theta_hat, bins=bins, density=True, histtype="step", color=BLUE, lw=1.5, label=r"PTO $\hat{\theta}$")
    ax.hist(theta_true, bins=bins, density=True, histtype="step", color=RED, lw=1.5, label=r"true $\theta$")
    for x in (0, 30):
        ax.axvline(x, color="0.5", ls="--", lw=1.0)
    ax.set_xlim(-20, 50)
    ax.set_xticks([-10, 0, 10, 20, 30, 40])
    ax.set_ylim(0, 0.059)
    ax.set_xlabel(r"$\theta$ (degrees)")
    ax.set_ylabel("PDF")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=7, handlelength=1.6, frameon=True, framealpha=0.95)
    save_fig(fig, "ill12-perturb-instability_b_theta")


if __name__ == "__main__":
    z_true, z_hat = simulate()
    plot_setup()
    plot_theta(theta(z_true), theta(z_hat).ravel())
