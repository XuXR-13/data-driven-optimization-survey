# Illustration 6: Conservativeness against sampling uncertainty is a Sisyphean task
# Newsvendor with exponential demand and N = 2 observations. We add alpha * (sample mean) to the orders of
# parametric RO and of type-1 Wasserstein DRO.
# Output: fig/ill06-sisyphean_{a_ro,b_dro}.png, fig/ill06-sisyphean.csv
import numpy as np

from common import line_plot, load_csv, save_csv, save_fig

# ---------- setting ----------
P_C, P_S = 1.0, 20.0
N = 2                                    # observations in each data set
N_SETS = 1000                            # data sets for each theta
THETAS = [13, 15, 17, 19, 21, 23, 25, 27]        # true mean of the demand
RHO_RO = 0.05                            # RO: theta in [(1 - rho) theta_hat, (1 + rho) theta_hat]
RHO_DRO = 5.0                            # DRO: radius of the Wasserstein ball, support z >= 0
ALPHAS = np.arange(31) / 10              # 0, 0.1, ..., 3
SEED = 20261216


def C(x, theta):
    """Expected cost p_c x - p_s E[min(x, z)] for exponential demand with mean theta."""
    return P_C * x - P_S * theta * (1.0 - np.exp(-x / theta))


def regret(x, theta):
    return C(x, theta) - C(theta * np.log(P_S / P_C), theta)     # x_ante = theta log(p_s / p_c)


def simulate():
    rng = np.random.default_rng(SEED)
    out = []
    for theta in THETAS:
        z = rng.exponential(theta, (N_SETS, N))
        theta_hat, z_max = z.mean(axis=1), z.max(axis=1)
        # RO: the worst case is the lowest mean
        x_ro = (1.0 - RHO_RO) * theta_hat * np.log(P_S / P_C)
        # DRO with N = 2: order z_max if rho < theta_hat - (p_c / p_s) z_max, and 0 otherwise
        x_dro = np.where(RHO_DRO < theta_hat - P_C / P_S * z_max, z_max, 0.0)
        for alpha in ALPHAS:
            out.append(np.stack([regret(x + alpha * theta_hat, theta) for x in (x_ro, x_dro)], axis=1))
    save_csv("ill06-sisyphean", ["theta", "alpha"], [(theta, a) for theta in THETAS for a in ALPHAS], ["RO", "DRO"],
             np.array(out))


def plot():
    t = load_csv("ill06-sisyphean")
    colors = ("#c0392b", "#1e8449", "#1f4e79", "#b9770e", "#7d3c98", "#17a589", "#5f9fd4", "#5d6d7e")
    for model, suffix, legend, ylim in (("RO", "a_ro", "upper left", (25.921, 90.973)),
                                        ("DRO", "b_dro", "upper right", (33.382, 122.262))):
        lines = [(t[model][t["theta"] == theta], r"$\theta=%d$" % theta, color, "o", "-")
                 for theta, color in zip(THETAS, colors)]
        fig, ax = line_plot(ALPHAS, lines, r"$\alpha$", "Average regret")
        ax.legend(loc=legend, ncol=2, fontsize=7, handlelength=1.6, frameon=True, framealpha=0.95,
                  labelspacing=0.3, borderpad=0.3, columnspacing=1.2)
        ax.set_xlim(-0.08, 3.08)
        ax.set_ylim(*ylim)
        if model == "RO":
            ax.set_yticks([30, 50, 70])
        save_fig(fig, "ill06-sisyphean_" + suffix)


if __name__ == "__main__":
    simulate()
    plot()
