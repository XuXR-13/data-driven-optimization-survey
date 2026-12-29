# Illustration 10: Unobserved covariates
# Newsvendor of Illustration 7 without irreducible error, but the covariate y2 is not observed.
# Output: fig/ill10-unobserved-covariates_{a_expost,b_exante}.png, fig/ill10-unobserved-covariates.csv
import numpy as np

from common import (CR, GREEN, RED, cost, fit_ols, line_plot, load_csv, predict_ols, saa_order, sample_y, save_csv,
                    save_fig)

# ---------- setting ----------
# demand z = 20 + 6 y1 + beta2 y2 - 3 y3 (no noise), and y2 ~ Bernoulli(0.3) is ignored
P2 = 0.3
N = 200                                  # training observations
N_TEST = 100                             # new covariates
N_REP = 1000                             # pairs of training and testing sets
BETAS = np.linspace(0.0, 5.0, 21)        # beta2
SEED = 2047


def regrets(x, low, beta2):
    """Ex-post and ex-ante regret, averaged over the new covariates.
    Given (y1, y3), z = low with probability 0.7 and z = low + beta2 with probability 0.3."""
    high = low + beta2
    C = lambda x: (1 - P2) * cost(x, low) + P2 * cost(x, high)
    C_post = (1 - P2) * cost(low, low) + P2 * cost(high, high)   # the ex-post oracle orders z
    x_ante = high if 1 - P2 < CR else low                        # the ex-ante oracle orders the 3/4 quantile
    return np.mean(C(x) - C_post), np.mean(C(x) - C(x_ante))


def simulate():
    # the same draws for every beta2
    rng = np.random.default_rng(SEED)
    Y, Y_new = sample_y(rng, (N_REP, N)), sample_y(rng, (N_REP, N_TEST))

    out = np.zeros((len(BETAS), N_REP, 4))
    for j, beta2 in enumerate(BETAS):
        for r in range(N_REP):
            z = 20 + 6 * Y[r, :, 0] + beta2 * Y[r, :, 1] - 3 * Y[r, :, 2]
            X, X_new = Y[r][:, [0, 2]], Y_new[r][:, [0, 2]]      # only y1 and y3 are observed
            b = fit_ols(X, z)
            x_pto = predict_ols(b, X_new)
            x_eto = x_pto + saa_order(z - predict_ols(b, X))
            low = 20 + 6 * X_new[:, 0] - 3 * X_new[:, 1]
            out[j, r] = regrets(x_pto, low, beta2) + regrets(x_eto, low, beta2)
    save_csv("ill10-unobserved-covariates", ["beta2"], BETAS, ["expost_PTO", "exante_PTO", "expost_ETO", "exante_ETO"], out)


def plot():
    t = load_csv("ill10-unobserved-covariates")
    for key, suffix, ylabel in (("expost", "a_expost", "Average ex-post regret"),
                                ("exante", "b_exante", "Average ex-ante regret")):
        fig, ax = line_plot(t["beta2"], [(t[key + "_PTO"], "PTO", RED, "o", "-"), (t[key + "_ETO"], "ETO", GREEN, "o", "-")],
                            r"Effect of the ignored covariate $\beta_2$", ylabel)
        ax.set_xlim(-0.125, 5.125)
        save_fig(fig, "ill10-unobserved-covariates_" + suffix)


if __name__ == "__main__":
    simulate()
    plot()
