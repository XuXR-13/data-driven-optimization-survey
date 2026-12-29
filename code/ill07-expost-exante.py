# Illustration 7: Ex-post or ex-ante?
# Contextual newsvendor. PTO and ETO are compared by the ex-post and the ex-ante regret.
# Output: fig/ill07-expost-exante_{a_expost,b_exante}.png, fig/ill07-expost-exante.csv
import numpy as np

from common import (GREEN, RED, exante_regret, expost_regret, fit_ols, h_linear, line_plot, load_csv, predict_ols,
                    saa_order, sample_y, save_csv, save_fig)

# ---------- setting ----------
# demand z = 20 + 6 y1 + 5 y2 - 3 y3 + delta * xi with xi ~ N(0, 1)
N = 200                                  # training observations
N_TEST = 100                             # new covariates
N_REP = 1000                             # pairs of training and testing sets
DELTAS = np.linspace(0.0, 4.0, 17)       # noise scale
SEED = 2027


def simulate():
    # the same draws for every delta
    rng = np.random.default_rng(SEED)
    Y, xi = sample_y(rng, (N_REP, N)), rng.standard_normal((N_REP, N))
    Y_new = sample_y(rng, (N_REP, N_TEST))

    out = np.zeros((len(DELTAS), N_REP, 4))
    for d, delta in enumerate(DELTAS):
        for r in range(N_REP):
            z = h_linear(Y[r]) + delta * xi[r]
            b = fit_ols(Y[r], z)
            residuals = z - predict_ols(b, Y[r])
            # orders at the new covariates
            x_pto = predict_ols(b, Y_new[r])                     # PTO orders the prediction
            x_eto = x_pto + saa_order(residuals)                 # ETO: prediction + residuals (R-ETO)
            # regrets under the true distribution N(h(y), delta^2)
            h = h_linear(Y_new[r])
            out[d, r] = (expost_regret(x_pto, h, delta), expost_regret(x_eto, h, delta),
                         exante_regret(x_pto, h, delta), exante_regret(x_eto, h, delta))
    save_csv("ill07-expost-exante", ["delta"], DELTAS, ["expost_PTO", "expost_ETO", "exante_PTO", "exante_ETO"], out)


def plot():
    t = load_csv("ill07-expost-exante")
    for key, suffix, ylabel in (("expost", "a_expost", "Average ex-post regret"),
                                ("exante", "b_exante", "Average ex-ante regret")):
        fig, ax = line_plot(t["delta"], [(t[key + "_PTO"], "PTO", RED, "o", "-"), (t[key + "_ETO"], "ETO", GREEN, "o", "-")],
                            r"Noise scale $\delta$", ylabel)
        ax.set_xlim(-0.1, 4.1)
        save_fig(fig, "ill07-expost-exante_" + suffix)


if __name__ == "__main__":
    simulate()
    plot()
