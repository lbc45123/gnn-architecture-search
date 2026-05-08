"""
Iter 2 — variance-preservation gain control + curiosity gating.

Each neuron still predicts e(t+1), as in Iter 1. The new ingredient is
a *participation gain* g_i = sigma_normalized * R2_recent_positive that
gates how much each neuron contributes to the ensemble *and* how much
its peers see of its activation. This realizes two of the article's
claims:

  - "if the stimulation is weak, it is masked by the noise" — the gain's
    sigma factor mutes neurons whose output variance has decayed below
    a noise threshold.
  - "out-of-sample predictive power, predicted variance / total variance"
    — the gain's R^2 factor rewards neurons whose recent held-out
    predictions explain meaningful variance.

A side effect is implicit specialization: a neuron whose recent R^2
sags loses gain, peers stop relying on its output, and it gets a fresh
chance to find a niche.
"""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


rng = np.random.default_rng(2)


def make_stim(T):
    t = np.arange(T)
    e = (
        np.sin(2 * np.pi * t / 53)
        + 0.6 * np.sin(2 * np.pi * t / 17 + 0.7)
        + 0.4 * np.sin(2 * np.pi * t / 7 + 1.3)
    )
    e += 0.15 * rng.standard_normal(T)
    return e.astype(np.float64)


class CuriosityNeuron:
    def __init__(self, in_dim, proj_dim=12, ridge=1e-2, forget=0.995):
        self.P_in = rng.standard_normal((proj_dim, in_dim)) / np.sqrt(in_dim)
        self.b_in = rng.standard_normal(proj_dim) * 0.1
        self.w = np.zeros(proj_dim + 1)
        self.A = np.eye(proj_dim + 1) / ridge
        self.forget = forget
        self.x = 0.0
        # EMA stats for variance-preservation and curiosity gating
        self.mu_x = 0.0
        self.var_x = 1e-3
        self.mse = 1.0  # rolling prediction error variance
        self.var_e = 1.0  # rolling target variance

    def features(self, inp):
        z = np.tanh(self.P_in @ inp + self.b_in)
        return np.concatenate([z, [1.0]])

    def predict(self, inp):
        phi = self.features(inp)
        self.x = float(self.w @ phi)
        return self.x, phi

    def update(self, phi, target, alpha=0.02):
        # pre-update prediction error is the held-out residual (target wasn't seen yet)
        pre_err = target - self.w @ phi
        Aphi = self.A @ phi
        denom = self.forget + phi @ Aphi
        k = Aphi / denom
        self.w = self.w + k * pre_err
        self.A = (self.A - np.outer(k, Aphi)) / self.forget

        d = self.x - self.mu_x
        self.mu_x += alpha * d
        self.var_x = (1 - alpha) * self.var_x + alpha * d * d
        self.mse = (1 - alpha) * self.mse + alpha * pre_err * pre_err
        self.var_e = (1 - alpha) * self.var_e + alpha * target * target  # ~ E[e^2]; mean is small

    def gain(self, sigma_floor=0.05, sigma_sat=1.0):
        # variance-preservation factor: tiny var -> 0, healthy -> 1.
        s = np.sqrt(max(self.var_x, 0.0))
        s_factor = (s / (s + sigma_floor)) * np.tanh(s / sigma_sat)
        # curiosity factor: out-of-sample R^2 clipped to [0, 1].
        r2 = 1.0 - self.mse / max(self.var_e, 1e-6)
        r2_factor = max(r2, 0.0)
        return s_factor * r2_factor


def run(T=4000, N=16, K=4, holdout=200):
    e = make_stim(T)
    in_dim = (N - 1) + K
    pool = [CuriosityNeuron(in_dim=in_dim) for _ in range(N)]

    activations = np.zeros(N)
    stim_hist = np.zeros(K)
    preds = np.zeros((T, N))
    gains = np.zeros((T, N))
    ensemble_pred = np.zeros(T)

    for t in range(T - 1):
        gs = np.array([n.gain() for n in pool])
        gains[t] = gs
        weighted = gs * activations
        new_acts = np.zeros(N)
        phis = []
        for i, n in enumerate(pool):
            peers = np.delete(weighted, i)
            inp = np.concatenate([peers, stim_hist])
            xhat, phi = n.predict(inp)
            new_acts[i] = xhat
            phis.append(phi)
        preds[t] = new_acts
        gsum = gs.sum() + 1e-6
        ensemble_pred[t] = (gs * new_acts).sum() / gsum

        target = e[t + 1]
        for i, n in enumerate(pool):
            n.update(phis[i], target)

        activations = new_acts
        stim_hist = np.roll(stim_hist, 1)
        stim_hist[0] = e[t]

    tail = slice(T - holdout - 1, T - 1)
    e_t = e[1:][tail]
    var_e = e_t.var()
    r2_ens = 1 - ((ensemble_pred[tail] - e_t) ** 2).mean() / var_e
    r2_per = np.array([1 - ((preds[tail, i] - e_t) ** 2).mean() / var_e for i in range(N)])
    return dict(
        e=e, preds=preds, ensemble_pred=ensemble_pred, gains=gains,
        r2_ens=r2_ens, per_neuron_r2=r2_per,
    )


def plot(res, path):
    fig, ax = plt.subplots(3, 1, figsize=(10, 9))
    T = len(res["e"])
    show = slice(T - 400, T)
    ax[0].plot(res["e"][show], label="stim", lw=1.0)
    ax[0].plot(res["ensemble_pred"][show], label="ensemble", lw=1.0, alpha=0.85)
    ax[0].set_title(f"Iter 2 — held-out R^2 = {res['r2_ens']:.3f}")
    ax[0].legend()

    for i in range(res["gains"].shape[1]):
        ax[1].plot(res["gains"][:, i], lw=0.6, alpha=0.7)
    ax[1].set_title("per-neuron participation gain (var × R²)")
    ax[1].set_ylim(-0.05, 1.05)

    ax[2].bar(np.arange(len(res["per_neuron_r2"])), res["per_neuron_r2"])
    ax[2].axhline(res["r2_ens"], color="k", ls="--", label=f"ensemble = {res['r2_ens']:.3f}")
    ax[2].set_title("per-neuron held-out R²")
    ax[2].legend()
    plt.tight_layout()
    plt.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    res = run()
    print(f"ensemble held-out R^2 = {res['r2_ens']:.4f}")
    print(f"per-neuron R^2 sorted: {np.sort(res['per_neuron_r2'])[::-1]}")
    g = res["gains"][-1]
    print(f"final gains: min={g.min():.3f} mean={g.mean():.3f} max={g.max():.3f}")
    plot(res, "/home/user/gnn-architecture-search/neuromorphic/iter2_residual.png")
