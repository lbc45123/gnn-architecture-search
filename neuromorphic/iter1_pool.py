"""
Iter 1 — minimal curiosity pool.

A pool of N neurons. Each neuron i has its own random read-in projection
P_i over [peer activations, last-K external-stim samples]. Using recursive
least squares with forgetting, it learns weights w_i that predict the
next external stimulus e(t+1). Its activation x_i(t) is that prediction.

We log: per-neuron one-step train MSE, the ensemble (mean) prediction's
*held-out* MSE on a moving window, and the running R^2.
"""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


rng = np.random.default_rng(0)

# --- environment: structured stim with multiple timescales + a little noise.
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
    """RLS predictor of e(t+1) from a fixed random projection of inputs."""

    def __init__(self, in_dim, proj_dim=12, ridge=1e-2, forget=0.995):
        self.P_in = rng.standard_normal((proj_dim, in_dim)) / np.sqrt(in_dim)
        self.b_in = rng.standard_normal(proj_dim) * 0.1
        self.w = np.zeros(proj_dim + 1)  # +1 bias
        self.A = np.eye(proj_dim + 1) / ridge  # inverse covariance
        self.forget = forget
        self.x = 0.0  # current activation = current prediction

    def features(self, inp):
        z = np.tanh(self.P_in @ inp + self.b_in)
        return np.concatenate([z, [1.0]])

    def predict(self, inp):
        phi = self.features(inp)
        self.x = float(self.w @ phi)
        return self.x, phi

    def update(self, phi, target):
        # RLS step with forgetting.
        Aphi = self.A @ phi
        denom = self.forget + phi @ Aphi
        k = Aphi / denom
        err = target - self.w @ phi
        self.w = self.w + k * err
        self.A = (self.A - np.outer(k, Aphi)) / self.forget
        return err


def run(T=4000, N=16, K=4, holdout=200):
    e = make_stim(T)
    in_dim = (N - 1) + K  # peer activations (excluding self) + last K stim samples
    pool = [CuriosityNeuron(in_dim=in_dim) for _ in range(N)]

    activations = np.zeros(N)
    stim_hist = np.zeros(K)
    preds = np.zeros((T, N))
    train_err = np.zeros((T, N))
    ensemble_pred = np.zeros(T)

    for t in range(T - 1):
        # build inputs for each neuron — each sees all peers + stim history.
        new_acts = np.zeros(N)
        phis = []
        for i, n in enumerate(pool):
            peers = np.delete(activations, i)
            inp = np.concatenate([peers, stim_hist])
            xhat, phi = n.predict(inp)
            new_acts[i] = xhat
            phis.append(phi)
        preds[t] = new_acts
        ensemble_pred[t] = new_acts.mean()

        target = e[t + 1]
        for i, n in enumerate(pool):
            train_err[t, i] = n.update(phis[i], target)

        activations = new_acts
        stim_hist = np.roll(stim_hist, 1)
        stim_hist[0] = e[t]

    # held-out R^2 on the last `holdout` steps after a warmup tail.
    tail = slice(T - holdout - 1, T - 1)
    e_target = e[1:][tail]
    ens_pred = ensemble_pred[tail]
    var_e = e_target.var()
    mse = ((ens_pred - e_target) ** 2).mean()
    r2_ens = 1 - mse / var_e

    per_neuron_r2 = []
    for i in range(N):
        mse_i = ((preds[tail, i] - e_target) ** 2).mean()
        per_neuron_r2.append(1 - mse_i / var_e)

    return {
        "e": e,
        "preds": preds,
        "ensemble_pred": ensemble_pred,
        "train_err": train_err,
        "r2_ens": r2_ens,
        "per_neuron_r2": np.array(per_neuron_r2),
    }


def plot(res, path):
    fig, ax = plt.subplots(3, 1, figsize=(10, 8))
    T = len(res["e"])
    show = slice(T - 400, T)
    ax[0].plot(res["e"][show], label="stim e(t)", lw=1.0)
    ax[0].plot(res["ensemble_pred"][show], label="ensemble pred", lw=1.0, alpha=0.8)
    ax[0].set_title(f"Iter 1 — held-out R^2 (ensemble) = {res['r2_ens']:.3f}")
    ax[0].legend(loc="upper right")

    rolling = np.sqrt((res["train_err"] ** 2).cumsum(axis=0) / (np.arange(T)[:, None] + 1))
    for i in range(res["preds"].shape[1]):
        ax[1].plot(rolling[:, i], lw=0.6, alpha=0.6)
    ax[1].set_title("per-neuron rolling RMS prediction error")
    ax[1].set_yscale("log")

    ax[2].bar(np.arange(len(res["per_neuron_r2"])), res["per_neuron_r2"])
    ax[2].axhline(res["r2_ens"], color="k", ls="--", label=f"ensemble = {res['r2_ens']:.3f}")
    ax[2].set_title("per-neuron held-out R^2")
    ax[2].set_xlabel("neuron")
    ax[2].legend()

    plt.tight_layout()
    plt.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    res = run()
    print(f"ensemble held-out R^2 = {res['r2_ens']:.4f}")
    print(f"per-neuron R^2 (sorted): {np.sort(res['per_neuron_r2'])[::-1]}")
    plot(res, "/home/user/gnn-architecture-search/neuromorphic/iter1_pool.png")
