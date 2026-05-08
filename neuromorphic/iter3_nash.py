"""
Iter 3 — predictors vs planners, Nash competition over residual variance.

Environment: a two-mode oscillator world with state s in {0, 1} and an
action a in [-1, 1]. Action shifts the latent mode-mix:
    mode_weight(t) = sigmoid( z(t) )  where z(t+1) = 0.9*z(t) + a(t)
    e(t+1)         = w*sin(2pi t / 17) + (1-w)*sin(2pi t / 53 + 0.7)
                     + 0.1 * randn
The system is excitable: leaving a flat will drift to one mode and the
predictors saturate; varying a is needed to keep variance alive.

Two neuron populations share the pool:
  - PREDICTORS minimize one-step pre-update MSE against e(t+1).
    Their participation gain combines variance preservation (sigma) and
    out-of-sample R^2 (curiosity).
  - PLANNERS emit actions. Their reward is the *current* predictor
    residual variance: a planner that can drive the world into states
    where predictors are surprised is "winning". They learn a policy via
    REINFORCE-style score-function gradient on (predictor MSE - baseline).

This is the Nash dynamic from the article:
  - if predictors overfit to a flat regime, planners can score by
    eliciting variance from the other mode;
  - if planners go uniformly random, the predictors learn the noise
    statistics, residual variance saturates, planners stop scoring;
  - the equilibrium is structured exploration of mode-switching dynamics
    that is just-out-of-sample for the current predictors.
"""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(3)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class World:
    """Action-driven two-mode oscillator."""

    def __init__(self):
        self.t = 0
        self.z = 0.0  # latent mode bias

    def step(self, a):
        a = float(np.clip(a, -1.0, 1.0))
        self.z = 0.9 * self.z + 0.5 * a
        w = sigmoid(self.z)
        e = w * np.sin(2 * np.pi * self.t / 17) + (1 - w) * np.sin(
            2 * np.pi * self.t / 53 + 0.7
        )
        e += 0.1 * rng.standard_normal()
        self.t += 1
        return e, w


class Predictor:
    """RLS predictor; same as Iter 2 with curiosity+variance gain."""

    def __init__(self, in_dim, proj_dim=14, ridge=1e-2, forget=0.995):
        self.P_in = rng.standard_normal((proj_dim, in_dim)) / np.sqrt(in_dim)
        self.b_in = rng.standard_normal(proj_dim) * 0.1
        self.w = np.zeros(proj_dim + 1)
        self.A = np.eye(proj_dim + 1) / ridge
        self.forget = forget
        self.x = 0.0
        self.mu = 0.0
        self.var_x = 1e-3
        self.mse = 1.0
        self.var_e = 1.0
        self.last_phi = None
        self.last_pre_err = 0.0

    def features(self, inp):
        z = np.tanh(self.P_in @ inp + self.b_in)
        return np.concatenate([z, [1.0]])

    def predict(self, inp):
        phi = self.features(inp)
        self.x = float(self.w @ phi)
        self.last_phi = phi
        return self.x

    def update(self, target, alpha=0.02):
        phi = self.last_phi
        pre_err = target - self.w @ phi
        self.last_pre_err = float(pre_err)
        Aphi = self.A @ phi
        denom = self.forget + phi @ Aphi
        k = Aphi / denom
        self.w = self.w + k * pre_err
        self.A = (self.A - np.outer(k, Aphi)) / self.forget
        d = self.x - self.mu
        self.mu += alpha * d
        self.var_x = (1 - alpha) * self.var_x + alpha * d * d
        self.mse = (1 - alpha) * self.mse + alpha * pre_err * pre_err
        self.var_e = (1 - alpha) * self.var_e + alpha * target * target

    def gain(self, sf=0.05, ss=1.0):
        s = np.sqrt(max(self.var_x, 0.0))
        sfac = (s / (s + sf)) * np.tanh(s / ss)
        r2 = 1.0 - self.mse / max(self.var_e, 1e-6)
        return sfac * max(r2, 0.0)


class Planner:
    """
    Linear-Gaussian policy a ~ N(mu(s), sigma).
    Trained by REINFORCE: dlog pi / dtheta * (R - baseline).
    Reward = current predictor ensemble residual variance (mean MSE).
    """

    def __init__(self, in_dim, proj_dim=10, lr=5e-3):
        self.P_in = rng.standard_normal((proj_dim, in_dim)) / np.sqrt(in_dim)
        self.b_in = rng.standard_normal(proj_dim) * 0.1
        self.theta = rng.standard_normal(proj_dim + 1) * 0.05
        self.log_sigma = np.log(0.4)
        self.lr = lr
        self.last_phi = None
        self.last_a_raw = 0.0
        self.last_mu = 0.0
        self.baseline = 0.5

    def features(self, inp):
        z = np.tanh(self.P_in @ inp + self.b_in)
        return np.concatenate([z, [1.0]])

    def act(self, inp, explore=True):
        phi = self.features(inp)
        mu = float(self.theta @ phi)
        sigma = float(np.exp(self.log_sigma))
        a_raw = mu + (sigma * rng.standard_normal() if explore else 0.0)
        self.last_phi = phi
        self.last_a_raw = a_raw
        self.last_mu = mu
        return float(np.clip(a_raw, -1.0, 1.0))

    def update(self, reward):
        # baseline EMA
        self.baseline = 0.95 * self.baseline + 0.05 * reward
        advantage = reward - self.baseline
        sigma = float(np.exp(self.log_sigma))
        # d log pi / d theta = (a_raw - mu)/sigma^2 * phi
        grad_theta = ((self.last_a_raw - self.last_mu) / (sigma ** 2)) * self.last_phi
        # d log pi / d log_sigma = ((a-mu)^2/sigma^2 - 1)
        grad_log_sigma = ((self.last_a_raw - self.last_mu) ** 2 / (sigma ** 2)) - 1.0
        self.theta += self.lr * advantage * grad_theta
        self.log_sigma += 0.2 * self.lr * advantage * grad_log_sigma
        # keep sigma in a sane band so exploration never collapses to noise
        self.log_sigma = float(np.clip(self.log_sigma, np.log(0.05), np.log(0.8)))


def run(T=6000, N_pred=12, N_plan=4, K=4, holdout=400):
    world = World()
    in_dim_pred = (N_pred - 1) + N_plan + K + 1  # peer preds + planner actions + stim hist + last w
    in_dim_plan = K + 1  # stim hist + current latent (proxy through e)
    predictors = [Predictor(in_dim=in_dim_pred) for _ in range(N_pred)]
    planners = [Planner(in_dim=in_dim_plan) for _ in range(N_plan)]

    activations = np.zeros(N_pred)
    actions = np.zeros(N_plan)
    stim_hist = np.zeros(K)

    log = {
        "e": np.zeros(T),
        "ens_pred": np.zeros(T),
        "mode": np.zeros(T),
        "actions": np.zeros((T, N_plan)),
        "pred_mse_ema": np.zeros(T),
        "planner_baseline": np.zeros((T, N_plan)),
        "pred_gains": np.zeros((T, N_pred)),
    }

    for t in range(T):
        # --- planners act
        plan_inp = np.concatenate([stim_hist, [actions.mean()]])
        new_actions = np.array([p.act(plan_inp) for p in planners])
        a_world = float(new_actions.mean())  # aggregate action

        # --- predictors predict next stim
        gs = np.array([n.gain() for n in predictors])
        weighted = gs * activations
        new_acts = np.zeros(N_pred)
        for i, n in enumerate(predictors):
            peers = np.delete(weighted, i)
            inp = np.concatenate([peers, new_actions, stim_hist, [a_world]])
            new_acts[i] = n.predict(inp)
        gsum = gs.sum() + 1e-6
        ens = float((gs * new_acts).sum() / gsum)

        # --- world steps
        e_next, mode_w = world.step(a_world)

        # --- predictors update against actual e_next
        for n in predictors:
            n.update(e_next)
        # current residual variance proxy: mean squared pre-update error
        residual_var = float(np.mean([n.last_pre_err ** 2 for n in predictors]))

        # --- planners update with reward = residual_var (curiosity reward)
        for p in planners:
            p.update(residual_var)

        # --- log + roll
        log["e"][t] = e_next
        log["ens_pred"][t] = ens
        log["mode"][t] = mode_w
        log["actions"][t] = new_actions
        log["pred_mse_ema"][t] = np.mean([n.mse for n in predictors])
        log["planner_baseline"][t] = np.array([p.baseline for p in planners])
        log["pred_gains"][t] = gs

        activations = new_acts
        actions = new_actions
        stim_hist = np.roll(stim_hist, 1)
        stim_hist[0] = e_next

    tail = slice(T - holdout, T)
    e_t = log["e"][tail]
    ens = log["ens_pred"][tail]
    var_e = e_t.var()
    r2 = 1 - ((ens - e_t) ** 2).mean() / var_e
    return log, r2


def plot(log, r2, path):
    T = log["e"].shape[0]
    fig, ax = plt.subplots(4, 1, figsize=(11, 11))
    show = slice(T - 600, T)

    ax[0].plot(log["e"][show], lw=1.0, label="e(t)")
    ax[0].plot(log["ens_pred"][show], lw=1.0, alpha=0.85, label="ensemble pred")
    ax[0].set_title(f"Iter 3 — Nash predict/plan — held-out R² = {r2:.3f}")
    ax[0].legend()

    ax[1].plot(log["mode"][show], lw=1.0, label="environment mode_w")
    ax[1].plot(log["actions"][show].mean(1), lw=1.0, alpha=0.85, label="mean action")
    ax[1].set_title("Mode tilt vs aggregate action — planners actively perturb")
    ax[1].set_ylim(-1.05, 1.05)
    ax[1].legend()

    ax[2].plot(log["pred_mse_ema"], lw=1.0, label="predictor MSE EMA")
    ax[2].plot(log["planner_baseline"].mean(1), lw=1.0, alpha=0.85, label="planner baseline")
    ax[2].set_title("Curiosity reward — predictor residual variance the planners chase")
    ax[2].legend()

    for i in range(log["pred_gains"].shape[1]):
        ax[3].plot(log["pred_gains"][:, i], lw=0.5, alpha=0.7)
    ax[3].set_title("predictor participation gains")
    ax[3].set_ylim(-0.05, 1.05)

    plt.tight_layout()
    plt.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    log, r2 = run()
    print(f"held-out R^2 (ensemble) = {r2:.4f}")
    print(
        "final planner sigmas:",
        np.exp([0.0]),  # placeholder
    )
    print(f"final pred MSE EMA = {log['pred_mse_ema'][-1]:.4f}")
    print(f"final planner baseline (mean) = {log['planner_baseline'][-1].mean():.4f}")
    print(
        "action stats (last 1k): mean=%.3f std=%.3f"
        % (log["actions"][-1000:].mean(), log["actions"][-1000:].std())
    )
    print(
        "mode stats (last 1k): mean=%.3f std=%.3f"
        % (log["mode"][-1000:].mean(), log["mode"][-1000:].std())
    )
    plot(log, r2, "/home/user/gnn-architecture-search/neuromorphic/iter3_nash.png")
