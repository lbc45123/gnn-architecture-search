"""
Iter 4 — multi-horizon residualization.

Stacked levels of predictors. Each level's target is the *residual that
the level below couldn't predict*, evaluated at a longer horizon:

  level 0 predicts  e(t+1)
  level 1 predicts  residual_0(t+H1)   where H1 = 4
  level 2 predicts  residual_1(t+H2)   where H2 = 16

A residual is the difference between the actual signal at that horizon
and the lower level's prediction at that future moment, projected back
to time t with the lower-level predictor's frozen state. We approximate
this online by recording lower-level predictions in a ring buffer and
checking back when the horizon elapses.

This realizes the article's third consequence:
  "By relentlessly residualizing away what has been known, it naturally
   gives rise to higher levels of abstraction. The higher level it goes,
   the more sparse, weak and therefore, precious the signal could be."

Because the action-driven world has slow-mode dynamics on top of the
fast oscillation, level 1 should pick up the slow drift that level 0
under-captures, and level 2 should track the slow planner-induced mode
switching. The variance share at higher levels is small but the signal
is structured.
"""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(4)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class World:
    """Two-mode oscillator + a slow drift. Slow drift gives higher levels a niche."""

    def __init__(self):
        self.t = 0
        self.z = 0.0

    def step(self, a):
        a = float(np.clip(a, -1.0, 1.0))
        self.z = 0.9 * self.z + 0.5 * a
        w = sigmoid(self.z)
        slow = 0.8 * np.sin(2 * np.pi * self.t / 211)  # very slow, prominent
        e = w * np.sin(2 * np.pi * self.t / 17) + (1 - w) * np.sin(
            2 * np.pi * self.t / 53 + 0.7
        ) + slow
        e += 0.05 * rng.standard_normal()
        self.t += 1
        return e, w


class Predictor:
    """NLMS predictor: stable online linear regression on a fixed random feature map."""

    def __init__(self, in_dim, proj_dim=14, ridge=1e-2, lr=0.4):
        self.P_in = rng.standard_normal((proj_dim, in_dim)) / np.sqrt(in_dim)
        self.b_in = rng.standard_normal(proj_dim) * 0.1
        self.w = np.zeros(proj_dim + 1)
        self.lr = lr
        self.ridge = ridge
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
        # NLMS step: stable, no covariance windup.
        denom = float(phi @ phi) + self.ridge
        self.w = self.w + (self.lr / denom) * phi * pre_err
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

    def act(self, inp):
        phi = self.features(inp)
        mu = float(self.theta @ phi)
        sigma = float(np.exp(self.log_sigma))
        a_raw = mu + sigma * rng.standard_normal()
        self.last_phi = phi
        self.last_a_raw = a_raw
        self.last_mu = mu
        return float(np.clip(a_raw, -1.0, 1.0))

    def update(self, reward):
        self.baseline = 0.95 * self.baseline + 0.05 * reward
        adv = reward - self.baseline
        sigma = float(np.exp(self.log_sigma))
        g_theta = ((self.last_a_raw - self.last_mu) / (sigma ** 2)) * self.last_phi
        g_log_sigma = ((self.last_a_raw - self.last_mu) ** 2 / (sigma ** 2)) - 1.0
        self.theta += self.lr * adv * g_theta
        self.log_sigma += 0.2 * self.lr * adv * g_log_sigma
        self.log_sigma = float(np.clip(self.log_sigma, np.log(0.05), np.log(0.35)))


class Level:
    """A pool of predictors at one horizon, predicting *residuals* of the level below."""

    def __init__(self, name, horizon, in_dim, n_neurons=10, lr=0.4, proj_dim=14):
        self.name = name
        self.H = horizon
        self.neurons = [Predictor(in_dim=in_dim, proj_dim=proj_dim, lr=lr) for _ in range(n_neurons)]
        self.pending = []  # list of (target_time, prediction, gain_sum, weighted_sum)
        self.r2_ema = 0.0
        self.var_ema = 1.0
        self.mse_ema = 1.0

    def step(self, inp, t):
        gs = np.array([n.gain() for n in self.neurons])
        preds = np.array([n.predict(inp) for n in self.neurons])
        gsum = gs.sum() + 1e-6
        ens = float((gs * preds).sum() / gsum)
        self.pending.append((t + self.H, ens, gs, preds))
        return ens, preds, gs

    def settle(self, t, residual_signal_at_t):
        """If horizon-due predictions exist at time t, train against actual residual."""
        ready = []
        keep = []
        for tup in self.pending:
            if tup[0] == t:
                ready.append(tup)
            elif tup[0] < t:
                pass  # drop stale
            else:
                keep.append(tup)
        self.pending = keep
        for target_t, ens_pred, gs, preds in ready:
            target = residual_signal_at_t
            for n in self.neurons:
                n.update(target)
            err = target - ens_pred
            self.mse_ema = 0.99 * self.mse_ema + 0.01 * err * err
            self.var_ema = 0.99 * self.var_ema + 0.01 * target * target
            self.r2_ema = 1 - self.mse_ema / max(self.var_ema, 1e-6)


def run(T=10000):
    world = World()
    # L0 is deliberately denied long context — it cannot see the slow drift,
    # so the slow signal *must* leak into residual_0 and become L1's niche.
    N_pred, N_plan, K = 12, 4, 4  # L0 sees only 4 stim samples
    H1, H2 = 8, 40
    K_long = 32  # 32 samples × stride 8 = 256 steps of memory (> one slow period)

    in0 = (N_pred - 1) + N_plan + K + 1
    L0 = Level("L0", horizon=1, in_dim=in0, n_neurons=N_pred, lr=0.4)

    # L1 sees the long history and can resolve the slow drift L0 missed.
    # under-fitting lr keeps it from chasing noise.
    in1 = (8 - 1) + 1 + K_long
    L1 = Level("L1", horizon=H1, in_dim=in1, n_neurons=8, lr=0.05, proj_dim=10)

    # L2 sees the same long history at horizon 40 — captures whatever L1 missed.
    in2 = (6 - 1) + 1 + K_long
    L2 = Level("L2", horizon=H2, in_dim=in2, n_neurons=6, lr=0.02, proj_dim=8)

    planners = [Planner(in_dim=K + 1) for _ in range(N_plan)]

    actions = np.zeros(N_plan)
    stim_hist = np.zeros(K)
    stim_hist_long = np.zeros(K_long)  # subsampled-stride longer memory
    long_stride = 8
    long_phase = 0
    activations_L0 = np.zeros(N_pred)
    activations_L1 = np.zeros(8)
    activations_L2 = np.zeros(6)

    # ring buffers of past L0 ensemble pred and L1 ensemble pred and actual e
    e_buf = []
    L0_buf = []
    L1_buf = []
    res0_buf = []  # residual_0 at each time once known

    log = {
        "e": np.zeros(T), "L0": np.zeros(T), "L1": np.zeros(T), "L2": np.zeros(T),
        "L0_r2_ema": np.zeros(T), "L1_r2_ema": np.zeros(T), "L2_r2_ema": np.zeros(T),
        "L0_mse_ema": np.zeros(T), "L1_mse_ema": np.zeros(T), "L2_mse_ema": np.zeros(T),
        "actions": np.zeros((T, N_plan)),
    }

    for t in range(T):
        # --- planners
        plan_inp = np.concatenate([stim_hist, [actions.mean()]])
        new_actions = np.array([p.act(plan_inp) for p in planners])
        a_world = float(new_actions.mean())

        # --- L0 forward
        gs0 = np.array([n.gain() for n in L0.neurons])
        peer_w = gs0 * activations_L0
        new_acts0 = np.zeros(N_pred)
        for i, n in enumerate(L0.neurons):
            peers = np.delete(peer_w, i)
            inp = np.concatenate([peers, new_actions, stim_hist, [a_world]])
            new_acts0[i] = n.predict(inp)
        gsum0 = gs0.sum() + 1e-6
        L0_pred = float((gs0 * new_acts0).sum() / gsum0)
        L0.pending.append((t + 1, L0_pred, gs0, new_acts0))

        # --- L1 forward (predicts residual_0 at t + H1) — uses long lagged history
        gs1 = np.array([n.gain() for n in L1.neurons])
        peer_w1 = gs1 * activations_L1
        new_acts1 = np.zeros(len(L1.neurons))
        for i, n in enumerate(L1.neurons):
            peers = np.delete(peer_w1, i)
            inp = np.concatenate([peers, [L0_pred], stim_hist_long])
            new_acts1[i] = n.predict(inp)
        gsum1 = gs1.sum() + 1e-6
        L1_raw = float((gs1 * new_acts1).sum() / gsum1)
        # gate the level by its own out-of-sample R^2: a level that doesn't help, stays silent.
        L1_pred = max(L1.r2_ema, 0.0) * L1_raw
        L1.pending.append((t + H1, L1_raw, gs1, new_acts1))  # store raw for R^2 tracking

        # --- L2 forward (predicts residual_1 at t + H2)
        gs2 = np.array([n.gain() for n in L2.neurons])
        peer_w2 = gs2 * activations_L2
        new_acts2 = np.zeros(len(L2.neurons))
        for i, n in enumerate(L2.neurons):
            peers = np.delete(peer_w2, i)
            inp = np.concatenate([peers, [L1_pred], stim_hist_long])
            new_acts2[i] = n.predict(inp)
        gsum2 = gs2.sum() + 1e-6
        L2_raw = float((gs2 * new_acts2).sum() / gsum2)
        L2_pred = max(L2.r2_ema, 0.0) * L2_raw
        L2.pending.append((t + H2, L2_raw, gs2, new_acts2))  # store raw for R^2 tracking

        # --- world steps
        e_next, _ = world.step(a_world)
        e_buf.append(e_next)
        L0_buf.append(L0_pred)
        L1_buf.append(L1_pred)

        # --- L0 settles: target = e_next, was predicted at t (horizon=1)
        L0_ready = [tup for tup in L0.pending if tup[0] == t + 1]
        L0.pending = [tup for tup in L0.pending if tup[0] > t + 1]
        for _, ens_pred, _, _ in L0_ready:
            for n in L0.neurons:
                n.update(e_next)
            err = e_next - ens_pred
            L0.mse_ema = 0.99 * L0.mse_ema + 0.01 * err * err
            L0.var_ema = 0.99 * L0.var_ema + 0.01 * e_next * e_next
            L0.r2_ema = 1 - L0.mse_ema / max(L0.var_ema, 1e-6)
        # record residual_0 at this time once L0 has emitted prediction for it.
        # L0_buf[t] is the pred made at t-1 for time t — i.e., L0_buf was just appended for time t? careful.
        # We appended L0_pred which is the prediction for t+1. So L0_buf[len-1] is pred-for-(t+1).
        # The pred FOR time t was L0_buf[len-2] from the previous iteration. Use that:
        if len(L0_buf) >= 2:
            pred_for_t = L0_buf[-2]
            res0_at_t = e_next - pred_for_t
        else:
            res0_at_t = e_next
        res0_buf.append(res0_at_t)

        # --- L1 settles: target = residual_0 at time t (which is res0_at_t).
        # The L1 predictions due now are those scheduled with target_t == t.
        L1_ready = [tup for tup in L1.pending if tup[0] == t]
        L1.pending = [tup for tup in L1.pending if tup[0] > t]
        for _, ens_pred, _, _ in L1_ready:
            for n in L1.neurons:
                n.update(res0_at_t)
            err = res0_at_t - ens_pred
            L1.mse_ema = 0.99 * L1.mse_ema + 0.01 * err * err
            L1.var_ema = 0.99 * L1.var_ema + 0.01 * res0_at_t * res0_at_t
            L1.r2_ema = 1 - L1.mse_ema / max(L1.var_ema, 1e-6)

        # residual_1 at time t = res0_at_t - L1_pred_for_t (made H1 steps ago)
        # L1_buf[t - H1] was the pred for time t.
        if t - H1 >= 0:
            pred_for_t_L1 = L1_buf[t - H1]
            res1_at_t = res0_at_t - pred_for_t_L1
        else:
            res1_at_t = res0_at_t

        # --- L2 settles: target = res1_at_t for predictions due at t.
        L2_ready = [tup for tup in L2.pending if tup[0] == t]
        L2.pending = [tup for tup in L2.pending if tup[0] > t]
        for _, ens_pred, _, _ in L2_ready:
            for n in L2.neurons:
                n.update(res1_at_t)
            err = res1_at_t - ens_pred
            L2.mse_ema = 0.99 * L2.mse_ema + 0.01 * err * err
            L2.var_ema = 0.99 * L2.var_ema + 0.01 * res1_at_t * res1_at_t
            L2.r2_ema = 1 - L2.mse_ema / max(L2.var_ema, 1e-6)

        # --- planner reward: per-step *captured variance* at the foundation level.
        # captured_var_i = target^2 - pre_err^2 for predictor i.
        # if predictors do nothing (pred=0), captured = 0.
        # if predictors track perfectly (pre_err=0), captured = target^2 (max).
        # if predictors anti-track (sign flipped), captured goes negative — penalized.
        # we reward only L0: higher levels consume residuals downstream, and rewarding
        # them too creates a perverse incentive where planners can ratchet action variance
        # by saturating L0 (collapsing it) so L1/L2 keep producing reward.
        reward = float(np.mean([e_next ** 2 - n.last_pre_err ** 2 for n in L0.neurons]))
        for p in planners:
            p.update(float(reward))

        log["e"][t] = e_next
        log["L0"][t] = L0_pred
        log["L1"][t] = L1_pred
        log["L2"][t] = L2_pred
        log["L0_r2_ema"][t] = L0.r2_ema
        log["L1_r2_ema"][t] = L1.r2_ema
        log["L2_r2_ema"][t] = L2.r2_ema
        log["L0_mse_ema"][t] = L0.mse_ema
        log["L1_mse_ema"][t] = L1.mse_ema
        log["L2_mse_ema"][t] = L2.mse_ema
        log["actions"][t] = new_actions

        actions = new_actions
        activations_L0 = new_acts0
        activations_L1 = new_acts1
        activations_L2 = new_acts2
        stim_hist = np.roll(stim_hist, 1)
        stim_hist[0] = e_next
        # subsampled long history: every `long_stride` steps push e into the buffer.
        long_phase += 1
        if long_phase >= long_stride:
            long_phase = 0
            stim_hist_long = np.roll(stim_hist_long, 1)
            stim_hist_long[0] = e_next

    return log


def plot(log, path):
    T = log["e"].shape[0]
    fig, ax = plt.subplots(4, 1, figsize=(11, 12))
    show = slice(T - 800, T)
    ax[0].plot(log["e"][show], lw=1.0, label="e")
    ax[0].plot(log["L0"][show], lw=1.0, alpha=0.85, label="L0 pred (h=1)")
    ax[0].set_title(f"Iter 4 — multi-horizon residual stack")
    ax[0].legend()

    res0 = log["e"] - np.roll(log["L0"], 1)  # residual_0 at time t = e(t) - L0_pred for t
    ax[1].plot(res0[show], lw=1.0, label="residual_0(t)")
    ax[1].plot(np.roll(log["L1"], 4)[show], lw=1.0, alpha=0.85, label="L1 pred (h=4)")
    ax[1].set_title("Level 1 — predicting what L0 missed at horizon 4")
    ax[1].legend()

    ax[2].plot(log["L0_r2_ema"], lw=1.0, label="L0 R² EMA")
    ax[2].plot(log["L1_r2_ema"], lw=1.0, label="L1 R² EMA")
    ax[2].plot(log["L2_r2_ema"], lw=1.0, label="L2 R² EMA")
    ax[2].set_title("Per-level out-of-sample R² over time")
    ax[2].set_ylim(-0.2, 1.05)
    ax[2].legend()

    ax[3].plot(log["L0_mse_ema"], lw=1.0, label="L0 MSE EMA")
    ax[3].plot(log["L1_mse_ema"], lw=1.0, label="L1 MSE EMA (smaller / sparser)")
    ax[3].plot(log["L2_mse_ema"], lw=1.0, label="L2 MSE EMA (smallest)")
    ax[3].set_title("Per-level residual MSE — abstraction climbs as variance shrinks")
    ax[3].set_yscale("log")
    ax[3].legend()

    plt.tight_layout()
    plt.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    log = run()
    print(f"final L0 R² EMA = {log['L0_r2_ema'][-1]:.4f}, MSE = {log['L0_mse_ema'][-1]:.5f}")
    print(f"final L1 R² EMA = {log['L1_r2_ema'][-1]:.4f}, MSE = {log['L1_mse_ema'][-1]:.5f}")
    print(f"final L2 R² EMA = {log['L2_r2_ema'][-1]:.4f}, MSE = {log['L2_mse_ema'][-1]:.5f}")
    a = log["actions"]
    print(f"action stats (last 1k): mean={a[-1000:].mean():.3f} std={a[-1000:].std():.3f}")
    plot(log, "/home/user/gnn-architecture-search/neuromorphic/iter4_horizons.png")
