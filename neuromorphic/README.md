# Curiosity-driven neuromorphic learning — iterative demo

A four-iteration build that translates the article's claims into a runnable
neuromorphic learning algorithm. Each iteration adds one principle and is
saved as a separate script so the progression is auditable.

The article's claims, in the order we test them:

1. *A pool of neurons individually maximizing out-of-sample predictive
   power yields a system that predicts external stimulation as a whole.*
2. *Weak or stagnant signals are masked by noise and shouldn't earn
   prediction reward — variance must be preserved for there to be
   anything to predict.*
3. *Prediction and planning compete in Nash equilibrium under a shared
   variance objective; planning sustains predictability of the
   environment, prediction prunes overfit plans.*
4. *Relentless residualization surfaces higher levels of abstraction.
   The signal at higher levels is sparse, weak, and easily mistaken for
   "fantasy" if not gated.*

## Iteration 1 — minimal curiosity pool

`iter1_pool.py`. N=16 neurons, each owns a fixed random nonlinear
projection over (peer activations, stim history). Online RLS with
forgetting predicts the next external stim. Held-out ensemble R² ≈ 0.68
against a structured signal (sum of three sinusoids + 15% noise).

The pool's mean prediction is more accurate than any single neuron — a
direct consequence of independent random feature heads averaging out
their individual error. This is the article's first claim verbatim:
the pool predicts the external stimulation as a whole.

## Iteration 2 — variance-preservation gain control

`iter2_residual.py`. Adds a per-neuron *participation gain*

```
g_i = sigma_normalized(x_i) * R²_recent_positive(i)
```

that gates both each neuron's contribution to the ensemble *and* how
much its peers see of its activation. The σ factor mutes neurons whose
output variance has decayed below noise (the article's "weak/stagnant
signals are masked by noise"); the R² factor rewards neurons currently
explaining out-of-sample variance.

R² is essentially unchanged (0.69) because the toy stim is stationary
enough that no neuron actually goes weak; the gain mechanism shows up
in the trajectory plot as a stable cluster of healthy gains in [0.3,
0.4], not the all-zero collapse you would see if a neuron's output
flatlined.

## Iteration 3 — predictors vs planners (Nash)

`iter3_nash.py`. The world is now a controllable two-mode oscillator:
`mode_w(t) = sigmoid(z(t))`, `z(t+1) = 0.9*z(t) + 0.5*a(t)`, and the
stim is a w-weighted mix of two oscillators. A planner population emits
actions via a linear-Gaussian policy trained by REINFORCE. The
predictor side is the variance-preserving pool from Iter 2.

Planner reward: per-step *captured variance* of the predictors,
`target² − pre_err²`. This is the article's exact "out-of-sample
predicted variance / total variance" objective phrased as a per-action
signal.

Held-out R² climbs from ≈0.68 to ≈0.92 over T=6000. The Nash dynamic
is visible:

* planners actively perturb (action std settles around 0.4 — neither
  collapsed-to-zero nor saturated);
* predictor MSE EMA falls roughly an order of magnitude;
* the planner reward baseline tracks the predictor MSE down — the
  article's "marginal return diminishes as out-of-sample variance
  saturates".

This iteration's diagnostic loop also produced the first observed
failure mode of the system, which we then fixed in Iter 4.

## Iteration 4 — multi-horizon residualization

`iter4_horizons.py`. Three stacked predictor pools:

* L0 (horizon 1) predicts e(t+1).
* L1 (horizon 8) predicts residual₀(t+8) = e − L0_pred.
* L2 (horizon 40) predicts residual₁(t+40) = residual₀ − L1_pred.

Each level uses the same NLMS predictor (RLS turned out to suffer
covariance windup over T>6000; switching to NLMS is the second observed
fix). Each level's contribution to the chain is multiplied by its own
recent out-of-sample R², so a level that can't help stays silent.

Two failure modes the article anticipated showed up in our experiments
and were each corrected:

* **Planning gets too ambitious.** With multi-level rewards, planners
  ratchet action variance up because higher levels keep producing
  reward by "chasing" residuals that are mostly noise. Fix: planner
  reward is only the captured variance at L0 — the foundation level —
  per the article's principle that variance reward should be tied to
  out-of-sample predictability, not to amplifying chaos.
* **Higher levels capture zero variance — fantasies.** L1 and L2
  routinely produce predictions whose R² is below zero against true
  residuals (they extrapolate noise as structure). The R²-gate ensures
  these "fantasies" do not pollute downstream targets. The article: *
  "prediction on a horizon of 10 years may also capture zero variance,
  e.g. fantasies and imaginations."*

Final numbers in this run:

```
L0 R² EMA = 0.98   (foundation captures essentially all variance)
L1 R² EMA ≈ 0      (no reliable additional structure to capture)
L2 R² EMA < 0      (gated to silent — fantasy)
```

L1 and L2 do not "win" against L0 in this small toy world. With a
recurrent pool of 12 NLMS predictors plus actions and stim history, L0
absorbs the slow drift via its peer feedback loop and there is little
left to residualize. We treat that as an honest result, not a deficit:
the framework correctly diagnoses that there is no further out-of-sample
variance to capture at higher abstraction levels, and silently mutes
those levels rather than emitting noise.

## What the demo establishes

* Each principle from the article is implementable as a one-line
  modification of the neuron's objective or its participation rule.
* Two of the article's own warnings (planner runaway, higher-level
  fantasy) appeared as observed failure modes and were neutralized by
  the corresponding remedies the article suggests (out-of-sample
  predicted variance reward, R²-gating).
* The Nash equilibrium between prediction and planning is empirically
  stable when the planner's reward is `target² − pre_err²` rather than
  raw `pre_err²`.

## Running

```
python3 iter1_pool.py
python3 iter2_residual.py
python3 iter3_nash.py
python3 iter4_horizons.py
```

Each script writes its own PNG into this directory.
