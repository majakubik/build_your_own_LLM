"""
Data-mixture scaling laws (Shukor et al., 2025) for the grid BPB table of scripts/evaluate_grid.py.

Fitting is done by ScaleFit (github.com/apple/ml-scalefit), the authors' package: multi-start
basin-hopping with L-BFGS-B on a Huber loss (delta = 1e-3), with JAX gradients. This module only
defines the two law formulas in ScaleFit's format and the project-specific steps around the fit:
loading the table, optimizing the mixture and (N, D, h) under a FLOP budget, leave-one-mixture-out,
extrapolation in N and D, and the bootstrap of the optimum.

    additive: L = E + 1 / sum_i C_i h_i^g_i + A / N^alpha + B / D^beta
    joint:    L = E + 1 / sum_i C_i h_i^g_i + A_h / N^alpha + B_h / D^beta
              with A_h = (sum_i CA_i h_i)^gA and B_h = (sum_i CB_i h_i)^gB

N and D enter in units of N_SCALE and D_SCALE, so all coefficients are of order one.
"""

import jax
jax.config.update("jax_enable_x64", True)  # fit in float64, must run before any JAX array exists

import jax.numpy as jnp
import numpy as np
import pandas as pd
from scalefit import ScalingLaw

# constants 
DOMAINS = {"web": "h_web", "math": "h_math", "code": "h_code"}
TARGETS = {"math": "finemath_bpb", "code": "codeparrot_bpb",
           "math_sft": "math_sft_bpb", "code_sft": "code_sft_bpb"}
FEATURES = ["N", "tokens_seen"] + list(DOMAINS.values())
N_SCALE = 1e8
D_SCALE = 1e8

# course baseline architecture and FLOP count
VOCAB_SIZE = 32768
SEQ_LEN = 1024
ASPECT_RATIO = 64

# implements the formulas given by the course
def model_size(depth):
    """Counted parameters N and training FLOPs per token F for a starter model of this depth."""
    d = ASPECT_RATIO * depth
    N = 12 * depth * d * d + VOCAB_SIZE * d
    F = 6 * N + 12 * depth * d * SEQ_LEN
    return N, F


# -----------------------------------------------------------------------------

# loads the evaluation data for the experiment grid into a pandas df
def load_grid(path):
    """The evaluate_grid.py CSV as a DataFrame, with the mixture index (0-9) from the run name."""
    df = pd.read_csv(path)
    df["mix_id"] = df["model_tag"].str.extract(r"_m(\d+)$", expand=False).astype(int)
    return df


# -----------------------------------------------------------------------------
# the two mixing laws, in ScaleFit's format (model_fn(params, inputs) and initialization bounds)

# p is the parameter dictionary, the function computes 1 / sum_i(C_i * h_i ^ g_i)
def _mix_term(p, x):
    return 1.0 / sum(p[f"C_{d}"] * x[col] ** p[f"g_{d}"] for d, col in DOMAINS.items())


def additive_law(p, x):
    # gets N, D for every data point and rescales them by 10^8, to speed up optimization
    N, D = x["N"] / N_SCALE, x["tokens_seen"] / D_SCALE
    return p["E"] + _mix_term(p, x) + p["A"] / N ** p["alpha"] + p["B"] / D ** p["beta"]


def joint_law(p, x):
    # gets N, D for every data point and rescales them by 10^8
    N, D = x["N"] / N_SCALE, x["tokens_seen"] / D_SCALE
    A = sum(p[f"CA_{d}"] * x[col] for d, col in DOMAINS.items()) ** p["gA"]
    B = sum(p[f"CB_{d}"] * x[col] for d, col in DOMAINS.items()) ** p["gB"]
    return p["E"] + _mix_term(p, x) + A / N ** p["alpha"] + B / D ** p["beta"]


# ranges the random starting points are drawn from
BOUNDS = {
    "additive": {
        # irreducible loss, Chinchilla size and data terms
        "E": (0.0, 2.0),
        "A": (0.0, 5.0), "alpha": (0.0, 1.5),
        "B": (0.0, 5.0), "beta": (0.0, 1.5),
        # mixture term: C_i * h_i^g_i
        "C_web": (0.0, 6.0), "C_math": (0.0, 6.0), "C_code": (0.0, 6.0),
        "g_web": (-2.0, 2.0), "g_math": (-2.0, 2.0), "g_code": (-2.0, 2.0)},
    
    "joint": {
        # irreducible loss and scaling exponents
        "E": (0.0, 2.0),
        "alpha": (0.0, 1.5),
        "beta": (0.0, 1.5),
        # mixture term: C_i * h_i^g_i (same as in the additive law)
        "C_web": (0.0, 6.0), "C_math": (0.0, 6.0), "C_code": (0.0, 6.0),
        "g_web": (-2.0, 2.0), "g_math": (-2.0, 2.0), "g_code": (-2.0, 2.0),
        # size coefficient A_h = (sum_i CA_i h_i)^gA
        "CA_web": (0.0, 2.0), "CA_math": (0.0, 2.0), "CA_code": (0.0, 2.0),
        "gA": (0.0, 2.0),
        # data coefficient B_h = (sum_i CB_i h_i)^gB
        "CB_web": (0.0, 2.0), "CB_math": (0.0, 2.0), "CB_code": (0.0, 2.0),
        "gB": (0.0, 2.0)}
}

# mapping of law name to a formula, so fit_law can pass the matching formula and bounds to ScaleFit
LAWS = {"additive": additive_law, "joint": joint_law}

# fit settings passed to ScaleFit's ScalingLaw
FIT_DEFAULTS = {
    "n_starts": 20,  # random starting points (ScaleFit default: 10)
    "optimizer_kwargs": {"niter": 50},  # basin-hopping steps per start (ScaleFit default: 10)
    "seed": 0,
    "resampling_method": "none"}  # fit on all data points, ScaleFit's default resamples them (bootstrap)


def fit_law(df, target, law, **scalefit_kwargs):
    """Fit one law ('additive' or 'joint') to one target (a key of TARGETS). Returns a fitted ScalingLaw."""
    kwargs = {**FIT_DEFAULTS, **scalefit_kwargs}
    model = ScalingLaw(model_fn=LAWS[law], bounds=BOUNDS[law], dtype=jnp.float64, **kwargs)
    return model.fit(df[FEATURES], df[TARGETS[target]])


def mre(model, df, target):
    """Mean relative error of a fitted law on these rows, in percent."""
    return 100 * model.score(df[FEATURES], df[TARGETS[target]])["mre"]


# -----------------------------------------------------------------------------

# mixture optimization on the simplex
def simplex_grid(step=0.01, min_weight=0.0):
    """All mixtures on a regular grid of the simplex, as a DataFrame with the three h columns."""
    n = int(round(1 / step))
    pts = np.array([(i, j, n - i - j) for i in range(n + 1) for j in range(n + 1 - i)], dtype=float) / n
    pts = pts[np.all(pts >= min_weight - 1e-12, axis=1)]
    return pd.DataFrame(pts, columns=list(DOMAINS.values()))


def best_mixture(model, N, D, mixtures):
    """Mixture with the lowest predicted loss at (N, D), and that loss."""
    X = mixtures.assign(N=float(N), tokens_seen=float(D))[FEATURES]
    pred = model.predict(X).to_numpy()
    i = int(np.nanargmin(pred))
    return mixtures.iloc[i].to_numpy(), float(pred[i])


# -----------------------------------------------------------------------------

# validation
def leave_one_mixture_out(df, target, law, N_target, D_target, mixtures, **scalefit_kwargs):
    """One fold per mixture: fit without it (all sizes and checkpoints), predict it.
    Returns a DataFrame with one row per fold."""
    rows = []
    for m in sorted(df["mix_id"].unique()):
        train, test = df[df["mix_id"] != m], df[df["mix_id"] == m]
        model = fit_law(train, target, law, **scalefit_kwargs)
        h_best, L_best = best_mixture(model, N_target, D_target, mixtures)
        rows.append({
            "held_out": m,
            "h_held_out": tuple(np.round(test[list(DOMAINS.values())].iloc[0].to_numpy(), 3).tolist()),
            "mre_held_out": mre(model, test, target),
            "mre_train": mre(model, train, target),
            "h_best": tuple(np.round(h_best, 3).tolist()),
            "L_best": L_best,
            **{f"param_{k}": v for k, v in model.optimal_params_.items()},
        })
    return pd.DataFrame(rows)


def extrapolate(df, target, law, fit_rows, **scalefit_kwargs):
    """Fit on the rows where fit_rows is True (e.g. early checkpoints or small models);
    MRE on those and on the held-out rest."""
    fit, held_out = df[fit_rows], df[~fit_rows]
    model = fit_law(fit, target, law, **scalefit_kwargs)
    return {"model": model, "mre_fit": mre(model, fit, target), "mre_held_out": mre(model, held_out, target)}

# -----------------------------------------------------------------------------

# optimization over model size, training tokens and mixture under a FLOP budget
def best_under_budget(model, budget, mixtures, depths=range(4, 26, 2), sft_tokens=0):
    """For every depth: the pretraining tokens D that the budget leaves, and the best mixture at that (N, D).
    The budget pays for pretraining and SFT, both at F(N) FLOPs per token: F * (D + sft_tokens) = budget.
    Returns one row per depth, the row with the lowest L is the optimum."""
    rows = []
    for depth in depths:
        N, F = model_size(depth)
        D = budget / F - sft_tokens
        if D <= 0:
            continue
        h, L = best_mixture(model, N, D, mixtures)
        rows.append({"depth": depth, "N": N, "D": D, "tokens per param": D / N, **dict(zip(DOMAINS.values(), h)), "L": L})
    return pd.DataFrame(rows)

class Weighted:
    """Weighted sum of fitted laws, e.g. 0.5 * math + 0.5 * code. It has predict, so it can be
    passed wherever a single fitted law is (best_mixture, best_under_budget)."""
    def __init__(self, parts):
        self.parts = parts

    def predict(self, X):
        return sum(w * model.predict(X) for model, w in self.parts)

# -----------------------------------------------------------------------------

# uncertainty of the budget optimum
def resample_runs(df, rng):
    """A bootstrap sample of the grid: within each depth, draw as many runs as it has, with
    replacement, and keep all checkpoints of each drawn run together."""
    parts = []
    for depth, runs in df.groupby("depth")["model_tag"].unique().items():
        for run in rng.choice(runs, size=len(runs), replace=True):
            parts.append(df[df["model_tag"] == run])
    return pd.concat(parts, ignore_index=True)


def predicted_loss(model, depth, D, h):
    """Predicted loss of one configuration: model depth, pretraining tokens D, mixture h = (web, math, code)."""
    N, _ = model_size(depth)
    X = pd.DataFrame([{"N": N, "tokens_seen": D, **dict(zip(DOMAINS.values(), h))}])[FEATURES]
    return float(model.predict(X).iloc[0])


def bootstrap_optimum(df, weights, law, budget, mixtures, sft_tokens, references, n_samples=30, seed=0):
    """Refit the laws on n_samples resampled grids and find the budget optimum each time.
    weights: {target: weight} of the objective, e.g. {"math": 0.5, "code": 0.5}.
    references: {name: (depth, D, h)} configurations whose predicted loss is compared with each optimum.
    Returns one row per sample: the optimum (depth, D, h_*, L) and, per reference, how much higher
    its predicted loss is than the optimum, in percent."""
    rng = np.random.default_rng(seed)
    rows = []
    for sample in range(n_samples):
        grid = resample_runs(df, rng)
        objective = Weighted([(fit_law(grid, target, law), w) for target, w in weights.items()])
        table = best_under_budget(objective, budget, mixtures, sft_tokens=sft_tokens)
        best = table.loc[table["L"].idxmin()]
        row = {"sample": sample, **best.to_dict()}
        for name, (depth, D, h) in references.items():
            row[f"{name} worse by (%)"] = 100 * (predicted_loss(objective, depth, D, h) / best["L"] - 1)
        rows.append(row)
        print(f"sample {sample + 1}/{n_samples}: depth {best['depth']:.0f}, "
              f"h = ({best['h_web']:.2f}, {best['h_math']:.2f}, {best['h_code']:.2f})", flush=True)
    return pd.DataFrame(rows)