"""
Reproducible Monte Carlo study for the weight-trimmed inverse-probability-
weighted (TIPW) local-linear estimator with functional covariates and MAR
responses.

Two scenarios are reported.

A. Controlled propensity-noise stress test: the true propensity is perturbed by
   independent N(0, 0.03^2) noise and clipped. This deliberately creates
   occasional unstable inverse weights and isolates the finite-sample role of
   trimming.

B. Independent auxiliary propensity fit: for every analysis sample, an
   independent auxiliary sample of the same size is generated. The correctly
   specified two-parameter scaled-logistic propensity model is fitted on that
   auxiliary sample and evaluated on the analysis curves. This mirrors the
   independence device used in the asymptotic theory.

Outputs
-------
  table_data.txt
  table_body.tex
  table_tail_body.tex
  table_aux_body.tex
  table_biasvar_body.tex
  figures/fig_rmse.pdf
  figures/fig_box.pdf
  figures/fig_aux_rmse.pdf
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from synthetic_design import (
    EVAL, EVAL_M, distance_bank, expit, kernel, make_curves, m_operator,
    pi_from_z, pi_operator, score_z,
)

# SciPy is not required. The two-parameter scaled-logistic MLE below is fitted
# with a damped Newton-Raphson routine implemented directly in NumPy so that the
# whole study reproduces with NumPy and Matplotlib only.
def _scaled_logistic_nll(theta, z, d):
    p = np.clip(0.01 + 0.94 * expit(theta[0] + theta[1] * z), 1e-10, 1.0 - 1e-10)
    return -float(np.sum(d * np.log(p) + (1.0 - d) * np.log(1.0 - p)))


def _fit_scaled_logistic(z, d, start, n_iter=200, ridge=1e-8):
    """Damped Newton-Raphson for pi(z) = 0.01 + 0.94 * expit(a + b z)."""
    theta = np.asarray(start, dtype=float)
    lo = np.array([-20.0, -30.0])
    hi = np.array([20.0, 30.0])
    Z = np.column_stack([np.ones_like(z), z])
    f = _scaled_logistic_nll(theta, z, d)
    for _ in range(n_iter):
        eta = theta[0] + theta[1] * z
        q = expit(eta)
        p = np.clip(0.01 + 0.94 * q, 1e-10, 1.0 - 1e-10)
        dq = q * (1.0 - q)                 # d q / d eta
        dp = 0.94 * dq                     # d p / d eta
        resid = (d / p - (1.0 - d) / (1.0 - p))
        grad = -(Z * (resid * dp)[:, None]).sum(axis=0)
        wobs = (d / p ** 2 + (1.0 - d) / (1.0 - p) ** 2) * dp ** 2
        H = Z.T @ (Z * wobs[:, None]) + ridge * np.eye(2)
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            break
        moved = False
        for scale in (1.0, 0.5, 0.25, 0.1, 0.02):
            cand = np.clip(theta - scale * step, lo, hi)
            fc = _scaled_logistic_nll(cand, z, d)
            if np.isfinite(fc) and fc <= f:
                if np.max(np.abs(cand - theta)) < 1e-10:
                    theta, f, moved = cand, fc, False
                    break
                theta, f, moved = cand, fc, True
                break
        if not moved:
            break
    return theta, f


OUT = Path(".")
FIG = OUT / "figures"
FIG.mkdir(exist_ok=True)

SEED_STRESS = 20260727
SEED_AUX = 20260812
rng_stress = np.random.default_rng(SEED_STRESS)
rng_aux = np.random.default_rng(SEED_AUX)

def fit_auxiliary_propensity(n, rng):
    """Fit the correctly specified scaled-logistic propensity on an independent sample."""
    X_aux = make_curves(n, rng)
    z_aux = score_z(X_aux)
    p_aux = pi_from_z(z_aux)
    d_aux = (rng.uniform(size=n) < p_aux).astype(float)

    best_theta, best_f = None, np.inf
    for start in ([0.0, -5.0], [0.5, -9.0], [0.0, 0.0]):
        th, f = _fit_scaled_logistic(z_aux, d_aux, start)
        if np.isfinite(f) and f < best_f and np.all(np.isfinite(th)):
            best_theta, best_f = th, f
    if best_theta is None:
        best_theta = np.array([0.45, -9.0])
    return best_theta


def evaluate_one_sample(X, Y, Delta, pihat, n, kfrac, return_preds=False):
    """Evaluate all four estimators at the fixed bank, vectorized over targets."""
    Mn = 2.0 * n ** 0.25
    D = distance_bank(X, EVAL)                       # n x Q
    h = np.quantile(D, kfrac, axis=0)               # Q
    radius = np.divide(D, h[None, :], out=np.zeros_like(D), where=h[None, :] > 0)
    Kmat = np.where(h[None, :] > 0, kernel(radius), 0.0)
    U = D

    weights = [
        np.ones(n),
        Delta,
        Delta / pihat,
        Delta * np.minimum(1.0 / pihat, Mn),
    ]
    preds = np.full((4, EVAL.shape[0]), np.nan)
    for j, w in enumerate(weights):
        ww = w[:, None] * Kmat
        S0 = np.sum(ww, axis=0)
        S1 = np.sum(ww * U, axis=0)
        S2 = np.sum(ww * U ** 2, axis=0)
        T0 = np.sum(ww * Y[:, None], axis=0)
        T1 = np.sum(ww * U * Y[:, None], axis=0)
        denom = S0 * S2 - S1 ** 2
        ok = (np.sum(ww > 0.0, axis=0) >= 3) & (np.abs(denom) >= 1e-12)
        preds[j, ok] = (S2[ok] * T0[ok] - S1[ok] * T1[ok]) / denom[ok]

    valid = np.all(np.isfinite(preds), axis=0)
    if not np.any(valid):
        rise = np.full(4, np.nan)
    else:
        rise = np.sqrt(np.mean((preds[:, valid] - EVAL_M[None, valid]) ** 2, axis=1))
    return rise, (preds if return_preds else None), int(np.count_nonzero(valid))

def one_rep_stress(n, kfrac, rng, return_preds=False):
    X = make_curves(n, rng)
    Y = m_operator(X) + rng.normal(0.0, 0.7, size=n)
    pi = pi_operator(X)
    Delta = (rng.uniform(size=n) < pi).astype(float)
    pihat = np.clip(pi + rng.normal(0.0, 0.03, size=n), 0.005, 0.995)
    out = evaluate_one_sample(X, Y, Delta, pihat, n, kfrac, return_preds)
    return out, 1.0 - Delta.mean()


def one_rep_aux(n, kfrac, rng):
    # Independent auxiliary fit first.
    theta = fit_auxiliary_propensity(n, rng)

    # Analysis sample, independent of the auxiliary fit.
    X = make_curves(n, rng)
    Y = m_operator(X) + rng.normal(0.0, 0.7, size=n)
    pi = pi_operator(X)
    Delta = (rng.uniform(size=n) < pi).astype(float)
    z = score_z(X)
    pihat = np.clip(0.01 + 0.94 * expit(theta[0] + theta[1] * z), 0.005, 0.995)
    rise, _, valid = evaluate_one_sample(X, Y, Delta, pihat, n, kfrac, return_preds=False)
    return rise, 1.0 - Delta.mean(), theta, valid


# ----------------------------------------------------------------------
# Run experiments
# ----------------------------------------------------------------------
R = 800
ns = [100, 200, 400, 800]
labels = ["cd", "cc", "ipw", "tipw"]
results = {n: {k: [] for k in labels} | {"miss": []} for n in ns}
aux_results = {n: {k: [] for k in labels} | {"miss": [], "theta0": [], "theta1": []} for n in ns}

# Prediction arrays for an integrated squared bias / variance decomposition at n=800.
pred_800 = []

replications = []
for n in ns:
    kfrac = 0.9 * n ** (-1.0 / 5.0)
    for rep in range(R):
        (rise, preds, valid), miss = one_rep_stress(n, kfrac, rng_stress, return_preds=n == 800)
        if n == 800:
            pred_800.append(preds)
        for key, val in zip(labels, rise):
            results[n][key].append(float(val))
        results[n]["miss"].append(float(miss))
        replications.append(("A", n, rep + 1, *rise, miss, valid))

for n in ns:
    kfrac = 0.9 * n ** (-1.0 / 5.0)
    for rep in range(R):
        rise, miss, theta, valid = one_rep_aux(n, kfrac, rng_aux)
        for key, val in zip(labels, rise):
            aux_results[n][key].append(float(val))
        aux_results[n]["miss"].append(float(miss))
        aux_results[n]["theta0"].append(float(theta[0]))
        aux_results[n]["theta1"].append(float(theta[1]))
        replications.append(("B", n, rep + 1, *rise, miss, valid))


def clean(errs):
    a = np.asarray(errs, dtype=float)
    return a[np.isfinite(a)]


def mean_rise(errs):
    return float(np.mean(clean(errs)))


def sdev(errs):
    return float(np.std(clean(errs), ddof=0))


def tail95(errs):
    return float(np.percentile(clean(errs), 95))


# ----------------------------------------------------------------------
# Tables: Scenario A
# ----------------------------------------------------------------------
lines = ["Scenario A: controlled propensity-noise stress test",
         "n miss CompleteRISE CCRISE IPWRISE TIPWRISE IPW_SD TIPW_SD IPW_P95 TIPW_P95"]
main_rows, tail_rows = [], []
for n in ns:
    miss = np.mean(results[n]["miss"])
    vals = [mean_rise(results[n][k]) for k in labels]
    sd_i, sd_t = sdev(results[n]["ipw"]), sdev(results[n]["tipw"])
    p_i, p_t = tail95(results[n]["ipw"]), tail95(results[n]["tipw"])
    lines.append(f"{n} {miss:.4f} {vals[0]:.4f} {vals[1]:.4f} {vals[2]:.4f} {vals[3]:.4f} "
                 f"{sd_i:.4f} {sd_t:.4f} {p_i:.4f} {p_t:.4f}")
    main_rows.append((n, miss, *vals))
    tail_rows.append((n, sd_i, sd_t, p_i, p_t))

with open("table_body.tex", "w") as f:
    f.write((" " + r"\\" + "\n").join(
        f"{n} & {miss:.4f} & {cd:.4f} & {cc:.4f} & {ipw:.4f} & {tipw:.4f}"
        for n, miss, cd, cc, ipw, tipw in main_rows))

with open("table_tail_body.tex", "w") as f:
    f.write((" " + r"\\" + "\n").join(
        f"{n} & {sd_i:.4f} & {sd_t:.4f} & {p_i:.4f} & {p_t:.4f}"
        for n, sd_i, sd_t, p_i, p_t in tail_rows))


# ----------------------------------------------------------------------
# Tables: Scenario B (independent auxiliary propensity fit)
# ----------------------------------------------------------------------
aux_rows = []
lines += ["", "Scenario B: independent auxiliary scaled-logistic propensity fit",
          "n miss CompleteRISE CCRISE IPWRISE TIPWRISE IPW_SD TIPW_SD IPW_P95 TIPW_P95 theta0_mean theta1_mean"]
for n in ns:
    miss = np.mean(aux_results[n]["miss"])
    cdv, ccv = mean_rise(aux_results[n]["cd"]), mean_rise(aux_results[n]["cc"])
    ipw, tipw = mean_rise(aux_results[n]["ipw"]), mean_rise(aux_results[n]["tipw"])
    sd_i, sd_t = sdev(aux_results[n]["ipw"]), sdev(aux_results[n]["tipw"])
    p_i, p_t = tail95(aux_results[n]["ipw"]), tail95(aux_results[n]["tipw"])
    th0 = np.mean(aux_results[n]["theta0"])
    th1 = np.mean(aux_results[n]["theta1"])
    lines.append(f"{n} {miss:.4f} {cdv:.4f} {ccv:.4f} {ipw:.4f} {tipw:.4f} {sd_i:.4f} {sd_t:.4f} "
                 f"{p_i:.4f} {p_t:.4f} {th0:.4f} {th1:.4f}")
    aux_rows.append((n, miss, cdv, ccv, ipw, tipw, sd_i, sd_t, p_i, p_t))

with open("table_aux_body.tex", "w") as f:
    f.write((" " + r"\\" + "\n").join(
        f"{n} & {miss:.4f} & {cdv:.4f} & {ccv:.4f} & {ipw:.4f} & {tipw:.4f} & "
        f"{sd_i:.4f} & {sd_t:.4f} & {p_i:.4f} & {p_t:.4f}"
        for n, miss, cdv, ccv, ipw, tipw, sd_i, sd_t, p_i, p_t in aux_rows))


# ----------------------------------------------------------------------
# Integrated squared bias / variance decomposition, Scenario A, n=800
# ----------------------------------------------------------------------
pred_arr = np.asarray(pred_800, dtype=float)  # R x 4 x Q
biasvar_rows = []
lines += ["", "Scenario A n=800: integrated squared-error decomposition",
          "method ISB IVar IMSE"]
for j, name in enumerate(["Complete-data", "Complete-case", "IPW", "TIPW"]):
    P = pred_arr[:, j, :]
    mean_pred = np.nanmean(P, axis=0)
    isb = float(np.nanmean((mean_pred - EVAL_M) ** 2))
    ivar = float(np.nanmean(np.nanvar(P, axis=0, ddof=0)))
    imse = isb + ivar
    biasvar_rows.append((name, isb, ivar, imse))
    lines.append(f"{name} {isb:.6f} {ivar:.6f} {imse:.6f}")

with open("table_biasvar_body.tex", "w") as f:
    f.write((" " + r"\\" + "\n").join(
        f"{name} & {isb:.4f} & {ivar:.4f} & {imse:.4f}"
        for name, isb, ivar, imse in biasvar_rows))

with open("table_data.txt", "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))


# ----------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------
cd = [mean_rise(results[n]["cd"]) for n in ns]
cc = [mean_rise(results[n]["cc"]) for n in ns]
ipw = [mean_rise(results[n]["ipw"]) for n in ns]
tipw = [mean_rise(results[n]["tipw"]) for n in ns]

plt.figure(figsize=(6.2, 4.2))
plt.plot(ns, cd, "o-", color="black", label="Complete-data", lw=1.6, ms=5)
plt.plot(ns, cc, "s--", color="#B8860B", label="Complete-case", lw=1.6, ms=5)
plt.plot(ns, ipw, "^-", color="#2E8B57", label="IPW", lw=1.6, ms=5)
plt.plot(ns, tipw, "D-", color="#1F6FB2", label="TIPW (trimmed)", lw=1.6, ms=5)
plt.xlabel("Sample size $n$")
plt.ylabel("Mean RISE")
plt.title("Scenario A: mean RISE under low-positivity MAR")
plt.legend(frameon=True)
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(FIG / "fig_rmse.pdf")
plt.close()

nbig = ns[-1]
data = [np.asarray(results[nbig]["ipw"]), np.asarray(results[nbig]["tipw"])]
plt.figure(figsize=(6.2, 4.4))
bp = plt.boxplot(data, tick_labels=["IPW", "TIPW (trimmed)"], patch_artist=True,
                 showfliers=True, widths=0.55,
                 flierprops=dict(marker="o", markersize=3, markerfacecolor="0.4", alpha=0.4))
for patch, c in zip(bp["boxes"], ["#2E8B57", "#5B9BD5"]):
    patch.set_facecolor(c); patch.set_alpha(0.85)
for med in bp["medians"]:
    med.set_color("black")
plt.ylabel("Root integrated squared error (RISE)")
plt.title(f"Scenario A: error distributions at $n={nbig}$")
plt.grid(alpha=0.25, axis="y")
plt.tight_layout()
plt.savefig(FIG / "fig_box.pdf")
plt.close()

aux_ipw = [mean_rise(aux_results[n]["ipw"]) for n in ns]
aux_tipw = [mean_rise(aux_results[n]["tipw"]) for n in ns]
plt.figure(figsize=(6.2, 4.2))
plt.plot(ns, aux_ipw, "^-", label="IPW", lw=1.6, ms=5)
plt.plot(ns, aux_tipw, "D-", label="TIPW (trimmed)", lw=1.6, ms=5)
plt.xlabel("Sample size $n$")
plt.ylabel("Mean RISE")
plt.title("Scenario B: independent auxiliary propensity fit")
plt.legend(frameon=True)
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(FIG / "fig_aux_rmse.pdf")
plt.close()

print("Tables and figures written.")

# Reviewer-response additions: replication-level results and paired uncertainty.
import csv
with open('simulation_replication_results.csv','w',newline='') as f:
    writer = csv.writer(f)
    writer.writerow(["scenario", "n", "replication", "complete", "complete_case",
                     "ipw", "tipw", "missing_rate", "common_valid_targets"])
    writer.writerows(replications)
with open('table_paired_uncertainty_body.tex','w') as f:
    rows=[]
    for scen,obj in [('A',results),('B',aux_results)]:
        for n in ns:
            ip=np.asarray(obj[n]['ipw']); ti=np.asarray(obj[n]['tipw']); cc=np.asarray(obj[n]['cc'])
            d, dc = clean(ip - ti), clean(cc - ti)
            se = np.std(d, ddof=1) / np.sqrt(len(d))
            sec = np.std(dc, ddof=1) / np.sqrt(len(dc))
            rows.append(f'{scen} & {n} & {np.mean(d):.4f} & {se:.4f} & {np.mean(dc):.4f} & {sec:.4f}')
    f.write((' '+r'\\'+'\n').join(rows))
print('Reviewer-response CSV and paired uncertainty table written.')
