"""
Pilot-fixed bandwidth experiment with residual-based standard errors.

The asymptotic normality result and the resulting confidence interval are stated
for a DETERMINISTIC bandwidth. The main Monte Carlo study uses a k-nearest-
neighbour (hence random) bandwidth, so it cannot be used to assess the interval.
This script therefore repeats the design of Scenario A with a deterministic
bandwidth sequence and reports

  * the empirical coverage of a nominal 95% residual-based interval,
  * the mean estimated standard error against the Monte Carlo standard
    deviation of the estimator (variance-estimator accuracy),

for the IPW and the trimmed (TIPW) estimators.

The deterministic bandwidth h_n is obtained ONCE from an independent pilot
sample of 4000 curves (seed 777) as the empirical 0.9 n^{-1/5} distance quantile
at each evaluation curve. It is fixed before the analysis samples are drawn and
is therefore non-random with respect to the Monte Carlo replications.

Outputs
-------
  coverage_data.txt
  table_coverage_body.tex
"""

import csv
import numpy as np

from synthetic_design import EVAL, EVAL_M, distance_bank, kernel, make_curves, m_operator, pi_operator

R = 800
NS_LIST = [100, 200, 400, 800]
Z975 = 1.959963984540054
SIGMA_EPS = 0.7

# ----------------------------------------------------------------------
# Deterministic bandwidths from an independent pilot sample
# ----------------------------------------------------------------------
pilot_rng = np.random.default_rng(777)
X_pilot = make_curves(4000, pilot_rng)
D_pilot = distance_bank(X_pilot, EVAL)             # 4000 x Q
H = {n: np.quantile(D_pilot, 0.9 * n ** (-1.0 / 5.0), axis=0) for n in NS_LIST}


def fit_with_se(X, Y, w, h):
    """Local-linear fit at the evaluation bank with equivalent-kernel weights.

    Returns the estimates and the residual-based sandwich standard errors.
    """
    D = distance_bank(X, EVAL)
    Kmat = kernel(D / h[None, :])
    ww = w[:, None] * Kmat
    U = D
    S0 = np.sum(ww, axis=0)
    S1 = np.sum(ww * U, axis=0)
    S2 = np.sum(ww * U ** 2, axis=0)
    denom = S0 * S2 - S1 ** 2
    ok = (np.sum(ww > 0.0, axis=0) >= 5) & (np.abs(denom) >= 1e-12)

    safe_denom = np.where(np.abs(denom) < 1e-12, np.nan, denom)
    # Equivalent-kernel weights of the local-linear intercept.
    L = ww * (S2[None, :] - S1[None, :] * U) / safe_denom[None, :]
    # Equivalent-kernel weights of the local-linear slope.
    Lslope = ww * (S0[None, :] * U - S1[None, :]) / safe_denom[None, :]
    est = np.sum(L * Y[:, None], axis=0)
    slope = np.sum(Lslope * Y[:, None], axis=0)
    # Use residuals from the fitted local intercept and slope.
    resid = Y[:, None] - (est[None, :] + slope[None, :] * U)
    var = np.sum((L ** 2) * (resid ** 2) * (w[:, None] > 0), axis=0)
    se = np.sqrt(np.maximum(var, 0.0))
    est = np.where(ok, est, np.nan)
    se = np.where(ok & np.isfinite(se) & (se > 0), se, np.nan)
    return est, se


rng = np.random.default_rng(20260901)
Q = EVAL.shape[0]
rows = []
counts = []
lines = ["Inference experiment with a fixed pilot bandwidth and residual-based standard errors",
         f"R = {R} replications, Q = {Q} evaluation curves, nominal level 95%",
         "n h_mean cov_IPW cov_TIPW meanSE_IPW mcSD_IPW meanSE_TIPW mcSD_TIPW ratio_IPW ratio_TIPW"]

for n in NS_LIST:
    h = H[n]
    Mn = 2.0 * n ** 0.25
    est_i = np.full((R, Q), np.nan)
    est_t = np.full((R, Q), np.nan)
    se_i = np.full((R, Q), np.nan)
    se_t = np.full((R, Q), np.nan)
    for r in range(R):
        X = make_curves(n, rng)
        Y = m_operator(X) + rng.normal(0.0, SIGMA_EPS, size=n)
        pi = pi_operator(X)
        Delta = (rng.uniform(size=n) < pi).astype(float)
        # The propensity is treated as known, in this experiment.
        w_ipw = Delta / pi
        w_tipw = Delta * np.minimum(1.0 / pi, Mn)
        est_i[r], se_i[r] = fit_with_se(X, Y, w_ipw, h)
        est_t[r], se_t[r] = fit_with_se(X, Y, w_tipw, h)

    def summarise(est, se):
        covered = np.abs(est - EVAL_M[None, :]) <= Z975 * se
        valid = np.isfinite(est) & np.isfinite(se)
        cov = float(np.sum(covered & valid) / np.sum(valid))
        mean_se = float(np.nanmean(se))
        mc_sd = float(np.nanmean(np.nanstd(est, axis=0, ddof=1)))
        return cov, mean_se, mc_sd, mean_se / mc_sd

    valid_i = np.isfinite(est_i) & np.isfinite(se_i)
    valid_t = np.isfinite(est_t) & np.isfinite(se_t)
    counts.append((n, R * Q, int(valid_i.sum()), int(valid_t.sum())))
    ci, msi, sdi, ri = summarise(est_i, se_i)
    ct, mst, sdt, rt = summarise(est_t, se_t)
    lines.append(f"{n} {float(np.mean(h)):.4f} {ci:.4f} {ct:.4f} {msi:.4f} {sdi:.4f} "
                 f"{mst:.4f} {sdt:.4f} {ri:.4f} {rt:.4f}")
    rows.append((n, float(np.mean(h)), ci, ct, msi, sdi, mst, sdt, ri, rt))
    print(lines[-1], flush=True)

with open("coverage_data.txt", "w") as f:
    f.write("\n".join(lines) + "\n")

with open("table_coverage_body.tex", "w") as f:
    f.write((" " + r"\\" + "\n").join(
        f"{n} & {hm:.4f} & {ci:.3f} & {ct:.3f} & {msi:.4f} & {sdi:.4f} & {mst:.4f} & {sdt:.4f}"
        for n, hm, ci, ct, msi, sdi, mst, sdt, _ri, _rt in rows))

with open("coverage_fit_counts.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["n", "attempted", "valid_ipw", "valid_tipw"])
    writer.writerows(counts)

print("\n".join(lines))
print("Coverage table written.")
