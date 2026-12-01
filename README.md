# OMS834611 reproducibility supplement

This supplement answers the reviewer's request about the numerical experiments.
It includes executable code, the exact data archive identifier, seeds, generated
tables, figures and numerical diagnostics. The accompanying
Manuscript_Text.tex and Response_to_Reviewer.txt address this comment.

## Run

Use Python 3.12. From the extracted directory:

~~~sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
~~~

On Windows PowerShell, activate using .venv\Scripts\Activate.ps1. The
runner uses the project directory, a noninteractive plotting backend and
one BLAS thread. It downloads and verifies the Sugar Process input and
then executes the five experiment and figure scripts. The tested
environment was Python 3.12.14 on Linux x86-64 with NumPy 2.3.5,
pandas 2.2.3 and Matplotlib 3.10.8.

## Data archive and preprocessing

- Dataset: [University of Copenhagen Chemometrics Research, Sugar Process Data](https://ucphchemometrics.com/sugar-process-data/).
- [ERDA share E0z0V0negi](https://sid.erda.dk/cgi-sid/ls.py?share_id=E0z0V0negi).
- [Direct download of the outer archive](https://sid.erda.dk/share_redirect/E0z0V0negi/Sugar%20Process%20Data.zip).
- Exact member: Sugar Process Data.zip → sugar_Process.zip → data.mat.
- SHA-256 of data.mat: 2ea507a1db477350411575be291300a990277d8f7ac4f2c32b6e8b633c16f711.
- Source publication: R. Bro (1999), *Chemometrics and Intelligent Laboratory Systems* 46, 133–147. [DOI 10.1016/S0169-7439(98)00181-6](https://doi.org/10.1016/S0169-7439(98)00181-6).

For an offline run, place the official data.mat at real_data/source/data.mat.
The runner verifies the same hash before using a local input.

The first 571 columns of the unfolded matrix X are the 340 nm excitation
block, as documented by the provider. The ExAx labels themselves are ascending.
Use EmAx to retain 360–560 nm inclusive, 401 wavelengths spaced by 0.5 nm.
Keep all 268 records in archive order. The retained input is finite and
free of saturated values. It is used without imputation. Take color and
ash × 1000 from columns 2 and 3 of y. Retain the time code only as an
identifier in the generated clean CSV. For fitting, subtract the full
archive mean and divide by the sample standard deviation separately at each
wavelength. The distance is the square root of the mean squared difference
between standardized intensities.

## Seeds and masking

| Experiment | NumPy PCG64 seed | Replications |
|---|---:|---:|
| Shared bank of 40 synthetic target curves | 2024 | One bank |
| Scenario A | 20260727 | 800 per size |
| Scenario B | 20260812 | 800 per size |
| Scenario C pilot of 4000 curves | 777 | One pilot |
| Scenario C analysis | 20260901 | 800 per size |
| Sugar baseline | 20260813 | 500 |
| Sugar sensitivity | 20260814 | 300 per configuration |

Synthetic curves use a 100-point grid and the trapezoidal rule. The
bandwidth in A/B is the linearly interpolated empirical distance quantile
at probability 0.9 n^(-1/5) at each target in each analysis sample. For C
the same quantile is taken from the independent pilot and fixed across
analysis samples. Scenario C reproduces the archived residual-based
standard error. Its interval is centered at the local-linear estimate,
with variance equal to the sum of squared local-linear intercept weights
times squared residuals from the full local-linear fit. Coverage is computed
over finite fits with strictly positive SE. Its implementation uses known
design propensities.

For each synthetic analysis sample, draw the observation indicators
independently conditional on the curves, using
pi(X) = 0.01 + 0.94 expit(0.45 − 9 Z(X)), where Z(X) is the trapezoidal
integral of t X(t). The complete-data benchmark uses all Y values and the
other estimators share the mask in each replication. In A use pi(X) plus
independent N(0, 0.03²) noise, clipped to [0.005, 0.995], for the IPW and
TIPW weights. In B estimate the two logistic parameters on an independent
masked auxiliary sample of the same size, then evaluate the fit on the
analysis curves. The fit settings and initializations appear in simulation.py.
In C the known design probabilities enter the weights.

The sugar scores are derived by SVD from the standardized spectra and
sample-standardized. The sign of PC1 is chosen once to give nonnegative
correlation with archived color. The baseline observation probability is
clip(expit(alpha − 2.5 PC1), 0.02, 0.95). Bisection sets the mean observation
probability to 0.55. Each mask consists of independent Bernoulli draws with
those probabilities, and a one exposes both outcomes for fitting. All
missing-response methods and both outcomes use the same mask in a given
replication. Sensitivity uses one RNG stream in the configuration order in
sensitivity_analysis.py. It recalibrates the intercept for each target
missing fraction. The two-PC design adds the second standardized score
with coefficient +1 and fixes its sign to match the archived configuration
(the largest-magnitude loading is negative). The PCA, scaling and mask
calibration are fixed design choices on this archive.

## Local-linear fits and held-out scoring

The synthetic scripts use the unscaled distances in the weighted Gram
matrix and screen it using the determinant in Eq. (8) of the reviewed
version. They reject absolute determinants below 10^-12. This tolerance is
on the raw determinant scale. A/B require at least three positive local
weights. RISE and paired differences use common valid targets in each
replication, while the bias/variance decomposition uses each method's
available replicates at each target. C requires at least five positive
local weights. The CSV files give the common-target counts in A/B and the
number of valid intervals in C.

For a sugar target i, exclude i, order the other 267 rows by increasing
distance, break ties in archive order and select neighbours before applying
the mask. At baseline the neighbourhood size is 79 and its bandwidth is
1 + 10^-12 times the 79th distance. Multiply the triangular kernel by
the method's base weight (1, Delta, Delta/pi or Delta min(1/pi, 2 n^0.25)).
Use the scaled radius d/h and a weighted Gram matrix normalized by local
mass. If there are fewer than four positive local weights, use the
method's weighted mean over the available training rows of the same fold.
The target response is excluded from this mean. The corrected baseline
has one sparse fallback per missing-response method (out of 134,000 fits)
and no conditioning fallback. At the published precision, the baseline
RMSE table agrees with the archived table. A few sensitivity entries
change at the displayed precision because the same strict holdout rule now
applies in every configuration. For at least four positive
weights, a singular Gram matrix or a condition number at least 10^12
triggers a local weighted-mean fallback. With no observed training response
the script stops and identifies the fold. Evaluate all 268 predictions
against the held-out values in each mask. The complete-data benchmark
uses every training response.

The sugar results describe this particular archive, spectral band, masking
design and fixed-preprocessing leave-one-out procedure. Across the
baseline masks, complete-case has the lowest mean RMSE for both outcomes
among methods using masked responses. TIPW lowers the mean RMSE of raw IPW
under this design. The paired MCSE measures variability across artificial
masks on these fixed data.

## Outputs

| Script | Outputs |
|---|---|
| simulation.py | Scenario A/B tables, RISE by replication, valid targets and simulation figures |
| coverage_experiment.py | Archived Scenario C coverage, variance summaries and valid interval counts |
| real_data/real_data_analysis.py | Mask probabilities, 500 masks, baseline RMSE, paired differences and fallback counts |
| real_data/sensitivity_analysis.py | Tables, RMSE by replication and fit-path counts for eight designs |
| real_data/weight_diagnostics_and_curves.py | Base-weight summaries and spectrum figure |

Rows of sugar_baseline_masks.csv are replications 1 to 500. Columns
are observations in the order of data.mat. The clean input is recreated
from the official archive by the script.

## Manuscript and response text

Manuscript_Text.tex supplies insertion locations and replacement text for
this comment. Use the generated table bodies as the numeric source,
including the regenerated Scenario B row at n = 200. The response in
Response_to_Reviewer.txt is limited to the reproducibility comment.
Confirm the funding and competing-interest disclosures before submitting.
