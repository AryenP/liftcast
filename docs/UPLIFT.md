# Who does the ad change? Uplift models on 14 million Criteo users

All four uplift learners find the users whose visits the ad changes far better than random
targeting. At 4.2 million test users, none of them is measurably better than another.

## The question

A response model ranks users by how likely they are to visit. An uplift model ranks them by how
much *showing the ad* changes that likelihood, `tau(x) = P(visit | x, ad) - P(visit | x, no ad)`.
The two orders differ. Someone who visits every day is a top prospect for a response model and
worthless to an advertiser, because they visit with or without the ad. Targeting only pays for
users whose behaviour the ad moves, and only a randomised experiment can show who they are.

## Setup

| | |
|---|---|
| Data | Criteo Uplift v2.1: 13,979,592 users, 12 anonymised pre-treatment features `f0`-`f11`, treatment share 0.85 by design |
| Outcome | `visit` (4.70% overall). `exposure` is post-treatment and is never a feature |
| Split | Hash buckets of the user id: train 0-699 (9,782,309 users), test 700-999 (4,197,283) |
| Base learner | LightGBM, chosen by 3-fold cross-validation inside train buckets 0-99 on the log-loss of `P(visit | x, t)`: 100 trees, 31 leaves (`results/tables/p6_cv.json`) |
| Propensity | `e = 0.85`, known and fixed, never estimated |
| Test split | Each learner scored once; every scoring is a line in [`results/p6_test_log.csv`](../results/p6_test_log.csv) |

The propensity is the share the experiment assigned, so it is a constant here. Estimating it would
add noise and would let a flexible model "explain" chance differences between the arms. The arms
are not perfectly balanced on the features (largest standardised difference 0.049; a classifier
separates the arms with AUC 0.5085, see [METHOD.md](METHOD.md) section 3). The inverse-weighted
policy values below take the design propensity at face value and inherit that small imbalance.

## Learners

All are thin wrappers around LightGBM in [`liftcast/hte/learners.py`](../liftcast/hte/learners.py).

| Learner | Fits | Uplift |
|---|---|---|
| T | `mu1(x)` on treated, `mu0(x)` on control | `mu1(x) - mu0(x)` |
| Transformed outcome | one regression of `Z = Y (T - e) / (e (1 - e))` | `E[Z | x]`, which equals `tau(x)` when `e` is the true propensity |
| X | regressions of `Y - mu0(x)` on treated and `mu1(x) - Y` on control | `e tau0(x) + (1 - e) tau1(x)` |
| DR | regression of the AIPW score `mu1 - mu0 + T (Y - mu1) / e - (1 - T) (Y - mu0) / (1 - e)` | its fitted value |

X and DR need `mu0` and `mu1` for every training user. These are cross-fitted on two folds of
buckets, so no user's own outcome enters the nuisance value used for that user. One nuisance fit
(29 s) is shared by X and DR and its time is included in both rows of the table.

## Metrics

- **Qini coefficient and AUUC.** Areas under the Qini and uplift curves above random targeting,
  scaled by the area of a "perfect" ordering, with the conventions of scikit-uplift. Gate G9: on
  200,000 test rows with a heavily tied score our values equal `sklift.metrics` exactly.
- **Policy value.** The inverse-probability-weighted mean visits per user if we treated only the
  top 20% by predicted uplift: `V = mean(Y (pi T / e + (1 - pi)(1 - T) / (1 - e)))`.
- **Incremental visits captured.** `(V(top 20%) - V(nobody)) / (V(everybody) - V(nobody))`.
- **Intervals.** 95% percentile bootstrap over the 300 test buckets, 1,000 replicates. A
  comparison of two learners uses both on the same resamples (a paired bootstrap), which removes
  the evaluation noise they share. The intervals cover evaluation noise only. They say nothing
  about how much a learner would change if it were refitted on another training sample.

## Results

<!-- BEGIN p6_table6 -->
Criteo Uplift v2.1, outcome `visit`, test buckets 700-999 (n = 4,197,283), known propensity 0.85. Intervals are 95% percentile bootstrap over the 300 test buckets (1,000 replicates).
Policy value is the IPW mean visits per user; shown per 1,000 users as top-20% policy minus treat-all (treat-all = 48.58, treat-none = 38.06).

| Learner | Qini (95% CI) | AUUC (95% CI) | Uplift@10% | Policy value top 20% vs treat-all (visits per 1,000 users) | Incremental visits captured by top 20% | Train wall time | Peak RAM | n train |
|---|---|---|---|---|---|---|---|---|
| T-learner | 0.0873 (0.0813, 0.0929) | 0.0342 (0.0319, 0.0363) | 0.0600 | -0.64 (-0.96, -0.33) | 93.9 (91.1, 96.8)% | 14 s | 2714 MiB | 9,782,309 |
| Transformed outcome | 0.0910 (0.0854, 0.0966) | 0.0356 (0.0335, 0.0377) | 0.0630 | -0.49 (-0.80, -0.16) | 95.3 (92.6, 98.4)% | 8 s | 2407 MiB | 9,782,309 |
| X-learner | 0.0907 (0.0851, 0.0959) | 0.0355 (0.0334, 0.0376) | 0.0635 | -0.53 (-0.81, -0.22) | 95.0 (92.5, 97.8)% | 37 s | 3338 MiB | 9,782,309 |
| DR-learner | 0.0897 (0.0841, 0.0959) | 0.0351 (0.0330, 0.0375) | 0.0631 | -0.54 (-0.82, -0.29) | 94.9 (92.5, 97.1)% | 37 s | 2652 MiB | 9,782,309 |
| Causal forest | 0.0858 (0.0801, 0.0912) | 0.0336 (0.0315, 0.0357) | 0.0561 | -0.54 (-0.73, -0.33) | 94.8 (93.1, 96.8)% | 59 s | 3190 MiB | 1,005,821 |
| Random targeting | 0.0019 (-0.0016, 0.0055) | 0.0007 (-0.0007, 0.0022) | 0.0108 | -8.38 (-8.88, -7.86) | 20.4 (18.4, 22.6)% | 0 s | 1173 MiB | 0 |

The causal forest (EconML 0.17.1 `grf.CausalForest`, 200 honest trees, hyperparameters fixed in advance) was fitted on 1,005,821 train users (train buckets 0-71), not the whole train split, so its train wall time and peak RAM are not comparable with the other rows.
<!-- END p6_table6 -->

![Qini curves](../results/plots/p6_qini_curves.png)

**Every learner beats random by a wide margin.** The paired Qini difference between the
T-learner and random targeting is +0.0854 (95% CI +0.0777 to +0.0923), and the other three are
similar.

**No learner beats another.** Paired Qini differences against the T-learner: transformed
outcome +0.0037 (-0.0021 to +0.0097), X +0.0034 (-0.0017 to +0.0081), DR +0.0023 (-0.0027 to
+0.0074). Every interval includes zero. Qini, AUUC and the policy value rank the learners the
same way (transformed outcome, X, DR, T), but the gaps are inside the noise, so the order itself
is not evidence.

**A fifth of the users carry almost all of the effect.** Treating the top 20% by predicted
uplift keeps 93.9% to 95.3% of the incremental visits that treating everyone produces. Treating
everyone still produces more visits in total, by 0.49 to 0.64 per 1,000 users, because the ad
rarely hurts. Which policy is better depends on what an impression costs, which this data does
not say.

The transformed outcome is the cheapest learner here (one regression, 8 s on 9.8 million rows)
and does as well as the rest. Its known weakness is variance: each control visitor carries a
target of -6.7 at `e = 0.85`. With 1,468,088 control users in the training split, that variance is averaged away.

## Limits

- One outcome. Conversion (0.29%) was not modelled; only 2,830 of the 1,468,088 control users in the
  training split converted, so its uplift would be far noisier.
- The S- and R-learners and a causal forest are implemented or planned but were not run on the
  full data, and there is no CATE calibration plot yet.
- The features are anonymised, so nothing here says *who* the responsive users are.
- The bootstrap treats test buckets as independent groups of users. It does not include the
  variability of refitting the models.

Reproduce: `make p6` (cross-validation, four learners, the random baseline, paired intervals and
this table). Running a learner a second time is refused unless `--force` is given, and a forced
run adds a second line to the test log.
