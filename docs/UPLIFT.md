# Who does the ad change? Uplift models on 14 million Criteo users

All four LightGBM uplift learners find the users whose visits the ad changes far better than
random targeting. At 4.2 million test users, none of them is measurably better than another. An
honest causal forest fitted on a tenth of the training users lands just below them, and the
X- and DR-learners' predicted uplifts are calibrated by decile while the transformed outcome's
are not.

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

The first four are thin wrappers around LightGBM in
[`liftcast/hte/learners.py`](../liftcast/hte/learners.py); the forest wraps EconML in
[`liftcast/hte/forest.py`](../liftcast/hte/forest.py).

| Learner | Fits | Uplift |
|---|---|---|
| T | `mu1(x)` on treated, `mu0(x)` on control | `mu1(x) - mu0(x)` |
| Transformed outcome | one regression of `Z = Y (T - e) / (e (1 - e))` | `E[Z | x]`, which equals `tau(x)` when `e` is the true propensity |
| X | regressions of `Y - mu0(x)` on treated and `mu1(x) - Y` on control | `e tau0(x) + (1 - e) tau1(x)` |
| DR | regression of the AIPW score `mu1 - mu0 + T (Y - mu1) / e - (1 - T) (Y - mu0) / (1 - e)` | its fitted value |
| Causal forest | 200 honest trees (EconML `grf.CausalForest`), each split to separate users by their treatment effect, half of each tree's sample used to place splits and the other half to estimate leaf effects | the leaf effect of `x` |

X and DR need `mu0` and `mu1` for every training user. These are cross-fitted on two folds of
buckets, so no user's own outcome enters the nuisance value used for that user. One nuisance fit
(29 s) is shared by X and DR and its time is included in both rows of the table.

The forest's settings were fixed before it ran (200 trees, leaves of at least 200 users, half
the features per split), and so was its training size: the smallest prefix of train buckets
holding at least a million users, which is buckets 0-71 and 1,005,821 users, a tenth of the
train split. Its Qini is therefore confounded with training size.

## Metrics

- **Qini coefficient and AUUC.** Areas under the Qini and uplift curves above random targeting,
  scaled by the area of a "perfect" ordering, with the conventions of scikit-uplift. Gate G9: on
  200,000 test rows with a heavily tied score our values equal `sklift.metrics` exactly.
- **Policy value.** The inverse-probability-weighted mean visits per user if we treated only the
  top 20% by predicted uplift: `V = mean(Y (pi T / e + (1 - pi)(1 - T) / (1 - e)))`.
- **Incremental visits captured.** `(V(top 20%) - V(nobody)) / (V(everybody) - V(nobody))`.
- **Policy curve.** The same `V` at every targeting depth from 5% to 100%, in steps of 5%.
- **Calibration.** Users are split into ten equal-count deciles of predicted uplift. In each
  decile the observed uplift is the treated minus the control visit rate. A calibrated learner
  puts the observed uplift on the predicted one with slope 1.
- **Ties.** For the policy curve and the calibration deciles, tied scores are ranked in a fixed
  pseudo-random order before a depth or a decile is cut. Table 6's uplift@k and top-20% policy
  value come from the metrics module, which splits ties in file order; the two conventions move
  the top-20% policy value by at most 0.012 visits per 1,000 users, enough to swap DR and the
  forest, which sit 0.01 apart. The Criteo file is laid out in long runs of one treatment arm,
  and the transformed-outcome and DR learners give the same score to 38.6% of the test users, so
  cutting ties in file order puts one arm on each side of a decile edge. The first run of the
  curves did exactly that and showed a bottom-decile observed uplift of -0.27 for DR, which
  contradicted its own policy curve; both runs are lines in the test log.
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

**No LightGBM learner beats another.** Paired Qini differences against the T-learner: transformed
outcome +0.0037 (-0.0021 to +0.0097), X +0.0034 (-0.0017 to +0.0081), DR +0.0023 (-0.0027 to
+0.0074). Every interval includes zero. Qini, AUUC and the policy value rank the four LightGBM
learners the same way (transformed outcome, X, DR, T), but the gaps are inside the noise, so the
order itself is not evidence.

**A fifth of the users carry almost all of the effect.** Treating the top 20% by predicted
uplift keeps 93.9% to 95.3% of the incremental visits that treating everyone produces. Treating
everyone still produces more visits in total, by 0.49 to 0.64 per 1,000 users, because the ad
rarely hurts. Which policy is better depends on what an impression costs, which this data does
not say.

The transformed outcome is the cheapest learner here (one regression, 8 s on 9.8 million rows)
and does as well as the rest. Its known weakness is variance: each control visitor carries a
target of -6.7 at `e = 0.85`. With 1,468,088 control users in the training split, that variance is averaged away.

**The causal forest ranks a little worse, on a tenth of the data.** Its Qini is 0.0858 (0.0801
to 0.0912). Paired against the T-learner the difference is -0.0015 (-0.0069 to +0.0041), inside
the noise; against the transformed outcome, X and DR the gaps of 0.004 to 0.005 exclude zero. It
saw 1,005,821 training users against 9.8 million for the others, so this says nothing about
forests at equal data. It fits in 59 s and 3.2 GB.

## Policy curve and calibration

![Policy value by targeting depth](../results/plots/p6_policy_curve.png)

With no cost per impression, every curve peaks at 100%: even the lowest-ranked decile of every
fitted learner keeps a small positive observed uplift (+0.001 to +0.003), so treating it still
adds visits. The curves rise steeply to 20-25% and then sit 0.1 to 0.5 visits per 1,000 users
below treat-all until 95%. The curve is what a cost term would be applied to; this data does not
give one.

![CATE calibration by decile](../results/plots/p6_cate_calibration.png)

<!-- BEGIN p6_calibration -->
CATE calibration on Criteo test buckets 700-999 (n = 4,197,283). Users are split into ten equal-count deciles of predicted uplift (decile 1 = highest predicted; tied scores ranked in a fixed pseudo-random order). Observed uplift in a decile is the treated minus the control visit rate. Slope: least-squares fit of observed on predicted across the deciles, weighted by users (1 = calibrated). Intervals are 95% bucket bootstrap (1,000 replicates).
Treat-all's average uplift (treated minus control visit rate over all test users) is 0.0105 (0.0099, 0.0110).

| Learner | Slope (95% CI) | Intercept | Decile 1: predicted / observed (95% CI) | Worst decile gap |observed - predicted| | First decile with observed uplift below treat-all's average |
|---|---|---|---|---|---|
| T-learner | 0.874 (0.817, 0.928) | +0.0014 | 0.0663 / 0.0600 (0.0561, 0.0637) | 0.0097 (decile 10) | decile 2 |
| Transformed outcome | 0.660 (0.616, 0.701) | +0.0009 | 0.0939 / 0.0630 (0.0588, 0.0668) | 0.0309 (decile 1) | decile 2 |
| X-learner | 1.033 (0.969, 1.097) | +0.0001 | 0.0611 / 0.0635 (0.0596, 0.0674) | 0.0029 (decile 10) | decile 2 |
| DR-learner | 1.035 (0.967, 1.103) | -0.0000 | 0.0607 / 0.0631 (0.0590, 0.0672) | 0.0029 (decile 10) | decile 2 |
| Causal forest | 0.932 (0.857, 1.004) | -0.0000 | 0.0591 / 0.0561 (0.0515, 0.0604) | 0.0045 (decile 2) | decile 2 |
| Random targeting | 0.001 (-0.001, 0.003) | +0.0100 | 0.9500 / 0.0108 (0.0090, 0.0125) | 0.9392 (decile 1) | decile 4 |

Random targeting's score is a uniform draw, not an uplift, so its predicted column is the mean of that draw and its slope is near zero by construction; it is kept as the reference and left off the calibration plot.
<!-- END p6_calibration -->

X and DR are calibrated (slopes 1.03 and 1.04, intervals covering 1). The T-learner is a little
over-confident (0.87) and the forest less so (0.93, with an interval that reaches 1.00). The
transformed outcome is the outlier: its top decile predicts an uplift of 0.094 and observes
0.063, and its slope is 0.66. It ranks users as well as the others, so Qini does not see this,
but anyone reading its scores as effect sizes would overstate the top decile by half. For every
fitted learner the observed uplift drops below the population average (0.0105) from the second
decile onward: the ad's effect is concentrated in about a tenth of the users, and the learners
agree on which tenth.

## Limits

- One outcome. Conversion (0.29%) was not modelled; only 2,830 of the 1,468,088 control users in the
  training split converted, so its uplift would be far noisier.
- The S- and R-learners were not run. The causal forest was fitted on a tenth of the training
  users, so its comparison with the LightGBM learners mixes the method with the data size.
- The calibration slope is set almost entirely by the top decile. For the transformed outcome
  and DR, deciles 6-10 are mostly one tied score covering 38.6% of users, so their points cluster
  near zero and carry little information.
- The features are anonymised, so nothing here says *who* the responsive users are.
- The bootstrap treats test buckets as independent groups of users. It does not include the
  variability of refitting the models.

Reproduce: `make p6` (cross-validation, four learners, the random baseline, the causal forest,
the policy curves and calibration from the cached scores, paired intervals and these tables).
Running a learner a second time is refused unless `--force` is given, and a forced run adds a
second line to the test log.
