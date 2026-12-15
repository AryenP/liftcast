# Do the p-values mean what they say? 120,000 A/A tests on real ad data

Mostly yes, and the two places they don't are more useful than the places they do.

## What I did

Criteo published 13,979,592 users from a real randomised ad experiment. I took one arm at a
time, so every user in the pool got the same treatment, and split that pool at random into a
fake "treatment" and "control". The true effect of a fake split is zero. Any test that rejects
is wrong. Do that 10,000 times and a test at α = 0.05 should be wrong about 500 times.

I ran it on all 2,096,937 control users and all 11,882,655 treated users, at 50/50 and at the
experiment's real 85/15 split, and on subsamples from 1,000 to 1,000,000 users. That's 12 cells
of 10,000 experiments each, with every estimator run on every one: Welch, CUPED, CUPAC, the delta
method for a ratio metric, and the sample-ratio check.

It only works because nothing touches rows inside the loop. Each user becomes one row of 15
precomputed numbers. A batch of random assignments is a 0/1 matrix, and one matrix product gives
every per-arm sum for every experiment in the batch. 10,000 experiments on 2.1 million users
took 27 seconds on a laptop. On 11.9 million it took a bit over five minutes.

## What held

<!-- BEGIN p1_g4 -->
**G4 (A/A calibration, n ≥ 100k) at 10,000 runs per cell: FAIL.** 64 estimator × metric × cell false-positive rates range from 0.0442 to 0.0554 against a 99% Monte Carlo band of 0.0444–0.0556. Outside: control_85-15_full cupac:visit = 0.0442 (10,000 runs). KS tests of p-value uniformity: 64 tests, smallest Holm-adjusted p = 1.000, 0 rejections at 0.01.

**G4 (A/A calibration, n ≥ 100k) at 100,000 runs per cell: FAIL.** 16 estimator × metric × cell false-positive rates range from 0.0481 to 0.0505 against a 99% Monte Carlo band of 0.0482–0.0518. Outside: control_50-50_full cuped:visit = 0.0481 (100,000 runs). KS tests of p-value uniformity: 16 tests, smallest Holm-adjusted p = 0.097, 0 rejections at 0.01.
<!-- END p1_g4 -->

![p-value histograms and QQ plots](../results/plots/p1_aa_pvalues.png)

At 10,000 runs one cell out of 64 sat just outside the band: CUPAC on visits at 85/15 came in at
0.0442 against a lower edge of 0.0444. With 64 cells and a 99% band you expect about 0.6 misses
by chance, so I didn't believe it or dismiss it. I reran both full control cells at 100,000 runs
on fresh seeds and said in advance I'd take whatever came back. That cell came back at 0.0495. A
different one, CUPED on visits at 50/50, came back at 0.0481 against an edge of 0.0482. So the
gate fails at both run counts, each time on a different cell, each time by a hair. I report it as
failed. I think it's noise. I can't prove that with the runs I have, and the treated-population
cells are still at 10,000 runs because the 100,000-run version needs about two hours of machine
time I didn't get.

## Where it breaks

Small samples with rare events. Conversion happens for 0.19% of control users. In a 1,000-user
test split 50/50, most experiments have one or zero conversions per arm, and the test rejects
1.4% of the time instead of 5%. That's a test that can't find anything.

The unbalanced split is worse because it fails the other way. At 85/15 with 10,000 users, the
small arm expects about three conversions, and Welch rejects a true null 9.4% of the time. CUPED
and CUPAC don't fix it (8.9% and 9.4%). By 100,000 users it's back inside the band. If you
run a 15% holdout on a rare metric, the simulated curve is the thing to trust, not the formula.

The power check failed for the same reason. The textbook formula and the simulation agree in 5
of 10 cells. The worst miss is exactly that 10,000-user conversion cell.

<!-- BEGIN p1_table1_aa -->
| Population | Split | n per experiment | Metric | Welch | CUPED | CUPAC | Delta (ratio) | Naive ratio SE | SRM test | Runs |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| control | 50/50 | 2,096,937 | visit | 0.0466 | 0.0504 | 0.0490 |  |  | 0.0519 | 10,000 |
| control | 50/50 | 2,096,937 | conversion | 0.0487 | 0.0528 | 0.0511 |  |  |  | 10,000 |
| control | 50/50 | 2,096,937 | conversion / visit |  |  |  | 0.0509 | 0.0509 |  | 10,000 |
| control | 50/50 | 2,096,937 | visit | 0.0486 | 0.0481 † | 0.0488 |  |  | 0.0498 | 100,000 |
| control | 50/50 | 2,096,937 | conversion | 0.0498 | 0.0496 | 0.0486 |  |  |  | 100,000 |
| control | 50/50 | 2,096,937 | conversion / visit |  |  |  | 0.0505 | 0.0505 |  | 100,000 |
| control | 85/15 | 2,096,937 | visit | 0.0477 | 0.0479 | 0.0442 † |  |  | 0.0522 | 10,000 |
| control | 85/15 | 2,096,937 | conversion | 0.0520 | 0.0501 | 0.0507 |  |  |  | 10,000 |
| control | 85/15 | 2,096,937 | conversion / visit |  |  |  | 0.0524 | 0.0524 |  | 10,000 |
| control | 85/15 | 2,096,937 | visit | 0.0496 | 0.0501 | 0.0495 |  |  | 0.0497 | 100,000 |
| control | 85/15 | 2,096,937 | conversion | 0.0497 | 0.0495 | 0.0492 |  |  |  | 100,000 |
| control | 85/15 | 2,096,937 | conversion / visit |  |  |  | 0.0499 | 0.0499 |  | 100,000 |
| treated | 50/50 | 11,882,655 | visit | 0.0511 | 0.0466 | 0.0494 |  |  | 0.0508 | 10,000 |
| treated | 50/50 | 11,882,655 | conversion | 0.0476 | 0.0502 | 0.0481 |  |  |  | 10,000 |
| treated | 50/50 | 11,882,655 | conversion / visit |  |  |  | 0.0471 | 0.0471 |  | 10,000 |
| treated | 85/15 | 11,882,655 | visit | 0.0512 | 0.0530 | 0.0530 |  |  | 0.0534 | 10,000 |
| treated | 85/15 | 11,882,655 | conversion | 0.0511 | 0.0508 | 0.0490 |  |  |  | 10,000 |
| treated | 85/15 | 11,882,655 | conversion / visit |  |  |  | 0.0498 | 0.0498 |  | 10,000 |
| control | 50/50 | 1,000 | visit | 0.0479 | 0.0480 | 0.0497 |  |  | 0.0515 | 10,000 |
| control | 50/50 | 1,000 | conversion | 0.0138 † | 0.0171 † | 0.0127 † |  |  |  | 10,000 |
| control | 50/50 | 1,000 | conversion / visit |  |  |  | 0.0149 † | 0.0149 † |  | 10,000 |
| control | 50/50 | 10,000 | visit | 0.0491 | 0.0506 | 0.0506 |  |  | 0.0518 | 10,000 |
| control | 50/50 | 10,000 | conversion | 0.0498 | 0.0490 | 0.0482 |  |  |  | 10,000 |
| control | 50/50 | 10,000 | conversion / visit |  |  |  | 0.0492 | 0.0492 |  | 10,000 |
| control | 50/50 | 100,000 | visit | 0.0447 | 0.0475 | 0.0480 |  |  | 0.0493 | 10,000 |
| control | 50/50 | 100,000 | conversion | 0.0519 | 0.0497 | 0.0521 |  |  |  | 10,000 |
| control | 50/50 | 100,000 | conversion / visit |  |  |  | 0.0508 | 0.0508 |  | 10,000 |
| control | 50/50 | 1,000,000 | visit | 0.0479 | 0.0473 | 0.0488 |  |  | 0.0494 | 10,000 |
| control | 50/50 | 1,000,000 | conversion | 0.0513 | 0.0507 | 0.0515 |  |  |  | 10,000 |
| control | 50/50 | 1,000,000 | conversion / visit |  |  |  | 0.0514 | 0.0514 |  | 10,000 |
| control | 85/15 | 1,000 | visit | 0.0759 † | 0.0607 † | 0.0622 † |  |  | 0.0481 | 10,000 |
| control | 85/15 | 1,000 | conversion | 0.0664 † | 0.0283 † | 0.0278 † |  |  |  | 10,000 |
| control | 85/15 | 1,000 | conversion / visit |  |  |  | 0.0692 † | 0.0692 † |  | 10,000 |
| control | 85/15 | 10,000 | visit | 0.0535 | 0.0508 | 0.0519 |  |  | 0.0498 | 10,000 |
| control | 85/15 | 10,000 | conversion | 0.0941 † | 0.0888 † | 0.0938 † |  |  |  | 10,000 |
| control | 85/15 | 10,000 | conversion / visit |  |  |  | 0.0954 † | 0.0954 † |  | 10,000 |
| control | 85/15 | 100,000 | visit | 0.0486 | 0.0487 | 0.0503 |  |  | 0.0494 | 10,000 |
| control | 85/15 | 100,000 | conversion | 0.0554 | 0.0540 | 0.0529 |  |  |  | 10,000 |
| control | 85/15 | 100,000 | conversion / visit |  |  |  | 0.0520 | 0.0520 |  | 10,000 |
| control | 85/15 | 1,000,000 | visit | 0.0463 | 0.0492 | 0.0465 |  |  | 0.0476 | 10,000 |
| control | 85/15 | 1,000,000 | conversion | 0.0496 | 0.0476 | 0.0519 |  |  |  | 10,000 |
| control | 85/15 | 1,000,000 | conversion / visit |  |  |  | 0.0501 | 0.0501 |  | 10,000 |

Nominal rate 0.05. 99% Monte Carlo band (10,000 runs: 0.0444–0.0556; 100,000 runs: 0.0482–0.0518). † = outside the band for that run count. Degenerate runs (an arm with no events, possible only at small n) count as non-rejections.
<!-- END p1_table1_aa -->

## Peeking

Same A/A setup, but now I look at the test while it runs and stop the first time p < 0.05.
Two looks: 8.1% false positives. Five looks: 14.3%. Checking daily for four weeks: 27.2%. A
hundred looks: 37.1%. Nothing about the test changed except how often I looked.

The fixes work. Group-sequential boundaries held the rate between 4.6% and 4.9%. The always-valid
methods (mSPRT, confidence sequences) came in at 1.1% to 1.4%, which is safe but costs power.
Details are in [SEQUENTIAL.md](SEQUENTIAL.md).

![False-positive rate of naive peeking against the number of looks](../results/plots/p4_peeking_fpr_vs_looks.png)

## The result I didn't expect

I wanted a clean line like "CUPED cuts the sample you need by X%". The variance reduction is
real: 21.6% for one feature on visits, 30.4% for a LightGBM prediction built from all twelve.
Both match the squared correlation inside the control arm (22.1% and 30.4%).

But on the real treatment-versus-control comparison, the adjusted estimators need *more* users,
not fewer. Adjustment moves the estimate. The raw lift in visit rate is 1.03 points. CUPED says
0.79. CUPAC says 0.63. That's 24% and 39% lower.

The reason is in the data check I ran first. The arms aren't balanced on pre-treatment features.
The largest standardised difference is 0.049, and a classifier can pick treated users from
features alone at AUC 0.5085. Tiny, but with 14 million rows it's far outside chance. Part of
the raw difference in visits is predicted by features the ad couldn't have changed.

I don't know why. The split is 85.00% to within a handful of users, which looks like the
released file was resampled, and the features are anonymised. So I report both numbers and I
don't claim a sample-size saving from this comparison.

<!-- BEGIN p1_table2_sensitivity -->
| Metric | Estimator | ρ², control arm | Measured variance reduction (95% CI) | Mean estimate of the real effect | vs Welch | n for 80% power on the real arms (95% CI) |
|---|---|---:|---:|---:|---:|---:|
| visit | Welch | — | — | 1.0345 pp | — | 21,171 (20,752–21,617) |
| visit | CUPED (best single feature, f9) | 22.1% | 21.6% (20.1–23.1) | 0.7861 pp | -24.0% | 29,816 (29,051–30,359) |
| visit | CUPAC (12 features, 5-fold cross-fitted LightGBM) | 30.4% | 30.4% (28.9–32.0) | 0.6344 pp | -38.7% | 37,973 (37,344–38,576) |
| conversion | Welch | — | — | 0.1151 pp | — | 102,720 (101,166–104,445) |
| conversion | CUPED (best single feature, f4) | 8.0% | 7.3% (5.9–8.5) | 0.1023 pp | -11.1% | 114,524 (112,741–116,228) |
| conversion | CUPAC (12 features, 5-fold cross-fitted LightGBM) | 7.1% | 6.8% (5.6–8.0) | 0.1000 pp | -13.1% | 119,836 (117,967–121,725) |

10,000 stratified draws per sample size at the experiment's real 85/15 split; variance reduction and mean estimates are at n = 1,000,000. Variance reduction is 1 − Var(adjusted estimate)/Var(Welch estimate) across draws. At a fixed effect size the required sample scales with the variance, so the variance reduction *is* the sample-size saving.

**The last two columns do not show that saving, and that is the finding.** Covariate adjustment lowers the estimate of the real effect, because the treated and control users differ on pre-treatment features (section 3): part of the raw difference in visit rates is predicted by features alone. A smaller estimated effect needs more users to detect, which outweighs the variance reduction. The adjusted and unadjusted estimators are answering different questions on this dataset, so their sample sizes are not comparable. The variance reduction matches ρ² within the control arm, which carries most of the variance at 85/15.
<!-- END p1_table2_sensitivity -->

## What I'd still fix

CUPED's standard error doesn't match statsmodels to the 1e-8 I set. It treats θ as known, so it's
off by up to 0.4%. The A/A table says its intervals are fine. ANCOVA and Lin match to 1e-11.

The "naive ratio" column is identical to the delta method here. Each Criteo user has at most
one visit, so there's no within-user clustering for the naive formula to get wrong. The table
can't show the failure it was built to show.

> **If you only read this**
> - 120,000 A/A experiments on real users; at n ≥ 100,000 every estimator's false-positive rate is between 4.4% and 5.5%.
> - The calibration gate is reported as failed: one cell of 64 misses the band by 0.0002 at 10,000 runs, a different one by 0.0001 at 100,000.
> - Below a few hundred events in the smaller arm, Welch is wrong in both directions: 1.4% at n = 1,000, 9.4% at 85/15 with n = 10,000.
> - Variance reduction is 21.6% (CUPED) and 30.4% (CUPAC) on visits, matching ρ² in the control arm.
> - Criteo's arms differ on pre-treatment features, so adjustment lowers the estimated lift by 24–39%. Both estimates are reported.
