# P6 findings (Criteo test buckets 700-999)

## 1. Can 4,197,283 test users separate the learners?

Qini coefficient with its 95% bucket-bootstrap interval:

- T-learner: 0.0873 (0.0813, 0.0929)
- Transformed outcome: 0.0910 (0.0854, 0.0966)
- X-learner: 0.0907 (0.0851, 0.0959)
- DR-learner: 0.0897 (0.0841, 0.0959)
- Causal forest: 0.0858 (0.0801, 0.0912)
- Random targeting: 0.0019 (-0.0016, 0.0055)

No two fitted learners have disjoint Qini intervals.
Intervals entirely above random targeting's: T-learner, Transformed outcome, X-learner, DR-learner, Causal forest (5 of 5).

Best learner by Qini: Transformed outcome. Paired bootstrap of the Qini difference Transformed outcome minus T-learner: +0.0037 (95% CI -0.0021, +0.0097), which includes zero.
The paired interval uses the same 1,000 bucket resamples for both learners, so it is the one to read for a comparison; overlap of two separate intervals is a weaker test.

Paired Qini differences against the T-learner:

- Transformed outcome minus T-learner: +0.0037 (95% CI -0.0021, +0.0097)
- X-learner minus T-learner: +0.0034 (95% CI -0.0017, +0.0081)
- DR-learner minus T-learner: +0.0023 (95% CI -0.0027, +0.0074)
- Causal forest minus T-learner: -0.0015 (95% CI -0.0069, +0.0041)

## 2. Do Qini, AUUC and policy value rank the learners the same way?

- By Qini: TO (0.0910) > X (0.0907) > DR (0.0897) > T (0.0873) > CF (0.0858)
- By AUUC: TO (0.0356) > X (0.0355) > DR (0.0351) > T (0.0342) > CF (0.0336)
- By policy value (top 20%), visits per 1,000 users: TO (48.09) > X (48.06) > DR (48.05) > CF (48.04) > T (47.94)

The orders differ:

- Qini vs AUUC: same order.
- Qini vs policy value (top 20%): T is #4 by Qini and #5 by policy value (top 20%); CF is #5 by Qini and #4 by policy value (top 20%).

Paired intervals for the pairs whose order flips between metrics:

- T minus CF: Qini +0.0015 (-0.0041, +0.0069); AUUC +0.0006 (-0.0017, +0.0027); policy value (top 20%) -0.10 (-0.38, +0.18)

Qini and AUUC integrate over every targeting depth; the policy value looks at one depth (20%). A learner can order the top fifth well and the rest poorly, or the reverse, so the three need not agree.
