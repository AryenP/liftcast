# Preregistration: shrinking the winners of Upworthy headline tests

Written after analysing the exploratory set only, and committed and pushed before the
confirmatory set was downloaded. `liftcast.data.upworthy.load_confirmatory` refuses to read the
confirmatory file until this document is in a commit on `origin/main`, and
`scripts/p8_upworthy.py --stage confirmatory` is the only code path that calls it.

## Question

When a team ships the best-looking headline of each test, how much does the measured lift of
that headline overstate its true lift, and does an empirical-Bayes posterior mean predict the
true lift better than the raw estimate?

## Data

The Upworthy Research Archive (Matias, Munger, Aubin Le Quere and Ebersole, 2021). A test
compares several packages (headline and image) on click rate. The archive is split by its
authors into an exploratory set and a confirmatory set for exactly this purpose.

Exclusions remove whole tests, use full counts only, and are fixed in
`liftcast.data.upworthy.apply_exclusions`:

1. any package created from 25 June 2013 to 10 January 2014, or flagged `problem` by the
   archive (randomisation was unreliable in that period);
2. any package with fewer than 1,000 impressions;
3. a chi-square test of equal allocation across packages with p < 0.001;
4. fewer than two packages.

On the exploratory set these rules keep 3,802 of 4,873 tests (18,292 packages).

## Method, fixed

- **Effect.** Each package's click rate against the pooled other packages of its test, as a
  log-odds difference with a 1/2 continuity correction, and its standard error
  (`liftcast.exp.eb.package_effects`).
- **Independent truth without replications.** Each package's impressions and clicks are thinned
  into two independent halves (half A size Binomial(n, 1/2), clicks hypergeometric). Seeds 0 to
  19, one per repetition, rows sorted as the loader returns them.
- **Selection.** In each test the winner is the package with the largest half-A lift.
- **Naive prediction.** The winner's half-A lift.
- **Empirical-Bayes prediction.** The posterior mean of the winner's lift, with the prior fitted
  by maximum marginal likelihood on the half-A lifts of all packages in the same set. The
  confirmatory prior is fitted on confirmatory half-A data; nothing fitted on the exploratory
  set is carried over except the choice of family.
- **Target.** The same package's half-B lift.
- **Uncertainty.** Metrics are averaged over the 20 repetitions within a test, then a bootstrap
  over tests (1,000 replicates, seed 7) gives 95% percentile intervals.

## Prior family, chosen on the exploratory set

Primary: a **zero-centred two-component scale mixture of normals**.

Exploratory results that led to the choice (`results/tables/p8_exploratory.md`):

| Predictor | Winner MSE against half B | Bias | 90% interval coverage | Held-out log-density |
|---|---:|---:|---:|---:|
| Naive | 0.20390 | +0.2515 | 86.6% | n/a |
| Normal prior | 0.12688 | +0.0152 | 88.6% | -0.2880 |
| Student-t prior | 0.12409 | +0.0104 | 89.9% | -0.2813 |
| Scale mixture | 0.12382 | +0.0028 | 90.5% | -0.2815 |
| Nonparametric (grid) | 0.12390 | +0.0148 | 90.5% | -0.2820 |

The three heavy-tailed families are within noise of each other on MSE. The scale mixture is
chosen because its winner bias is the only one whose interval includes zero, its interval
coverage is closest to nominal, and it has two interpretable parameters. The normal prior is
clearly worse on every column, which is the evidence here that the effect distribution has
heavier tails than a normal.

## Primary outcome and decision rule

Ratio of the mean squared error of the scale-mixture posterior mean to that of the naive
estimate, for predicting the half-B lift of half-A winners, on the confirmatory set.

- **Supported** if the upper end of the 95% bootstrap interval of the ratio is below 1.
- **Not supported** otherwise. Either result is reported.

Half-B lifts are noisy, and that noise enters both mean squared errors equally. The ratio
therefore understates the reduction in error against the true lift. The mean half-B noise
variance is reported so a reader can subtract it.

## Secondary outcomes

1. Bias of naive winners: mean of (half-A lift minus half-B lift) for winners. Expected
   positive.
2. Coverage of 90% posterior-predictive intervals for the half-B lift (scale mixture), and of
   the naive normal interval.
3. The same primary and secondary metrics for the normal, Student-t and nonparametric priors,
   reported for all four families whatever they show.
4. Decision rules, compared by the share of tests shipped and the mean half-B lift of what is
   shipped: ship every winner; ship if two-sided p < 0.05; ship if posterior
   P(lift > 0) > 0.95; ship if posterior mean > 0. On the exploratory set the last rule ships
   every winner (a winner's posterior mean was never negative), so it is expected to coincide
   with "ship every winner".

## What would count as a deviation

Any change to the exclusions, the effect definition, the seeds, the number of repetitions, the
families fitted, or the primary outcome after this commit. The confirmatory script is run once.
If it has to be rerun (a crash, a bug), the reason and both sets of output are reported in
`docs/UPWORTHY.md`.

## Known limits, stated in advance

- Thinning halves the traffic, so the winner's curse measured here is that of a test with half
  the real sample. The curse at full traffic is smaller.
- The prior treats packages as exchangeable. Packages in one test share a comparator, so their
  lifts are negatively correlated within a test; the bootstrap over tests accounts for this in
  the intervals but the prior fit does not.
- Log-odds lifts of click rates near 1% are approximately relative lifts. No claim is made on
  the absolute scale.
