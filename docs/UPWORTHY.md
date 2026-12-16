# The winner's curse in 17,698 headline tests

When an editor picks the best of several headlines, the measured lift of the winner is about
twice what a fresh sample of the same traffic shows. An empirical-Bayes posterior mean predicts
the fresh measurement with 38.0% less squared error (95% CI 36.9% to 38.9%). That was the
preregistered primary outcome, run once on data that had not been looked at.

## Data and design

The Upworthy Research Archive (Matias, Munger, Aubin Le Quere and Ebersole, 2021) holds the
headline tests Upworthy ran from 2013 to 2015. Each test showed several packages (a headline
and an image) to random visitors and counted clicks. The archive's authors split it into an
exploratory and a confirmatory set for analyses like this one.

The plan was fixed in [PREREGISTRATION.md](PREREGISTRATION.md) using only the exploratory
set, committed and pushed in `39cc6f6`. The loader downloads the confirmatory file only after
it has checked that this commit is on `origin/main` (gate G11). The file arrived 15 seconds
after the push, and the confirmatory script ran once.

**Effect.** Each package's click rate against the pooled other packages of the same test, as a
log-odds difference with its standard error. Comparing a package with a pool that excludes it
keeps the two sides independent.

**An independent replication from one experiment.** Each package's impressions are split at
random into two halves, and its clicks are split between them with the hypergeometric
distribution. Given the true click rate, the two halves are independent binomial samples. The
winner of each test is picked on half A and measured again on half B. Twenty splits, seeds 0 to
19.

**Shrinkage.** A prior for the true effects is fitted to all half-A estimates by maximum
marginal likelihood (deconvolution). The posterior mean of a winner's effect is its prediction
of the half-B lift. Four prior families were fitted; the preregistered primary is a zero-centred
two-component scale mixture of normals, chosen on the exploratory set.

## Results on the confirmatory set

<!-- BEGIN p8_confirmatory -->
Upworthy, confirmatory set: 17,698 tests, 85,089 packages after exclusions (from 22,743 tests). 20 thinning repetitions, bootstrap over tests (1,000 replicates). Lifts are log-odds of click rate against the other packages of the same test.

| Predictor of the winner's true lift | MSE against half B | MSE reduction vs naive | Bias (prediction − half B) | 90% interval coverage | Held-out log-density |
|---|---:|---:|---:|---:|---:|
| Naive (half-A lift) | 0.20130 (0.19801–0.20433) | — | +0.2472 (+0.2445 to +0.2498) | 86.7% | — |
| Empirical Bayes, normal prior | 0.12780 (0.12540–0.13016) | 36.5% (35.4 to 37.5) | +0.0142 (+0.0110 to +0.0173) | 88.8% | -0.2901 |
| Empirical Bayes, student t prior | 0.12507 (0.12276–0.12731) | 37.9% (36.8 to 38.8) | +0.0102 (+0.0072 to +0.0129) | 89.9% | -0.2830 |
| Empirical Bayes, scale mixture prior | 0.12480 (0.12245–0.12707) | 38.0% (36.9 to 38.9) | +0.0029 (-0.0000 to +0.0056) | 90.5% | -0.2832 |
| Empirical Bayes, npmle prior | 0.12475 (0.12241–0.12694) | 38.0% (37.0 to 38.9) | +0.0135 (+0.0106 to +0.0162) | 90.5% | -0.2833 |

Half B is itself noisy: the mean squared standard error of a winner's half-B lift is 0.08495, which is included in every MSE above and is the same for every predictor.

| Decision rule | Share of tests shipped | Mean half-B lift of what was shipped |
|---|---:|---:|
| Ship every test's winner | 100.0% (100.0–100.0) | +0.2195 (+0.2151 to +0.2237) |
| Ship if p < 0.05 | 41.3% (40.8–41.8) | +0.3590 (+0.3531 to +0.3644) |
| Ship if posterior mean > 0 (normal) | 100.0% (100.0–100.0) | +0.2195 (+0.2152 to +0.2237) |
| Ship if posterior mean > 0 (student t) | 100.0% (100.0–100.0) | +0.2195 (+0.2152 to +0.2237) |
| Ship if posterior mean > 0 (scale mixture) | 100.0% (100.0–100.0) | +0.2195 (+0.2151 to +0.2237) |
| Ship if posterior mean > 0 (npmle) | 100.0% (100.0–100.0) | +0.2195 (+0.2152 to +0.2237) |
| Ship if P(lift > 0) > 0.95 (normal) | 32.0% (31.5–32.5) | +0.3758 (+0.3694 to +0.3823) |
| Ship if P(lift > 0) > 0.95 (student t) | 28.0% (27.5–28.5) | +0.3947 (+0.3880 to +0.4019) |
| Ship if P(lift > 0) > 0.95 (scale mixture) | 23.9% (23.5–24.3) | +0.4174 (+0.4102 to +0.4252) |
| Ship if P(lift > 0) > 0.95 (npmle) | 23.2% (22.8–23.6) | +0.4246 (+0.4172 to +0.4324) |
<!-- END p8_confirmatory -->

**The curse is large.** A winner's half-A lift exceeds its own half-B lift by 0.247 on the
log-odds scale (95% CI 0.245 to 0.250). The half-B lift of winners averages 0.220, so the
first measurement is a little over twice the second.

**Shrinkage removes it.** The scale-mixture posterior mean has a bias of +0.003 (-0.000 to
+0.006) and its 90% predictive intervals cover 90.5% of half-B lifts, against 86.7% for the
naive interval. The 38.0% reduction in squared error understates the gain, because half B is
noisy too. Its noise variance (0.085) is part of both errors. Subtracting it, the error against
the true lift falls from about 0.116 to 0.040, roughly two thirds. That figure is derived from
the measured values in the table, not measured directly.

**The prior's shape matters less than having one.** The normal prior is worse than the three
heavy-tailed priors on every column, which is the evidence that headline effects have heavier
tails than a normal. The Student-t, scale-mixture and nonparametric priors are within noise of
each other on squared error.

**Decision rules.** Shipping only when the posterior probability of a positive effect exceeds
0.95 ships 23.9% of tests, and what it ships has a mean half-B lift of 0.417. The usual
"p < 0.05" rule ships 41.3% with 0.359. Shipping every winner gives 0.220 on average, and
it still gives the most total lift, because a winner's shrunk effect is almost never negative.
A stricter rule only pays when shipping a change has a cost.

The exploratory set gave the same picture: a 39.3% reduction (37.7% to 40.8%) for the scale
mixture on 3,802 tests ([table](../results/tables/p8_exploratory.md)).

The two figures below are drawn from the first of the 20 thinning repetitions. The fitted priors
are narrower than the histogram of half-A estimates because they describe the true lifts, not
the noisy estimates; the Student-t prior convolved with each package's noise reproduces the
histogram. In the second figure every point is a test's winner: its half-A lift against its
half-B lift, with the two means marked (0.467 against 0.221 in this repetition; the recorded
gap over all 20 repetitions is 0.247).

![Half-A lift estimates with the fitted priors](../results/plots/p8_effect_distribution.png)

![Winners' half-A lift against half-B lift](../results/plots/p8_winners_curse.png)

## Limits

- Thinning halves the traffic. The winner's curse measured here is that of a test with half the
  real sample, and at full traffic it is smaller.
- The prior treats packages as exchangeable. Packages of one test share a comparator, so their
  lifts are negatively correlated. The bootstrap over tests accounts for this in the intervals;
  the prior fit does not.
- Click-through rates near 1% make log-odds lifts approximately relative lifts. Nothing is
  claimed on the absolute scale.
- Not done: a bandit-versus-A/B regret simulation driven by the fitted prior.

Reproduce: `make p8` runs both stages. The confirmatory stage needs the preregistration commit
on `origin/main` and a network connection to fetch the file from OSF.
