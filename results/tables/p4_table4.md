# Table 4. Sequential testing: validity, power, expected sample size, and real experiments

| Method | FPR 100 looks (10k A/A) | FPR 28 daily looks | Power at real effect | ESS / fixed-n | ASOS: agrees with final t-test | ASOS: median days to decision |
|---|---|---|---|---|---|---|
| Naive peeking (p < 0.05 at any look) | 0.3706 [0.3611, 0.3802] | 0.2723 [0.2636, 0.2811] | 1.000 (0.899) | 0.134 (0.364) | 68.5% (261/381) | 7.5 |
| Fixed horizon (final look only) | 0.0487 [0.0446, 0.0531] | 0.0487 [0.0446, 0.0531] | 1.000 (0.781) | 1.000 (1.000) | n/a | n/a |
| GST O'Brien-Fleming, 5 looks | 0.0485 [0.0444, 0.0529] | 0.0485 [0.0444, 0.0529] | 0.999 (0.770) | 0.503 (0.809) | 95.0% (362/381) | 23.5 |
| GST Pocock, 5 looks | 0.0473 [0.0432, 0.0516] | 0.0473 [0.0432, 0.0516] | 0.999 (0.687) | 0.347 (0.717) | 89.2% (340/381) | 16.75 |
| GST O'Brien-Fleming spending, every look | 0.0471 [0.0430, 0.0514] | 0.0469 [0.0428, 0.0512] | 0.999 (0.752) | 0.400 (0.735) | 87.7% (334/381) | 20 |
| GST Pocock spending, every look | 0.0462 [0.0422, 0.0505] | 0.0466 [0.0426, 0.0509] | 0.999 (0.669) | 0.288 (0.686) | 83.2% (317/381) | 11.5 |
| mSPRT | 0.0140 [0.0118, 0.0165] | 0.0105 [0.0086, 0.0127] | 0.992 (0.500) | 0.373 (0.800) | 83.2% (317/381) | 8 |
| Asymptotic confidence sequence | 0.0141 [0.0119, 0.0166] | 0.0105 [0.0086, 0.0127] | 0.992 (0.502) | 0.365 (0.796) | 83.7% (319/381) | 12 |
| mSPRT on CUPED-adjusted effect | n/a | n/a | 0.999 (0.625) | 0.305 (0.731) | n/a | n/a |

- FPR: share of 10,000 A/A experiments (seeds 0-9999) on the 2,096,937 Criteo control users, random arrival order, 50/50 assignment, metric = visit, that reject at any look; brackets are exact binomial 95% intervals. Gate G7b requires every valid method to be at or below 0.0556. The 5-look designs analyse at 20/40/60/80/100% of n with the classic boundaries regardless of the monitoring schedule, so their two FPR columns are the same runs. The CUPED row has no A/A column: it was only run in the power simulation, where its null rejection rate is 0.0157.
- Power and ESS: 10,000 runs of n = 43,140 users (the fixed-horizon sample size for 80% power at half the real effect), monitored at 100 looks, with the real Criteo visit effect (+0.010342 absolute) injected; the value in parentheses is for half that effect. ESS is the mean stopping time as a fraction of n, counting runs that never reject as n.
- ASOS: 381 experiment x variant x metric comparisons replayed over their real checkpoints. Agreement is with the two-sided z-test at the last checkpoint; days to decision is the median over comparisons that both the method and that test reject. The ASOS 5-look designs use alpha spending at the first checkpoints reaching 20/40/60/80/100% of the final sample size. Details in `p4_asos.md`.
- The ASOS Digital Experiments Dataset is, per its authors, not representative of ASOS.com's overall business operations or experimentation programme. Source: Liu, Kapadia, Hu, Alves & Alzueta (2021), Datasets for Online Controlled Experiments, NeurIPS Datasets and Benchmarks, arXiv:2111.10198; CC BY 4.0.
