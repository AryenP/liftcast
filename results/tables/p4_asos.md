# ASOS replay: sequential methods on real experiment checkpoints

> The ASOS Digital Experiments Dataset is, per its authors, not representative of ASOS.com's overall business operations or experimentation programme.

381 experiment x variant x metric comparisons from 78 experiments (15 of 396 comparisons and 787 of 24153 checkpoints dropped for missing or zero variance). The fixed-horizon z-test at the last checkpoint rejects in 105 of them; naive peeking rejects at some checkpoint in 225. Significance is two-sided, so a "win" is a significant difference in either direction.

| Method | Rejects | Agrees with final t-test | Median days to decision (both reject) | Median experiment length, same comparisons | Naive wins not confirmed |
|---|---|---|---|---|---|
| Naive peeking (p < 0.05 at any checkpoint) | 225 | 261/381 (68.5%) | 7.5 (n=105) | 43.5 | 0 of 225 |
| GST O'Brien-Fleming spending, 5 looks | 116 | 362/381 (95.0%) | 23.5 (n=101) | 42 | 109 of 225 |
| GST Pocock spending, 5 looks | 100 | 340/381 (89.2%) | 16.75 (n=82) | 43.5 | 125 of 225 |
| GST O'Brien-Fleming spending, every checkpoint | 142 | 334/381 (87.7%) | 20 (n=100) | 43.5 | 83 of 225 |
| GST Pocock spending, every checkpoint | 139 | 317/381 (83.2%) | 11.5 (n=90) | 43.5 | 86 of 225 |
| mSPRT | 97 | 317/381 (83.2%) | 8 (n=69) | 42 | 128 of 225 |
| Asymptotic confidence sequence | 105 | 319/381 (83.7%) | 12 (n=74) | 42 | 120 of 225 |

Design assumption: the sample size at the last checkpoint is taken as the planned maximum (alpha-spending fraction, mSPRT design MDE with the first-checkpoint variance, confidence-sequence t*). No parameter was tuned on these data.

Source: Liu, Kapadia, Hu, Alves & Alzueta (2021), Datasets for Online Controlled Experiments, NeurIPS Datasets and Benchmarks, arXiv:2111.10198; CC BY 4.0.
