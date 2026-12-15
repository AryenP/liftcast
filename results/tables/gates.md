| Gate | Checks that | Verdict | Evidence |
|---|---|:--:|---|
| G1 | Criteo matches its published statistics | pass | 13,979,592 rows, visit 4.70%, conversion 0.29%; SRM p = 0.999; max covariate SMD 0.049 (imbalance, see section 3) |
| G2 | Our WRMSSE reproduces the M5 winner's published 0.520 | pass | ours 0.520438, reference scorer 0.520438 |
| G3 | Estimators match statsmodels HC2 (1e-8) and a bootstrap (2%) | FAIL | outside tolerance: cuped se (largest relative difference 3.9e-03); everything else passes |
| G4 | A/A false-positive rate inside the 99% band at n ≥ 100k; p-values uniform | FAIL | 10,000 runs: 63/64 cells in band (range 0.0442–0.0554); 100,000 runs: 15/16 cells in band (range 0.0481–0.0505); KS uniformity never rejected |
| G5 | Simulated Welch power equals the analytic formula within Monte Carlo error | FAIL | 5/10 cells agree; misses are rare-event, small-arm cells |
| G6 | Every look at the M5 evaluation window is logged | not run | no model has been scored on it |
| G7 | Sequential boundaries match published values; valid methods keep FPR ≤ 5.56% | pass | 10 boundaries within 5e-4 of Jennison & Turnbull; FPR 0.0105–0.0485 |
| G8 | Bridge estimators: coverage and FPR inside the Monte Carlo band | pass | coverage 94.98–95.78%, FPR 4.21–5.00% over 30,000 runs |
| G9 | Qini and AUUC match scikit-uplift | not run | uplift phase not completed |
| G10 | Forecast interval coverage is measured, not assumed | not run |  |
| G11 | Preregistration committed before the confirmatory data is read | not run | Upworthy phase not completed; the confirmatory file has never been downloaded |
| G12 | Every backend returns the same p-values for the same assignments | not run |  |
