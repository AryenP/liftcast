### Hillstrom: does the e-mail effect on visit rate differ between segments?

Classic hypothesis: women's e-mail works better for past buyers of women's merchandise. The women's e-mail changed visit rate by +7.31 pp among customers who had bought women's merchandise and by +1.11 pp among those who had not: a difference of +6.20 pp (95% CI +4.95 to +7.46; p <0.0001, Holm-adjusted across 6 pre-specified tests p <0.0001). The data support the hypothesis.
None of the other 5 pre-specified interaction tests found a difference after Holm adjustment.
Mens E-Mail, customers ranked by a cross-fitted uplift model: observed uplift was +8.30 pp (95% CI +6.84 to +9.76) in the lowest predicted quintile and +10.12 pp (+8.47 to +11.78) in the highest, a gap of +1.83 pp.
Womens E-Mail, customers ranked by a cross-fitted uplift model: observed uplift was +2.46 pp (95% CI +1.03 to +3.89) in the lowest predicted quintile and +7.20 pp (+5.69 to +8.71) in the highest, a gap of +4.74 pp.

#### Pre-specified interaction tests (Holm-adjusted)

| Question | Arm | Group A | Group B | Effect A | Effect B | Difference | CI | p | Holm p | Differs |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Women's e-mail works better for past buyers of women's merchandise | Womens E-Mail | Bought women's merchandise | Did not buy women's merchandise | +7.31 pp | +1.11 pp | +6.20 pp | +4.95 to +7.46 | <0.0001 | <0.0001 | yes |
| Men's e-mail works better for past buyers of men's merchandise | Mens E-Mail | Bought men's merchandise | Did not buy men's merchandise | +8.16 pp | +7.06 pp | +1.10 pp | -0.23 to +2.42 | 0.1039 | 0.5195 | no |
| Women's e-mail effect differs for new customers | Womens E-Mail | New customer in past year | Established customer | +5.04 pp | +4.01 pp | +1.03 pp | -0.24 to +2.29 | 0.1108 | 0.5195 | no |
| Men's e-mail effect differs for new customers | Mens E-Mail | New customer in past year | Established customer | +7.53 pp | +7.78 pp | -0.25 pp | -1.58 to +1.07 | 0.7082 | 1.0000 | no |
| Women's e-mail effect differs between web and phone buyers | Womens E-Mail | Purchased via web | Purchased via phone | +4.57 pp | +4.46 pp | +0.10 pp | -1.23 to +1.44 | 0.8780 | 1.0000 | no |
| Men's e-mail effect differs between web and phone buyers | Mens E-Mail | Purchased via web | Purchased via phone | +7.56 pp | +7.56 pp | -0.00 pp | -1.40 to +1.40 | 0.9954 | 1.0000 | no |

#### Effect within each segment (Welch, unadjusted intervals)

| Segment | Arm | n control | n treatment | Control | Treatment | Effect | CI |
|---|---|---:|---:|---:|---:|---:|---:|
| Bought women's merchandise | Mens E-Mail | 11,668 | 11,749 | 11.14% | 19.40% | +8.26 pp | +7.34 to +9.17 |
| Bought women's merchandise | Womens E-Mail | 11,668 | 11,765 | 11.14% | 18.45% | +7.31 pp | +6.41 to +8.22 |
| Did not buy women's merchandise | Mens E-Mail | 9,638 | 9,558 | 9.98% | 16.90% | +6.92 pp | +5.96 to +7.88 |
| Did not buy women's merchandise | Womens E-Mail | 9,638 | 9,622 | 9.98% | 11.09% | +1.11 pp | +0.24 to +1.97 |
| Bought men's merchandise | Mens E-Mail | 11,787 | 11,739 | 11.45% | 19.61% | +8.16 pp | +7.24 to +9.08 |
| Bought men's merchandise | Womens E-Mail | 11,787 | 11,740 | 11.45% | 13.63% | +2.18 pp | +1.33 to +3.02 |
| Did not buy men's merchandise | Mens E-Mail | 9,519 | 9,568 | 9.58% | 16.64% | +7.06 pp | +6.11 to +8.01 |
| Did not buy men's merchandise | Womens E-Mail | 9,519 | 9,647 | 9.58% | 16.98% | +7.40 pp | +6.44 to +8.35 |
| New customer in past year | Mens E-Mail | 10,695 | 10,686 | 7.88% | 15.41% | +7.53 pp | +6.68 to +8.38 |
| New customer in past year | Womens E-Mail | 10,695 | 10,763 | 7.88% | 12.92% | +5.04 pp | +4.23 to +5.86 |
| Established customer | Mens E-Mail | 10,611 | 10,621 | 13.37% | 21.16% | +7.78 pp | +6.77 to +8.79 |
| Established customer | Womens E-Mail | 10,611 | 10,624 | 13.37% | 17.39% | +4.01 pp | +3.04 to +4.98 |
| Purchased via web | Mens E-Mail | 9,373 | 9,490 | 11.89% | 19.44% | +7.56 pp | +6.53 to +8.59 |
| Purchased via web | Womens E-Mail | 9,373 | 9,354 | 11.89% | 16.45% | +4.57 pp | +3.57 to +5.56 |
| Purchased via phone | Mens E-Mail | 9,327 | 9,240 | 8.72% | 16.28% | +7.56 pp | +6.61 to +8.51 |
| Purchased via phone | Womens E-Mail | 9,327 | 9,454 | 8.72% | 13.18% | +4.46 pp | +3.57 to +5.35 |
| Purchased via both | Mens E-Mail | 2,606 | 2,577 | 12.85% | 21.15% | +8.29 pp | +6.26 to +10.33 |
| Purchased via both | Womens E-Mail | 2,606 | 2,579 | 12.85% | 17.56% | +4.71 pp | +2.76 to +6.66 |

#### Cross-fitted T-learner: observed uplift by quintile of predicted uplift

T-learner: one LightGBM classifier per arm, 5-fold cross-fitted so each customer is scored by models that never saw them. Customers in each e-mail-versus-control pair are split into quintiles of predicted uplift (1 = lowest); observed uplift is the Welch difference in visit rate within the quintile.

| Arm | Quintile | Customers | Predicted uplift | Observed uplift | CI |
|---|---:|---:|---:|---:|---:|
| Mens E-Mail | 1 | 8,523 | +3.75 pp | +8.30 pp | +6.84 to +9.76 |
| Mens E-Mail | 2 | 8,523 | +5.78 pp | +6.27 pp | +4.92 to +7.62 |
| Mens E-Mail | 3 | 8,522 | +7.06 pp | +7.44 pp | +6.01 to +8.86 |
| Mens E-Mail | 4 | 8,523 | +8.68 pp | +6.05 pp | +4.55 to +7.55 |
| Mens E-Mail | 5 | 8,522 | +12.75 pp | +10.12 pp | +8.47 to +11.78 |
| Womens E-Mail | 1 | 8,539 | -0.99 pp | +2.46 pp | +1.03 to +3.89 |
| Womens E-Mail | 2 | 8,539 | +1.87 pp | +0.74 pp | -0.55 to +2.02 |
| Womens E-Mail | 3 | 8,538 | +4.43 pp | +4.01 pp | +2.60 to +5.43 |
| Womens E-Mail | 4 | 8,539 | +7.13 pp | +8.09 pp | +6.67 to +9.51 |
| Womens E-Mail | 5 | 8,538 | +10.29 pp | +7.20 pp | +5.69 to +8.71 |
