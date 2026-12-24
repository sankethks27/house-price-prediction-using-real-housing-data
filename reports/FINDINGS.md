# House price prediction — Findings

2,930 real historical individual residential sales (82 fields, 2006–2010), with all records eligible. Develop on 2,589 sales (2006–2009); reserve 341 later sales (2010). Construct 35 features from 36 curated raw fields; no parcel leakage.

## Model comparison
| Candidate | Mean rolling CV MAE (USD) |
|---|---:|
| Log-target gradient boosting | 16,206 |
| Gradient boosting depth 3 | 16,367 |
| Gradient boosting depth 2 | 16,852 |
| Random forest leaf 2 | 16,865 |
| Random forest leaf 5 | 17,487 |
| Ridge alpha 10 | 17,946 |
| Ridge alpha 1 | 18,327 |
| Linear regression | 18,551 |
| Median baseline | 56,252 |

Select log-target gradient boosting (250 estimators, depth 3, learning rate .05, Huber loss) with lowest mean validation MAE in the prespecified comparison. CV MAE SD $1,570. Test data did not select the model.

## Held-out evaluation
| Metric | Selected | Median baseline |
|---|---:|---:|
| MAE USD | 15,100.45 | 52,386.28 |
| RMSE USD | 22,268.40 | 75,343.70 |
| R² | 0.9107 | -0.0222 |
| Median absolute error USD | 10,365.67 | 36,500.00 |
| Mean prediction minus actual USD | -2,444.21 | -11,097.60 |
| Predictions within 10% | 68.91% | 20.82% |

The model reduces MAE 71.17% versus baseline. R² is not an accuracy percentage. Overall slight underprediction does not mean all predictions are low.

## Error profile
| Actual price band | Test sales | MAE USD | Bias (prediction − actual) USD |
|---|---:|---:|---:|
| Under $100k | 35 | 17,532 | +12,927 |
| $100k–under $200k | 214 | 11,457 | -896 |
| $200k–under $300k | 72 | 18,457 | -7,746 |
| $300k+ | 20 | 37,746 | -26,821 |

High-end errors are large and low-end prices are overpredicted on average. The upper band has only 20 observations. These describe the held-out sample, not the whole market. Large residuals should be inspected but no model re-tuning on these rows.

## Interpretation
Five-repeat post-evaluation permutation importance ranks overall quality and above-ground living area highest (each raises MAE about $11.4k when shuffled), followed by property age (~$5.2k) and total basement area. These are conditional model reliance estimates, not price premiums or causal effects. Correlated attributes may share information.

## Responsible scope
The model uses nominal historic USD sales in one Iowa market. No present-day prices, India-wide performance, appraisal reliability, causal effect, calibrated uncertainty, fairness assessment, or suitability for lending is shown. Source feature timestamps are not verified; impossible ages are set missing. Use the historical scoring script on compatible examples only. The bundled first ten actual holdout inputs exclude the target. Small subgroup counts and the finite model candidate grid limit generalization.
