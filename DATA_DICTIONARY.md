# Data dictionary — Ames Housing

The package's comprehensive documentation of all 82 original fields is included as data/ames_raw_documentation.Rd. Original labels are case sensitive and include spaces and slashes. Monetary values are nominal historical USD; areas in square feet unless otherwise indicated.

## Target and lineage
| Field | Meaning |
|---|---|
| SalePrice | Recorded individual residential sale price, USD; continuous target |
| Order | Unique observation number, for joining predictions only |
| PID | Unique source parcel ID; preserve leading zero; excluded from predictors |
| split | Added development (2006–2009) / test (2010) marker |

## Raw model input fields — 36
Copy prediction_input_example.csv for the exact schema. The 22 numeric fields are:
| Numeric field | Meaning |
|---|---|
| Lot Frontage | Street frontage, feet |
| Lot Area | Lot area, sq ft |
| Overall Qual | Overall material/finish quality, ordinal 1–10 |
| Overall Cond | Overall condition, ordinal 1–10 |
| Year Built | Construction year |
| Year Remod/Add | Remodel/addition year; equal to built if no remodel recorded |
| Yr Sold | Historical valuation year, 2006–2010 |
| Gr Liv Area | Above-ground living space |
| Total Bsmt SF | Total basement area |
| 1st Flr SF | First floor area |
| 2nd Flr SF | Second floor area |
| Full Bath | Above-ground full baths |
| Half Bath | Above-ground half baths |
| Bsmt Full Bath | Basement full baths |
| Bsmt Half Bath | Basement half baths |
| Bedroom AbvGr | Above-ground bedrooms |
| TotRms AbvGrd | Above-ground room count excluding bathrooms |
| Fireplaces | Number of fireplaces |
| Garage Cars | Garage car capacity |
| Garage Area | Garage area |
| Wood Deck SF | Wood deck area |
| Open Porch SF | Open porch area |

The 14 categorical fields are:
| Categorical field | Meaning |
|---|---|
| MS SubClass | Dwelling class code; preserve zero padding, e.g. 020 |
| MS Zoning | General zoning |
| Neighborhood | Ames geographic neighborhood code |
| Bldg Type | Building/dwelling type |
| House Style | Dwelling style |
| Lot Shape | Property lot shape |
| Exter Qual | Exterior material quality |
| Foundation | Foundation type |
| Bsmt Qual | Basement quality/height; source NA may indicate absence |
| Kitchen Qual | Kitchen quality |
| Heating QC | Heating quality/condition |
| Central Air | Central AC indicator |
| Garage Type | Garage location/type; source NA may indicate absence |
| Garage Finish | Garage interior finish; source NA may indicate absence |

## Model feature construction
19 retained raw numeric fields (exclude the three year fields), derived age_at_sale = Yr Sold − Year Built and years_since_remodel = Yr Sold − Year Remod/Add, and 14 categorical fields = 35 features. Negative derived ages become missing. The fold-fitted pipeline adds numeric imputation/missing indicators and standardized values plus one-hot encodings for categories. Missing category is encoded separately; structural absence vs unknown cannot always be distinguished. No identifiers, sale price, sale condition or sale type in the model.

## Main outputs
- modeling_transactions.csv: source ID, parcel ID, split, target and selected raw inputs (2,930 records).
- development_transactions.csv and test_transactions.csv: respective time splits including target and lineage (2,589 / 341).
- prediction_input_example.csv: ten genuine holdout rows, no target or PID.
- raw_missingness.csv: column, missing count and percent. feature_missingness.csv: engineered feature, kind and development missing count/share.
- split_by_year.csv: sale year and row count. development_* files: price statistics, neighborhood and quality counts/medians, Spearman correlations.
- model_comparison.csv: name, algorithm kind, mean/std validation MAE, mean RMSE, mean R², folds and selected flag.
- cv_fold_metrics.csv: candidate, year, training/validation row counts, MAE, RMSE, R², median AE, bias and within-10% fraction.
- cv_predictions.csv: candidate / year / source Order / actual and predicted USD, strictly out-of-fold.
- test_predictions.csv: Order, neighborhood, quality, living area, sale year, actual USD, predicted USD, median baseline USD, residual (actual minus prediction), absolute error, absolute percentage error (%), actual price band.
- test_errors_by_*: group, n, mean actual price, MAE, bias (predicted minus actual), RMSE.
- largest_test_errors.csv: 15 greatest absolute errors from held-out sales.
- permutation_importance.csv: engineered feature, MAE increase after shuffling, repeat SD (USD).
- prediction_output_example.csv: Order and predicted_sale_price_usd.
- data_quality.json: source counts, anomalies, split, archive/CSV SHA.
- model_metrics.json: selection and held-out model/baseline metrics; model_metadata.json: saved model digest, feature schema, version and scope.
