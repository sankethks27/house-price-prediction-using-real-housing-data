# Methodology and validation

## Scope and audit
Historical nominal USD sale prices for individual Ames, Iowa residential sales 2006–2010. Source ames_raw from the original versioned CRAN package (see attribution). Convert 2,930 rows and 82 fields to CSV using pyreadr. All 2,930 have unique parcel IDs and positive targets; none are exact duplicates. Source has 1 post-sale built-year and 3 post-sale remodel-year rows. Mask corresponding negative derived ages as missing; retain all transaction rows. No target-dependent outlier removal.

## Feature engineering and split
Select 36 raw attributes plausibly known at valuation time. Exclude identifiers, target, sale condition/type and transaction month. Source recording timestamps for every input cannot be verified. Replace raw year fields by age_at_sale and years_since_remodel; 21 numeric and 14 categorical model features. Preserve source codes/NA values. Reserve all 341 sales from 2010 before model selection, development 2,589 earlier sales. No parcel overlap and strict chronological separation. EDA of target is restricted to development.

## Leakage-aware preprocessing
Fit within every training fold: numeric median imputation + missing indicators + standard scaling; categorical missing token + one-hot encoding (min_frequency=3, handle_unknown=ignore). Permit source structural absence/unknown ambiguity rather than inventing values. Standard scaling is not essential for tree models but ensures a consistent preprocessing comparison. For log-target gradient boosting use log1p(target) and expm1 inverse before original-dollar evaluation. Inverse transforms may be biased as conditional mean estimates.

## Fixed model selection
Expanding year folds: 2006→2007 (625 train, 694 val), 2006–2007→2008 (1,319 train, 622 val), 2006–2008→2009 (1,941 train, 648 val). Nine candidate configurations:
1. Median baseline.
2. Ordinary least squares.
3. Ridge alpha 1 (LSQR).
4. Ridge alpha 10 (LSQR).
5. Random forest (160 trees, min leaf 2, max features 0.8).
6. Random forest (160 trees, min leaf 5, max features 0.8).
7. Huber gradient boosting (250 estimators, 0.05 learning rate, depth 2).
8. Huber gradient boosting (250 estimators, 0.05 learning rate, depth 3).
9. Huber gradient boosting (depth 3, log target; same tree settings).

Seed 42. Compare mean MAE across the three validation years; tie-break name. This preset small search is not exhaustive. Fit selected pipeline and predetermined median baseline on all development records, evaluate once on 2010. No test result is used to select models/hyperparameters. Future re-tuning would require a new untouched evaluation set.

## Metrics and interpretation
MAE = mean absolute error in USD; RMSE = sqrt(mean squared error); R² = 1 − SSE/SST (can be negative and is not classification accuracy). Median absolute error, mean prediction minus actual (bias), and fraction within 10% of actual complement them. Residual = actual minus prediction; positive residual means underestimate. Baseline-relative MAE reduction = 100 × (1 − model MAE/baseline MAE). Metrics are original USD even with transformed target.

Analyze errors by actual price band, neighborhood and quality, largest individual errors, residual distributions and actual-vs-predicted comparison. Small groups warrant caution. Permutation importance shuffles one engineered feature at a time on the held-out set, 5 repeats; report increase in MAE and repeat SD, not causation. Correlated variables may share/substitute importance. Diagnostics are post-evaluation, not a tuning set.

## Reuse and limitations
Persist pipeline with metadata/digest and use matching scikit-learn, only when artifact is trusted. CLI creates ages from the raw schema, validates numeric inputs, rejects years outside 2006–2010, demonstrates real held-out data. Unknown categories can be processed but estimation reliability is not guaranteed. No calibrated prediction intervals.

One historical market, nominal USD, no current Indian or other market data. The year-based folds and small 2010 holdout do not establish performance for future years. Physical/location data may reflect disparities; protected attributes are unavailable, no fairness validation. Recorded feature dates may differ from actual pre-sale availability. Do not deploy for lending, eligibility, appraisals, investment or current valuations without relevant current data and extensive validation.
