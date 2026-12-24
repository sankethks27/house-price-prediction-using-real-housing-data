# Study and portfolio guide

## Suggested five-day plan
1. Inspect original raw dataset/documentation, target, missingness, source IDs and split.
2. Derive ages, study property size/quality and target skew; identify leakage risks.
3. Run rolling comparison, explain median baseline, OLS, ridge, random forests, boosting, log target; compare validation results.
4. Inspect original-USD holdout metrics, residuals, high/low price errors, feature importance, and largest mistakes.
5. Run the scoring script and tests; publish an educational portfolio project with attribution and scope.

## Portfolio summary
Built a reproducible regression analysis on 2,930 real Ames housing sales. Constructed 35 engineered features, compared nine linear/nonlinear candidate configurations over three chronological validation folds and reserved 341 later sales for testing. Selected log-target gradient boosting achieved $15,100 MAE, $22,268 RMSE and 0.911 R² on the historical holdout (71.2% lower MAE than the median baseline). Delivered source dataset, executed notebook, modular Python scripts, fitted pipeline, reports, dashboard and tests.

## Interview practice
- How does a recorded sale price differ from asking prices?
- Why reserve a later calendar year? Why verify no parcel overlap?
- Why exclude target, PID, Order, sale condition and sale type?
- Why fit imputers and encoders inside each fold?
- Why is a median baseline relevant for MAE? What is RMSE? Why isn't R² accuracy?
- What does ridge regularization change? How do forest and boosting methods differ?
- Why compare log-target models in original USD? Why might expensive homes be underpredicted?
- What does positive residual mean? How do you investigate a subgroup with large error?
- What is permutation importance? Why do correlated predictors complicate interpretation?
- Why cannot the historical model estimate today's market? How could one evaluate uncertainty on a fresh holdout?

Avoid claiming deployment, actual campaign/finance impact, current valuation, or causal effects. Retain source attribution when sharing.
