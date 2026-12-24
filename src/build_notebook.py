"""Create and execute the portfolio notebook, retaining genuine rich outputs."""
import argparse,os
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient
from nbconvert import HTMLExporter
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
from .prepare import ROOT

def create_notebook():
    md=nbf.v4.new_markdown_cell;code=nbf.v4.new_code_cell
    cells=[
md("""# Project 08 — House Price Prediction
## Regression and Machine Learning on real Ames housing sales

**Business question:** How accurately can known physical and location characteristics estimate a property's recorded sale price?

**Data:** Dean De Cock (2011), Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project, [Journal of Statistics Education](https://doi.org/10.1080/10691898.2011.11889627). Use the unprocessed ames_raw data distributed in [AmesHousing 0.0.4](https://cran.r-project.org/package=AmesHousing), whose package license is GPL-2. The original package archive and CSV conversion are supplied. See ATTRIBUTION.md for details.

This is a historical education exercise on individual transactions in Ames, Iowa, 2006–2010. Target is historical nominal USD sale price, not current prices, asking prices, appraisal values or Indian housing prices. The project compares linear and nonlinear regression models using only earlier years for training and model selection before evaluating 2010."""),
md("""## 1. Load and audit the real data
The project contains the unchanged versioned source archive and the converted raw CSV. A blank in the CSV denotes a missing value; literal source category codes and leading zero identifiers are preserved. Explore the dataset structure, not the test-period target distribution before model selection."""),
code("""from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from IPython.display import display,Image,Markdown
root=Path.cwd()
if not (root/"src/prepare.py").exists(): root=root.parent
if not (root/"src/prepare.py").exists():
    raise RuntimeError("Open the extracted notebook from the project root or notebooks directory.")
sys.path.insert(0,str(root))
from src.prepare import read_raw,prepare,make_features,NUM,CAT,INPUTS,TARGET,YEAR
from src.model import fit_and_save
from src.predict import load_trusted_model,predict_rows
from src.visualize import main as make_charts
pd.set_option("display.max_columns",16)
def chart(name): display(Image(filename=str(root/"reports/figures"/name),width=1050))
raw,train,test,quality=prepare()
print("Original dataset:",raw.shape)
print("Unique parcels:",raw.PID.nunique())
print("Duplicate rows:",quality["duplicate_rows"],"| Missing target:",quality["missing_target"])
# Display only development examples; the 2010 labels remain withheld for analysis.
display(train[["Order","Neighborhood","Overall Qual","Gr Liv Area","Year Built","Yr Sold","SalePrice"]].head())
display(pd.read_csv(root/"reports/raw_missingness.csv").head(15))"""),
md("""## 2. Define the target and chronological split
SalePrice is the recorded sale amount in USD. Every source record has a positive price and unique parcel ID. Hold out the latest available sale year (2010) to approximate prediction on later transactions. 2006–2009 is the development set. No parcel overlaps the two sets. Random splitting could mix later transactions into training and provide a less realistic estimate of this temporal task.

The source covers only part of 2010; there is no claim of a complete calendar-year market census. Model design and evaluation rules are fixed before seeing holdout errors."""),
code("""display(pd.read_csv(root/"reports/split_by_year.csv"))
print("Development:",len(train),"rows")
print("Untouched chronological test:",len(test),"rows")
print("Overlapping parcels:",len(set(train.PID)&set(test.PID)))
assert train[YEAR].max()<test[YEAR].min()
assert set(train.PID).isdisjoint(test.PID)
display(train[TARGET].describe(percentiles=[.25,.5,.75,.95,.99]).to_frame("Development sale price (USD)"))"""),
md("""## 3. Prepare known property characteristics and engineer features
Use a curated set of physical/quality/location attributes plus the intended historical valuation year to derive ages. The curated inputs exclude SalePrice, parcel ID, order ID, sale type and sale condition. Those last two may be transaction-specific, so do not use them as if known before a sale. The model assumes included historical characteristics were available at valuation time; the data does not verify individual recording timestamps.

Create age_at_sale = Yr Sold − Year Built and years_since_remodel = Yr Sold − Year Remod/Add. The source includes inconsistent dates after sale; replace negative ages with missing, not with invented dates. All retained rows remain eligible. No target-dependent row removal or clipping is performed."""),
code("""Xdev=make_features(train)
print(f"Raw input fields: {len(INPUTS)}; model features: {len(NUM)} numeric + {len(CAT)} categorical")
print("Raw rows with future build year:",quality["post_sale_build_year_rows"])
print("Raw rows with future remodel year:",quality["post_sale_remodel_year_rows"])
display(Xdev[["Overall Qual","Gr Liv Area","age_at_sale","years_since_remodel","Neighborhood","Garage Type"]].head())
display(pd.read_csv(root/"reports/feature_missingness.csv").sort_values("development_missing_pct",ascending=False).head(12))
assert "SalePrice" not in Xdev and "PID" not in Xdev and "Order" not in Xdev
assert (Xdev.age_at_sale.dropna()>=0).all()"""),
md("""## 4. Explore development data only
Explore sale prices, living area, quality ratings, neighborhood medians, and rank correlations. Correlation and differences in unadjusted medians are descriptive, not effects of changing a feature. Plot the log transform as an optional modeling choice; evaluate it by cross-validation.

The model pipeline imputes numeric features using the fold's training median with missing indicators, scales numeric features, and encodes categorical missing values as a separate category. It one-hot encodes string categories with infrequent categories pooled and safely ignores unseen categories. These operations are fitted inside each fold, never on the full dataset before splitting."""),
code("""display(pd.read_csv(root/"reports/development_neighborhood_summary.csv").head(12))
display(pd.read_csv(root/"reports/development_spearman_correlations.csv").head(12))
display(pd.read_csv(root/"reports/development_quality_summary.csv"))"""),
md("""## 5. Compare regression algorithms using rolling validation
Evaluate nine candidate configurations, including a naive median baseline, ordinary least squares, two ridge settings, two random forests, two gradient boosting models with a Huber loss, and gradient boosting with log1p-transformed target and inverse transformation. This is a small, fixed hyperparameter search, not exhaustive optimization.

Three expanding validation windows:
- Train on 2006, validate 2007.
- Train on 2006–2007, validate 2008.
- Train on 2006–2008, validate 2009.

Select the lowest mean validation MAE across the three folds (USD) rather than the test result. MAE is the average absolute dollar error; RMSE penalizes larger errors more strongly; R² measures explained variation relative to a mean-predicting baseline on the evaluation sample. R² is not percentage classification accuracy. A seed of 42 and one numerical thread are used. The fixed candidates are fit again from scratch inside each fold."""),
code("""comparison,folds,pred,importance,metrics=fit_and_save(train,test)
make_charts()
display(comparison.round(4))
display(folds.loc[folds.model.eq(metrics["selected_model"])].round(4))
print("Selected model:",metrics["selected_model"])
chart("01_chronological_split.png")
chart("02_development_price_distribution.png")
chart("03_area_and_quality.png")
chart("04_neighborhood_price_medians.png")
chart("05_cross_validation_model_comparison.png")"""),
md("""## 6. Evaluate once on the later 2010 holdout
Refit the selected preprocessing and regressor on all 2,589 development sales and predict the 341 held-out sales. Compare only the selected model and the predetermined median baseline. The baseline predicts the development median for every house.

A log target can reduce the influence of expensive houses on fitting, but inverse-transformed predictions are not automatically unbiased conditional mean estimates. The test metrics below are calculated in original USD, not log space."""),
code("""display(pd.DataFrame([metrics["test"],metrics["median_baseline_test"]],index=["Selected model","Median baseline"]).round(4))
print(f"MAE reduction relative to median baseline: {metrics['mae_reduction_vs_baseline_pct']:.2f}%")
display(pred[["Order","actual_usd","predicted_usd","residual_usd","abs_error_usd"]].head(10).round(2))
chart("06_actual_vs_predicted.png")
chart("10_example_predictions.png")"""),
md("""## 7. Analyze mistakes and subgroup performance
Residual equals actual minus predicted. Positive residual means underestimated price. Compare absolute error and mean prediction-minus-actual (bias) by actual price band, neighborhood and quality rating. Counts matter; some groups have very few sales. These are post-evaluation diagnostics, not an excuse to retune on test data. Future experiments would require new untouched validation data.

These are historical predictive errors and are not formal fairness tests. Neighborhood and house-quality inputs may reflect geographic or historical disparities; the dataset does not provide demographic or protected-group labels. Do not use this model for lending, housing eligibility, appraisal or real financial decisions."""),
code("""display(pd.read_csv(root/"reports/test_errors_by_actual_price_band.csv").round(2))
neighborhood=pd.read_csv(root/"reports/test_errors_by_neighborhood.csv")
display(neighborhood[neighborhood.n>=10].sort_values("mae_usd",ascending=False).round(2))
display(pd.read_csv(root/"reports/largest_test_errors.csv")[["Order","neighborhood","actual_usd","predicted_usd","abs_error_usd"]].head(10).round(2))
chart("07_residual_diagnostics.png")
chart("09_errors_by_price_band.png")"""),
md("""## 8. Explain model reliance using permutation importance
On the reserved evaluation sample, shuffle one engineered feature at a time, repeat five times and measure how much MAE increases. Large positive changes indicate the fitted model relied on this information in this test sample. A correlated feature can substitute for another; this diagnostic is not a causal effect, regression coefficient, feature price premium or proof of importance outside the tested set."""),
code("""display(importance.head(12).round(2))
chart("08_permutation_importance.png")"""),
md("""## 9. Save and reuse the fitted model
The artifact contains fitted imputation, encoding, scaling and regression. The prediction script first constructs deterministic ages from the input columns, then applies the fitted pipeline. It checks the saved model's digest and scikit-learn version. Joblib is Python object serialization and can run code when loaded; use only the known trusted project artifact.

The example uses the first ten actual held-out records by source order, with the target removed from the input. No fabricated properties are required. Do not use for dates outside 2006–2010 or a different market. No prediction interval is claimed."""),
code("""example=pd.read_csv(root/"data/processed/prediction_input_example.csv",dtype={"MS SubClass":str},keep_default_na=False,na_values=[""])
scored=predict_rows(example,load_trusted_model())
scored.to_csv(root/"reports/prediction_output_example.csv",index=False,float_format="%.8f")
display(scored.merge(pred[["Order","actual_usd"]],on="Order").round(2))
np.testing.assert_allclose(scored.predicted_sale_price_usd,pred.set_index("Order").loc[scored.Order,"predicted_usd"],rtol=1e-9)
print("Reusable scoring reproduces the original held-out predictions.")"""),
md("""## 10. Executive summary and reconciliation
The plot compares the held-out price estimates with actual prices, the median baseline, and errors by price tier. An informative model can still have large individual errors, especially for expensive properties. Review largest errors rather than communicating a single score alone."""),
code("""display(Markdown(f'''
- Selected model: **{metrics['selected_model']}**
- **{len(train):,} development** transactions, **{len(test):,} later holdout** transactions.
- Test MAE: **${metrics['test']['mae_usd']:,.2f}**; RMSE: **${metrics['test']['rmse_usd']:,.2f}**.
- Test R²: **{metrics['test']['r2']:.4f}** (not accuracy).
- MAE reduction vs baseline: **{metrics['mae_reduction_vs_baseline_pct']:.1f}%**.
- Predictions within 10% of actual: **{metrics['test']['within_10_pct_share']*100:.1f}%**.
'''))
display(Image(filename=str(root/"reports/house_price_prediction_overview.png"),width=1100))
assert len(train)+len(test)==len(raw)==2930
assert set(train.PID).isdisjoint(test.PID)
assert len(pred)==len(test)==341 and pred.Order.is_unique
assert np.allclose(pred.residual_usd,pred.actual_usd-pred.predicted_usd)
assert comparison.iloc[0].selected and comparison.iloc[0].model==metrics["selected_model"]
assert abs(pred.abs_error_usd.mean()-metrics["test"]["mae_usd"])<1e-6
print("Notebook reconciliation checks: PASS")"""),
md("""## 11. Limitations and extensions
- One geographic market, historical transactions from 2006–2010, nominal USD. Not an estimate of current home prices or investment returns. No claim for India or other locations.
- The recorded property characteristics may not exactly represent what was known on a prospective appraisal date. The model excludes sale-specific fields and IDs but cannot prove timestamp validity for every attribute.
- Missing numeric values are imputed within each training fold. Source categories and ambiguous structural absence are preserved as categories where possible. Negative ages are set missing.
- Three year-based validation splits give a limited view of temporal generalization. The final 2010 sample contains 341 transactions, and the upper price band just 20. Parameters are not exhaustively tuned.
- No calibrated prediction intervals, causal claims, demographic fairness assessment, or real-world production/deployment validation. Test results should not be reused to tune model design.

For portfolio development, consider additional markets, new chronological holdouts, inflation-aware targets, neighborhood-level robustness, and responsibly designed uncertainty quantification. See the README, methodology, data dictionary, full CSV outputs, and tests.""")
]
    return nbf.v4.new_notebook(cells=cells,metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python","file_extension":".py","mimetype":"text/x-python"}})

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--execute",action="store_true");ap.add_argument("--kernel",default="python3");ap.add_argument("--in-process",action="store_true")
    args=ap.parse_args();n=create_notebook()
    if args.execute:
        if args.in_process:
            shell=InteractiveShell.instance();cwd=Path.cwd();os.chdir(ROOT)
            try:
                index=0
                for c in n.cells:
                    if c.cell_type!="code":continue
                    index+=1;print(f"Executing cell {index}",flush=True)
                    with capture_output(stdout=True,stderr=True,display=True) as captured:
                        r=shell.run_cell(c.source,store_history=True)
                    if not r.success: raise RuntimeError(f"Cell {index} failed: {captured.stdout} {captured.stderr}") from (r.error_before_exec or r.error_in_exec)
                    c.execution_count=index;c.outputs=[]
                    if captured.stdout:c.outputs.append(nbf.v4.new_output("stream",name="stdout",text=captured.stdout))
                    if captured.stderr:c.outputs.append(nbf.v4.new_output("stream",name="stderr",text=captured.stderr))
                    for rich in captured.outputs:c.outputs.append(nbf.v4.new_output("display_data",data=rich.data,metadata=rich.metadata or {}))
            finally:os.chdir(cwd)
            n.metadata["execution_method"]="In-process IPython shell with genuine preserved outputs, because external kernel sockets are unavailable in the build environment."
        else:
            n=NotebookClient(n,timeout=600,kernel_name=args.kernel,resources={"metadata":{"path":str(ROOT)}}).execute()
            n.metadata["execution_method"]="External Jupyter kernel via nbclient"
        n.metadata["kernelspec"]={"display_name":"Python 3","language":"python","name":"python3"}
        assert all(o.get("output_type")!="error" for c in n.cells if c.cell_type=="code" for o in c.outputs)
    target=ROOT/"notebooks/House_Price_Prediction.ipynb";target.parent.mkdir(exist_ok=True)
    nbf.validate(n);nbf.write(n,target)
    if args.execute:
        html,_=HTMLExporter(template_name="lab").from_notebook_node(n,resources={"metadata":{"name":"House_Price_Prediction"}})
        (ROOT/"reports/House_Price_Prediction.html").write_text(html,encoding="utf-8")
    print(f"Saved {len(n.cells)} cells, executed {sum(bool(c.get('execution_count')) for c in n.cells if c.cell_type=='code')} code cells.")
if __name__=="__main__":main()
