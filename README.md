# Project 08 — House Price Prediction

## Project Results

### House Price Prediction Dashboard

![House Price Prediction](reports/house_price_prediction_overview.png)

## Streamlit Live Application

https://sanketh-house-price-prediction-using-real-housing-data.streamlit.app/

**Phase 21 | Data Science Portfolio Projects | Intermediate**

Predict historical recorded residential sale prices using real Ames Housing data, Python, Pandas, regression, chronological validation, feature engineering and a reproducible scoring pipeline.

## Start here
1. Open **reports/House_Price_Prediction.html** in a browser to view the complete executed notebook output without installing Python.
2. Open **reports/house_price_prediction_overview.png** for the final dashboard.
3. Open **notebooks/House_Price_Prediction.ipynb** in JupyterLab to study and rerun the analysis.
4. The untouched CRAN source package and converted real CSV are both in **data/original/**. No Kaggle account, additional dataset download or R installation is required for normal usage.

## Business problem and dataset
Estimate recorded sale prices using known physical and location attributes, compare regression models against a naive baseline, inspect errors and reuse the model. Dean De Cock (2011), Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project, Journal of Statistics Education, 19(3), https://doi.org/10.1080/10691898.2011.11889627. Use the ames_raw dataset distributed in Max Kuhn and collaborators' **AmesHousing 0.0.4** CRAN package, GPL-2, https://cran.r-project.org/package=AmesHousing. Original package source, raw CSV conversion, original documentation, license and attribution are included. No fabricated rows. The 2,930 individual residential sales are from Ames, Iowa (2006–2010); the target is nominal historical USD. See data/source_manifest.json.

## Windows setup (PowerShell)
Extract the complete ZIP. Open the extracted **House_Price_Prediction_Project_08** folder in VS Code or PowerShell. Python 3.12 recommended (tested 3.12.16).

    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install --upgrade pip
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -m jupyterlab

If the py launcher is unavailable but python works, use python -m venv .venv. Open notebooks/House_Price_Prediction.ipynb, select Python 3 / the virtual environment and choose Kernel → Restart Kernel and Run All Cells. No standalone jupyter command or environment activation is required. Packages need internet for installation. If the kernel is not listed, register:

    .\.venv\Scripts\python.exe -m ipykernel install --user --name houseprice08 --display-name "Python (Project 08)"

Then select that kernel. Linux/macOS: use python3 -m venv .venv and .venv/bin/python instead.

## Reproduce from scripts

    .\.venv\Scripts\python.exe run_project.py
    .\.venv\Scripts\python.exe -m unittest discover -s tests -v

The script regenerates split CSVs, validation comparisons, the selected model, held-out predictions and all diagnostics, figures and example predictions. Model comparison may take minutes depending on CPU. The supplied CSV is ready to use; to repeat the original RDA export, optionally run:

    .\.venv\Scripts\python.exe -m pip install -r requirements_source.txt
    .\.venv\Scripts\python.exe -m src.prepare --convert-original

To regenerate notebook and HTML using an ordinary Jupyter kernel:

    .\.venv\Scripts\python.exe -m src.build_notebook --execute

The delivered notebook has genuine outputs from in-process IPython execution; external kernel sockets were unavailable in the builder. Windows JupyterLab UI was not tested.

## Predict from CSV
The model is the fitted preprocessing and regression pipeline. Use the prediction script:

    .\.venv\Scripts\python.exe -m src.predict --input data/processed/prediction_input_example.csv --output reports/prediction_output_example.csv

The example contains the first ten real held-out properties by source order, with price removed. Inputs require all 36 fields defined in DATA_DICTIONARY.md; optional unique Order is passed through. Preserve MS SubClass as a string, use blank cells for missing data, and retain original column names. Yr Sold must be 2006–2010; this historical model is not for current prices. Only load trusted joblib files under the matching scikit-learn version (1.8.0); a digest verifies accidental corruption, not trust alone. No synthetic property example required.

## Actual results
| Metric | Result |
|---|---:|
| Original records / fields | 2,930 / 82 |
| Development sales | 2,589 (2006–2009) |
| Chronological test sales | 341 (2010) |
| Raw inputs / engineered features | 36 / 35 |
| Candidate configurations / rolling folds | 9 / 3 |
| Selected model | Log-target gradient boosting |
| Mean CV MAE | $16,206.00 |
| Held-out MAE | $15,100.45 |
| Held-out RMSE | $22,268.40 |
| Held-out R² | 0.9107 |
| Baseline held-out MAE | $52,386.28 |
| MAE reduction vs baseline | 71.17% |
| Predictions within 10% in test | 68.91% |

R² is not percentage accuracy. The actual $300k+ price band contains only 20 test sales and has MAE about $37,746. Results are not current valuations, investment returns, or proof of performance in other markets. See reports/FINDINGS.md.

## Folder map

    House_Price_Prediction_Project_08/
    ├── README.md, requirements.txt, requirements_source.txt, run_project.py
    ├── DATA_DICTIONARY.md, METHODOLOGY.md, LEARNING_AND_PORTFOLIO.md
    ├── data/
    │   ├── ATTRIBUTION.md, GPL-2.0.txt, source_manifest.json, ames_raw_documentation.Rd
    │   ├── original/AmesHousing_0.0.4.tar.gz, ames_raw.csv
    │   └── processed/
    │       ├── modeling_transactions.csv
    │       ├── development_transactions.csv
    │       ├── test_transactions.csv
    │       └── prediction_input_example.csv
    ├── notebooks/House_Price_Prediction.ipynb
    ├── src/ (prepare, model, predict, visualize, build_notebook)
    ├── models/house_price_pipeline.joblib, model_metadata.json
    ├── reports/
    │   ├── House_Price_Prediction.html
    │   ├── house_price_prediction_overview.png
    │   ├── FINDINGS.md, data_quality.json, model_metrics.json
    │   ├── raw_missingness.csv, feature_missingness.csv, split_by_year.csv
    │   ├── development_* summaries
    │   ├── model_comparison.csv, cv_fold_metrics.csv, cv_predictions.csv
    │   ├── test_predictions.csv, prediction_output_example.csv
    │   ├── test_errors_by_* CSVs, largest_test_errors.csv, permutation_importance.csv
    │   ├── tested_environment.json, test_results.txt
    │   └── figures/ (ten diagnostic PNGs)
    └── tests/test_project.py

Retain source attribution and licensing materials when sharing. The analysis is historical; not suited to lending, housing eligibility, appraisal or investment decisions.
