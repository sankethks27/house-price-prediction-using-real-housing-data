from pathlib import Path
import json
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"

st.set_page_config(page_title="Project 08 | House Price Prediction", page_icon="🏠", layout="wide")

@st.cache_data
def load_assets():
    metrics = json.loads((REPORTS / "model_metrics.json").read_text(encoding="utf-8"))
    comparison = pd.read_csv(REPORTS / "model_comparison.csv")
    predictions = pd.read_csv(REPORTS / "test_predictions.csv")
    return metrics, comparison, predictions

metrics, comparison, predictions = load_assets()
test = metrics["test"]

st.title("House Price Prediction")
st.caption("Project 08 | Ames Housing · Regression · Chronological validation")
st.warning(
    "Historical educational model only: Ames, Iowa sales from 2006–2010, in nominal USD. "
    "This is not a current home valuation, appraisal, lending or investment tool."
)

a,b,c,d = st.columns(4)
a.metric("Held-out MAE", f"${test['mae_usd']:,.0f}")
b.metric("Held-out RMSE", f"${test['rmse_usd']:,.0f}")
c.metric("Held-out R²", f"{test['r2']:.3f}")
d.metric("Within 10% of sale price", f"{test['within_10_pct_share']:.1%}")

overview, compare, errors, method = st.tabs(
    ["Model overview", "Model comparison", "Held-out predictions", "Data & methodology"]
)

with overview:
    st.subheader("Chronological holdout performance")
    left, right = st.columns(2)
    with left:
        st.metric("MAE reduction vs median baseline", f"{metrics['mae_reduction_vs_baseline_pct']:.1f}%")
        st.write(f"Selected model: **{metrics['selected_model']}**")
        st.write(f"Development observations: **{metrics['development_rows']:,}**")
        st.write(f"2010 test observations: **{metrics['test_rows']:,}**")
    with right:
        st.bar_chart(pd.DataFrame({
            "MAE (USD)": [test["mae_usd"], metrics["median_baseline_test"]["mae_usd"]]
        }, index=["Selected model", "Median baseline"]))
    st.caption("R² is a coefficient of determination, not percentage accuracy.")

with compare:
    st.subheader("Candidate regression models")
    st.dataframe(comparison.sort_values("mean_cv_mae_usd"), hide_index=True, use_container_width=True)
    chart = comparison.sort_values("mean_cv_mae_usd").set_index("model")[["mean_cv_mae_usd"]]
    st.bar_chart(chart)
    st.caption("Model selection used mean validation MAE across three expanding calendar-year folds.")

with errors:
    st.subheader("Actual versus predicted prices — held-out 2010 sales")
    neighborhood = st.multiselect(
        "Neighborhood", sorted(predictions["neighborhood"].dropna().unique()),
        default=sorted(predictions["neighborhood"].dropna().unique())
    )
    quality_min, quality_max = int(predictions["overall_quality"].min()), int(predictions["overall_quality"].max())
    quality = st.slider("Overall quality", quality_min, quality_max, (quality_min, quality_max))
    view = predictions[
        predictions["neighborhood"].isin(neighborhood)
        & predictions["overall_quality"].between(quality[0], quality[1])
    ].copy()
    st.metric("Sales in current filter", f"{len(view):,}")
    st.dataframe(
        view[["neighborhood", "overall_quality", "living_area_sqft", "actual_usd",
              "predicted_usd", "abs_error_usd", "absolute_percentage_error"]],
        hide_index=True, use_container_width=True
    )
    st.download_button(
        "Download filtered holdout results",
        view.to_csv(index=False).encode("utf-8"),
        "project08_filtered_holdout_predictions.csv", "text/csv"
    )
    if not view.empty:
        st.scatter_chart(view, x="actual_usd", y="predicted_usd", color="neighborhood")

with method:
    st.subheader("Dataset and evaluation design")
    st.markdown("""
    - **Source:** Ames Housing, Ames, Iowa; 2,930 recorded residential sales from 2006–2010.
    - **Attribution:** Dean De Cock (2011), *Journal of Statistics Education*, 19(3), and the AmesHousing 0.0.4 CRAN package.
    - **Development set:** 2,589 sales from 2006–2009.
    - **Chronological holdout:** 341 sales from 2010; no test target was used for model selection.
    - **Inputs:** 36 raw fields; engineered preprocessing produces 35 model features.
    - **Selected model:** log-target gradient boosting, selected by three expanding-year validation folds.
    - **Limitations:** nominal historical USD, one city, small high-price subgroup, and no evidence of transfer to current markets.
    """)
    st.markdown("[Ames Housing source paper](https://doi.org/10.1080/10691898.2011.11889627) · [AmesHousing CRAN package](https://cran.r-project.org/package=AmesHousing)")
    st.write("The dashboard presents the saved evaluation and held-out predictions. It does not load or execute a serialized model for new-house inference.")

st.divider()
st.caption("Project 08 | Reproducible historical regression analysis | Source attribution retained in repository")
