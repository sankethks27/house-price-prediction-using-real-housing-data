"""Predict historical Ames sale prices from compatible CSV input."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn,joblib
from .prepare import ROOT,MODELS,DATA,REPORTS,INPUTS,RAW_NUM,make_features,sha

def validate_input(frame):
    absent=[c for c in INPUTS if c not in frame]
    if absent: raise ValueError("Missing required fields: "+", ".join(absent))
    for c in RAW_NUM:
        s=frame[c]
        n=pd.to_numeric(s,errors="coerce")
        if (s.notna()&(~np.isfinite(n))).any(): raise ValueError(f"Invalid numeric value in {c}")
        if n.dropna().lt(0).any(): raise ValueError(f"Negative numeric value in {c}")
    years=pd.to_numeric(frame["Yr Sold"],errors="coerce")
    if not (years.notna()&years.between(2006,2010)&years.mod(1).eq(0)).all():
        raise ValueError("Yr Sold must be a whole historical year in 2006–2010; current prices are outside model scope.")
    if "Order" in frame and (frame.Order.isna().any() or not frame.Order.is_unique): raise ValueError("Order must be unique and nonmissing.")
def predict_rows(frame,model):
    validate_input(frame)
    p=model.predict(make_features(frame))
    out=pd.DataFrame({"predicted_sale_price_usd":p})
    if "Order" in frame: out.insert(0,"Order",frame.Order.to_numpy())
    return out

def load_trusted_model():
    metadata=json.loads((MODELS/"model_metadata.json").read_text())
    path=MODELS/"house_price_pipeline.joblib"
    if sha(path)!=metadata["model_sha256"]: raise ValueError("Model digest differs from its manifest.")
    if sklearn.__version__!=metadata["sklearn_version"]: raise ValueError(f"Use scikit-learn {metadata['sklearn_version']} to load the saved model.")
    # A digest detects accidental corruption, not trust. Only load this file from the trusted project.
    return joblib.load(path)
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input",type=Path,default=DATA/"prediction_input_example.csv")
    ap.add_argument("--output",type=Path,default=REPORTS/"prediction_output_example.csv")
    args=ap.parse_args()
    frame=pd.read_csv(args.input,dtype={"MS SubClass":str},keep_default_na=False,na_values=[""])
    out=predict_rows(frame,load_trusted_model())
    args.output.parent.mkdir(parents=True,exist_ok=True)
    out.to_csv(args.output,index=False,float_format="%.8f")
    print(out.to_string(index=False,float_format=lambda x:f"{x:,.2f}"))
if __name__=="__main__": main()
