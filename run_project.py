"""Reproduce the model, prediction CSV, and charts from the bundled source CSV."""
from src.prepare import prepare, DATA, REPORTS
from src.model import fit_and_save
from src.predict import load_trusted_model,predict_rows
from src.visualize import main as plot
import pandas as pd

def main():
    raw,train,test,quality=prepare()
    print(f"{len(raw)} raw; {len(train)} development; {len(test)} holdout rows")
    fit_and_save(train,test)
    ex=pd.read_csv(DATA/"prediction_input_example.csv",dtype={"MS SubClass":str},keep_default_na=False,na_values=[""])
    predict_rows(ex,load_trusted_model()).to_csv(REPORTS/"prediction_output_example.csv",index=False,float_format="%.8f")
    plot()
    print("All analysis artifacts regenerated.")
if __name__=="__main__": main()
