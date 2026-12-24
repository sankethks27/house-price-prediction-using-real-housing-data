"""Convert the official CRAN dataset and create a leakage-aware historical split."""
from pathlib import Path
from tempfile import TemporaryDirectory
import tarfile, hashlib, json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/"data/original/ames_raw.csv"
ARCHIVE=ROOT/"data/original/AmesHousing_0.0.4.tar.gz"
DATA=ROOT/"data/processed"
REPORTS=ROOT/"reports"
MODELS=ROOT/"models"
TARGET="SalePrice"
ID="Order"
YEAR="Yr Sold"
HOLDOUT_YEAR=2010
SEED=42
# Pre-sale/valuation inputs only. Exclude target, parcel ID, record ID, sale type/condition.
RAW_NUM=["Lot Frontage","Lot Area","Overall Qual","Overall Cond","Year Built","Year Remod/Add",
         "Yr Sold","Gr Liv Area","Total Bsmt SF","1st Flr SF","2nd Flr SF","Full Bath","Half Bath",
         "Bsmt Full Bath","Bsmt Half Bath","Bedroom AbvGr","TotRms AbvGrd","Fireplaces",
         "Garage Cars","Garage Area","Wood Deck SF","Open Porch SF"]
RAW_CAT=["MS SubClass","MS Zoning","Neighborhood","Bldg Type","House Style","Lot Shape","Exter Qual",
         "Foundation","Bsmt Qual","Kitchen Qual","Heating QC","Central Air","Garage Type","Garage Finish"]
INPUTS=RAW_NUM+RAW_CAT
NUM=[c for c in RAW_NUM if c not in ["Year Built","Year Remod/Add","Yr Sold"]]+["age_at_sale","years_since_remodel"]
CAT=RAW_CAT.copy()
FEATURES=NUM+CAT
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def convert_original():
    """Re-export the actual ames_raw tibble from the bundled untouched R package."""
    import pyreadr
    with tarfile.open(ARCHIVE,"r:gz") as tar, TemporaryDirectory() as tmp:
        f=tar.extractfile("AmesHousing/data/ames_raw.rda")
        p=Path(tmp)/"ames_raw.rda";p.write_bytes(f.read())
        raw=pyreadr.read_r(str(p))["ames_raw"]
        raw.to_csv(RAW,index=False)
    return RAW

def read_raw():
    # A blank represents source NA. Preserve literal category "None" and leading zero IDs.
    return pd.read_csv(RAW,dtype={"PID":str,"MS SubClass":str},keep_default_na=False,na_values=[""])

def make_features(frame):
    """Deterministic row-local construction; no statistics fitted here."""
    if any(c not in frame for c in INPUTS):
        raise ValueError("Missing columns: "+", ".join(c for c in INPUTS if c not in frame))
    raw=frame[INPUTS].copy()
    for c in RAW_NUM: raw[c]=pd.to_numeric(raw[c],errors="coerce")
    for c in RAW_CAT:
        raw[c]=raw[c].astype("string").str.strip().replace("",pd.NA).astype(object)
        raw[c]=raw[c].where(raw[c].notna(),np.nan)
    # The source contains some post-sale construction/remodel dates. Treat impossible ages as missing.
    age=raw[YEAR]-raw["Year Built"];remodel=raw[YEAR]-raw["Year Remod/Add"]
    raw["age_at_sale"]=age.where(age.ge(0))
    raw["years_since_remodel"]=remodel.where(remodel.ge(0))
    return raw[FEATURES]

def prepare():
    DATA.mkdir(exist_ok=True,parents=True);REPORTS.mkdir(exist_ok=True,parents=True);MODELS.mkdir(exist_ok=True)
    raw=read_raw()
    assert raw[ID].is_unique and raw.PID.is_unique
    eligible=raw.loc[raw[TARGET].gt(0)&raw[YEAR].between(2006,HOLDOUT_YEAR)].copy()
    eligible=eligible.sort_values(ID).reset_index(drop=True)
    train=eligible[eligible[YEAR]<HOLDOUT_YEAR].copy()
    test=eligible[eligible[YEAR]==HOLDOUT_YEAR].copy()
    assert set(train.PID).isdisjoint(test.PID)
    out=eligible[[ID,"PID",YEAR,TARGET]+[c for c in INPUTS if c!=YEAR]].copy()
    out.insert(0,"split",np.where(out[YEAR]<HOLDOUT_YEAR,"development","test"))
    out.to_csv(DATA/"modeling_transactions.csv",index=False)
    for name, d in [("development",train),("test",test)]:
        # Actual records with target; input examples strip target.
        d[[ID,"PID",TARGET,*INPUTS]].to_csv(DATA/f"{name}_transactions.csv",index=False)
    test[[ID,*INPUTS]].head(10).to_csv(DATA/"prediction_input_example.csv",index=False)
    pd.DataFrame({"column":raw.columns,"missing_count":raw.isna().sum().to_numpy(),
        "missing_share_pct":100*raw.isna().mean().to_numpy()}).sort_values("missing_count",ascending=False).to_csv(REPORTS/"raw_missingness.csv",index=False)
    dev_features=make_features(train)
    pd.DataFrame({"feature":FEATURES,"kind":["numeric"]*len(NUM)+["categorical"]*len(CAT),
        "development_missing_count":dev_features.isna().sum().to_numpy(),
        "development_missing_pct":100*dev_features.isna().mean().to_numpy()}).to_csv(REPORTS/"feature_missingness.csv",index=False)
    raw.groupby(YEAR)[TARGET].agg(rows="size").reset_index().to_csv(REPORTS/"split_by_year.csv",index=False)
    train[TARGET].describe(percentiles=[.25,.5,.75,.95,.99]).to_csv(REPORTS/"development_price_statistics.csv",header=["USD"])
    train.groupby("Neighborhood")[TARGET].agg(rows="size",median_price_usd="median",mean_price_usd="mean").reset_index().sort_values("rows",ascending=False).to_csv(REPORTS/"development_neighborhood_summary.csv",index=False)
    train.groupby("Overall Qual")[TARGET].agg(rows="size",median_price_usd="median").reset_index().to_csv(REPORTS/"development_quality_summary.csv",index=False)
    num=dev_features[NUM].assign(SalePrice=train[TARGET])
    num.corr(method="spearman").loc[:,TARGET].sort_values(ascending=False).to_csv(REPORTS/"development_spearman_correlations.csv",header=["spearman_rho"])
    quality={"raw_rows":len(raw),"raw_columns":raw.shape[1],"unique_parcels":raw.PID.nunique(),"duplicate_rows":int(raw.duplicated().sum()),
      "missing_target":int(raw[TARGET].isna().sum()),"eligible_rows":len(eligible),
      "development_rows":len(train),"test_rows":len(test),"development_years":[int(x) for x in sorted(train[YEAR].unique())],
      "test_year":HOLDOUT_YEAR,"overlapping_parcels":0,"post_sale_build_year_rows":int((raw["Year Built"]>raw[YEAR]).sum()),
      "post_sale_remodel_year_rows":int((raw["Year Remod/Add"]>raw[YEAR]).sum()),
      "raw_numeric_inputs":len(RAW_NUM),"raw_categorical_inputs":len(RAW_CAT),"model_numeric_features":len(NUM),"model_categorical_features":len(CAT),
      "source_archive_sha256":sha(ARCHIVE),"raw_csv_sha256":sha(RAW),
      "scope":"Historical recorded sale prices in nominal US dollars. 2010 is reserved as the chronological holdout. Negative derived ages become missing. Exclude sale type, sale condition, IDs, and target from features."}
    (REPORTS/"data_quality.json").write_text(json.dumps(quality,indent=2)+"\n")
    manifest={"dataset":"Ames Housing (ames_raw)","original_creator":"Dean De Cock (2011)","publisher":"Journal of Statistics Education, 19(3)",
      "paper_url":"https://doi.org/10.1080/10691898.2011.11889627","package":"AmesHousing 0.0.4 (Max Kuhn et al.)",
      "package_url":"https://cran.r-project.org/package=AmesHousing","package_download":"https://cran.r-project.org/src/contrib/AmesHousing_0.0.4.tar.gz",
      "source_package_license":"GPL-2 as stated in DESCRIPTION","archive_file":"original/AmesHousing_0.0.4.tar.gz","archive_member":"AmesHousing/data/ames_raw.rda",
      "conversion":"ames_raw tibble exported with pyreadr 0.5.9 to CSV. Blank values denote missing data; leading-zero IDs and string codes preserved. No synthetic rows.",
      "source_archive_sha256":quality["source_archive_sha256"],"raw_csv_sha256":quality["raw_csv_sha256"]}
    (ROOT/"data/source_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    return raw,train,test,quality

def main():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument("--convert-original",action="store_true")
    args=ap.parse_args()
    if args.convert_original: convert_original()
    _,_,_,quality=prepare();print(json.dumps(quality,indent=2))
if __name__=="__main__": main()
