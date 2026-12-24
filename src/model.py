"""Chronological cross-validation, final held-out evaluation and interpretation."""
import json
import numpy as np
import pandas as pd
import sklearn, joblib
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score, median_absolute_error
from sklearn.inspection import permutation_importance
from threadpoolctl import threadpool_limits
from .prepare import ROOT,REPORTS,MODELS,DATA,NUM,CAT,FEATURES,TARGET,YEAR,ID,SEED,HOLDOUT_YEAR,make_features,prepare,sha

# Fixed candidate grid; no test performance used in selection.
CANDIDATES=[
 ("Median baseline","baseline",{}),
 ("Linear regression","linear",{}),
 ("Ridge alpha=1","ridge",{"alpha":1}),
 ("Ridge alpha=10","ridge",{"alpha":10}),
 ("Random forest leaf=2","rf",{"min_samples_leaf":2,"max_features":.8}),
 ("Random forest leaf=5","rf",{"min_samples_leaf":5,"max_features":.8}),
 ("Gradient boosting depth=2","gb",{"max_depth":2,"n_estimators":250,"learning_rate":.05}),
 ("Gradient boosting depth=3","gb",{"max_depth":3,"n_estimators":250,"learning_rate":.05}),
 ("Log-target gradient boosting","log_gb",{"max_depth":3,"n_estimators":250,"learning_rate":.05}),
]
def build_model(kind,kwargs):
    pre=ColumnTransformer([
      ("numeric",Pipeline([("impute",SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True)),
                           ("scale",StandardScaler())]),NUM),
      ("categorical",Pipeline([("impute",SimpleImputer(strategy="constant",fill_value="__MISSING__",keep_empty_features=True)),
                               ("encode",OneHotEncoder(handle_unknown="ignore",min_frequency=3))]),CAT)
    ],sparse_threshold=1.0,remainder="drop")
    if kind=="baseline": reg=DummyRegressor(strategy="median")
    elif kind=="linear": reg=LinearRegression()
    elif kind=="ridge": reg=Ridge(**kwargs,solver="lsqr")
    elif kind=="rf": reg=RandomForestRegressor(**kwargs,n_estimators=160,random_state=SEED,n_jobs=1)
    elif kind in {"gb","log_gb"}:
        reg=GradientBoostingRegressor(**kwargs,loss="huber",random_state=SEED)
        if kind=="log_gb": reg=TransformedTargetRegressor(regressor=reg,func=np.log1p,inverse_func=np.expm1,check_inverse=True)
    else: raise ValueError(kind)
    return Pipeline([("preprocess",pre),("regressor",reg)])

def metric_values(y,p):
    y=np.asarray(y);p=np.asarray(p)
    return {"mae_usd":float(mean_absolute_error(y,p)),"rmse_usd":float(root_mean_squared_error(y,p)),
        "r2":float(r2_score(y,p)),"median_absolute_error_usd":float(median_absolute_error(y,p)),
        "mean_prediction_minus_actual_usd":float((p-y).mean()),"within_10_pct_share":float(np.mean(np.abs(p-y)/y<=.10))}
def rolling_cv(train):
    # Expanding windows: previous years only, next calendar year validation.
    rows=[];preds=[]
    X=make_features(train);y=train[TARGET]
    for name,kind,kwargs in CANDIDATES:
        print("CV:",name,flush=True)
        for year in [2007,2008,2009]:
            i=train[YEAR]<year;j=train[YEAR]==year
            assert set(train.loc[i,"PID"]).isdisjoint(train.loc[j,"PID"])
            m=build_model(kind,kwargs)
            m.fit(X.loc[i],y.loc[i])
            p=m.predict(X.loc[j])
            rows.append({"model":name,"kind":kind,"validation_year":year,"training_rows":int(i.sum()),
                       "validation_rows":int(j.sum()),**metric_values(y.loc[j],p)})
            preds.extend({"model":name,"validation_year":year,"Order":int(order),"actual_usd":int(actual),"predicted_usd":float(pred)}
                for order,actual,pred in zip(train.loc[j,ID],y.loc[j],p))
    folds=pd.DataFrame(rows);oof=pd.DataFrame(preds)
    comparison=folds.groupby(["model","kind"],sort=False).agg(mean_cv_mae_usd=("mae_usd","mean"),std_cv_mae_usd=("mae_usd","std"),
       mean_cv_rmse_usd=("rmse_usd","mean"),mean_cv_r2=("r2","mean"),folds=("validation_year","size")).reset_index()
    comparison=comparison.sort_values(["mean_cv_mae_usd","model"]).reset_index(drop=True)
    comparison["selected"]=comparison.index==0
    return comparison,folds,oof

def subgroup_table(pred,group):
    records=[]
    for key,d in pred.groupby(group,observed=True,dropna=False):
        records.append({"group":str(key),"n":len(d),"mean_actual_usd":float(d.actual_usd.mean()),
                        "mae_usd":float(d.abs_error_usd.mean()),"bias_usd":float((d.predicted_usd-d.actual_usd).mean()),
                        "rmse_usd":float(np.sqrt(np.mean(d.residual_usd**2)))})
    return pd.DataFrame(records)
def fit_and_save(train,test):
    with threadpool_limits(limits=1):
        comparison,folds,oof=rolling_cv(train)
        selected=str(comparison.iloc[0].model)
        name,kind,kwargs=next(c for c in CANDIDATES if c[0]==selected)
        X=make_features(train);Xt=make_features(test);y=train[TARGET];yt=test[TARGET]
        m=build_model(kind,kwargs).fit(X,y)
        p=m.predict(Xt)
        dummy=build_model("baseline",{}).fit(X,y)
        b=dummy.predict(Xt)
        imp=permutation_importance(m,Xt,yt,scoring="neg_mean_absolute_error",n_repeats=5,random_state=SEED,n_jobs=1)
    comparison.to_csv(REPORTS/"model_comparison.csv",index=False,float_format="%.8f")
    folds.to_csv(REPORTS/"cv_fold_metrics.csv",index=False,float_format="%.8f")
    oof.to_csv(REPORTS/"cv_predictions.csv",index=False,float_format="%.8f")
    pred=pd.DataFrame({"Order":test[ID],"neighborhood":test.Neighborhood,"overall_quality":test["Overall Qual"],
        "living_area_sqft":test["Gr Liv Area"],"sale_year":test[YEAR],"actual_usd":yt,"predicted_usd":p,"baseline_usd":b})
    pred["residual_usd"]=pred.actual_usd-pred.predicted_usd;pred["abs_error_usd"]=pred.residual_usd.abs()
    pred["absolute_percentage_error"]=pred.abs_error_usd/pred.actual_usd*100
    pred["actual_price_band"]=pd.cut(pred.actual_usd,[-np.inf,100000,200000,300000,np.inf],right=False,
          labels=["Under $100k","$100k–<$200k","$200k–<$300k","$300k+"])
    pred.to_csv(REPORTS/"test_predictions.csv",index=False,float_format="%.8f")
    for group in ["neighborhood","actual_price_band","overall_quality"]:
        subgroup_table(pred,group).to_csv(REPORTS/f"test_errors_by_{group}.csv",index=False,float_format="%.8f")
    errors=pred.sort_values("abs_error_usd",ascending=False).head(15)
    errors.to_csv(REPORTS/"largest_test_errors.csv",index=False,float_format="%.8f")
    importance=pd.DataFrame({"feature":FEATURES,"mae_increase_usd":imp.importances_mean,
         "std_usd":imp.importances_std}).sort_values("mae_increase_usd",ascending=False)
    importance.to_csv(REPORTS/"permutation_importance.csv",index=False,float_format="%.8f")
    final_metrics=metric_values(yt,p);base_metrics=metric_values(yt,b)
    metrics={"selected_model":selected,"selected_kind":kind,"selected_parameters":kwargs,
        "selection_metric":"mean validation MAE across three expanding calendar-year folds",
        "validation_years":[2007,2008,2009],"development_rows":len(train),"test_rows":len(test),
        "test_year":int(HOLDOUT_YEAR),"selected_mean_cv_mae_usd":float(comparison.iloc[0].mean_cv_mae_usd),
        "test":final_metrics,"median_baseline_test":base_metrics,
        "mae_reduction_vs_baseline_pct":100*(1-final_metrics["mae_usd"]/base_metrics["mae_usd"]),
        "development_target_median":float(y.median()),"test_actual_median":float(yt.median()),
        "test_prediction_median":float(np.median(p)),
        "test_scope":"Held-out 2010 sales, Ames, Iowa; nominal historical US dollars. Not current valuations or evidence of accuracy outside this market and time.",
        "interpretation":"Prediction errors are measured on withheld historical transactions. No causal variable effects, no supervised classification accuracy."}
    (REPORTS/"model_metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
    path=MODELS/"house_price_pipeline.joblib"
    joblib.dump(m,path,compress=3)
    metadata={"model":selected,"kind":kind,"model_sha256":sha(path),"sklearn_version":sklearn.__version__,
      "numpy_version":np.__version__,"raw_input_columns":__import__("src.prepare",fromlist=["INPUTS"]).INPUTS,"engineered_features":FEATURES,
      "target":"SalePrice","currency":"nominal USD","training_years":[2006,2007,2008,2009],"evaluation_year":2010,
      "selection":"Chronological CV MAE on development; final fit used all development rows only. No test target used.",
      "warning":"Joblib is Python object serialization. Load only a trusted artifact in the matching environment. This model is educational and historical, not a current real estate valuation."}
    (MODELS/"model_metadata.json").write_text(json.dumps(metadata,indent=2)+"\n")
    print(comparison.to_string(index=False),flush=True)
    print(json.dumps(metrics,indent=2),flush=True)
    return comparison,folds,pred,importance,metrics

def main():
    _,train,test,_=prepare();fit_and_save(train,test)
if __name__=="__main__": main()
