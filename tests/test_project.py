"""Validate data lineage, chronological evaluation, outputs, and persisted pipeline."""
from pathlib import Path
import hashlib,json,tarfile,unittest
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error,root_mean_squared_error,r2_score
from src.prepare import ROOT,RAW,ARCHIVE,INPUTS,FEATURES,NUM,CAT,TARGET,YEAR,read_raw,make_features
from src.predict import load_trusted_model,predict_rows

class TestHousePriceProject(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=read_raw()
        cls.train=cls.raw[cls.raw[YEAR]<2010]
        cls.test=cls.raw[cls.raw[YEAR]==2010]
        cls.report=ROOT/"reports"
        cls.metrics=json.loads((cls.report/"model_metrics.json").read_text())
        cls.quality=json.loads((cls.report/"data_quality.json").read_text())
        cls.metadata=json.loads((ROOT/"models/model_metadata.json").read_text())
        cls.pred=pd.read_csv(cls.report/"test_predictions.csv")
        cls.example=pd.read_csv(ROOT/"data/processed/prediction_input_example.csv",dtype={"MS SubClass":str},keep_default_na=False,na_values=[""])

    def test_01_source_provenance(self):
        self.assertEqual(hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),"13e2d24a129904f9edc92692f24330fea256a765eab7baf893b9695ca7031920")
        self.assertEqual(hashlib.sha256(RAW.read_bytes()).hexdigest(),self.quality["raw_csv_sha256"])
        with tarfile.open(ARCHIVE,"r:gz") as t:
            self.assertIn("AmesHousing/data/ames_raw.rda",t.getnames())
            self.assertIn("License: GPL-2",t.extractfile("AmesHousing/DESCRIPTION").read().decode())
        self.assertEqual(self.raw.shape,(2930,82))
        self.assertEqual(self.raw.PID.nunique(),2930)
        self.assertTrue(self.raw.PID.str.len().eq(10).all())
        self.assertEqual(int(self.raw.duplicated().sum()),0)
        self.assertTrue(self.raw[TARGET].gt(0).all())

    def test_02_chronological_split(self):
        self.assertEqual(len(self.train),2589)
        self.assertEqual(len(self.test),341)
        self.assertLess(self.train[YEAR].max(),self.test[YEAR].min())
        self.assertTrue(set(self.train.PID).isdisjoint(self.test.PID))
        split=pd.read_csv(ROOT/"data/processed/modeling_transactions.csv",dtype={"PID":str})
        self.assertEqual(split.split.value_counts().to_dict(),{"development":2589,"test":341})
        self.assertTrue(split.loc[split.split.eq("test"),YEAR].eq(2010).all())
        self.assertEqual(set(split.Order),set(self.raw.Order))

    def test_03_feature_construction_leakage(self):
        X=make_features(self.raw)
        self.assertEqual(len(INPUTS),36)
        self.assertEqual(X.columns.tolist(),FEATURES)
        self.assertEqual(len(NUM),21)
        self.assertEqual(len(CAT),14)
        self.assertNotIn("SalePrice",X.columns)
        self.assertNotIn("Order",X.columns)
        self.assertNotIn("PID",X.columns)
        self.assertNotIn("Sale Condition",X.columns)
        self.assertNotIn("Sale Type",X.columns)
        self.assertTrue(X.age_at_sale.dropna().ge(0).all())
        self.assertEqual(int(X.age_at_sale.isna().sum()),1)
        self.assertEqual(int(X.years_since_remodel.isna().sum()),3)

    def test_04_cv_is_chronological(self):
        folds=pd.read_csv(self.report/"cv_fold_metrics.csv")
        self.assertEqual(len(folds),27)
        self.assertEqual(folds.model.nunique(),9)
        for y,tr,va in [(2007,625,694),(2008,1319,622),(2009,1941,648)]:
            a=folds[folds.validation_year.eq(y)]
            self.assertEqual(len(a),9)
            self.assertTrue(a.training_rows.eq(tr).all())
            self.assertTrue(a.validation_rows.eq(va).all())
        oof=pd.read_csv(self.report/"cv_predictions.csv")
        self.assertEqual(len(oof),9*(694+622+648))
        self.assertTrue(set(oof.Order).isdisjoint(self.test.Order))
        self.assertEqual(set(oof.validation_year),{2007,2008,2009})
        actual=self.raw.set_index("Order")[TARGET].reindex(oof.Order).to_numpy()
        np.testing.assert_allclose(actual,oof.actual_usd)

    def test_05_selection_and_final_metrics(self):
        c=pd.read_csv(self.report/"model_comparison.csv")
        self.assertEqual(c.selected.sum(),1)
        self.assertEqual(c.loc[c.mean_cv_mae_usd.idxmin(),"model"],self.metrics["selected_model"])
        self.assertEqual(self.metrics["selected_model"],"Log-target gradient boosting")
        p=self.pred
        self.assertEqual(len(p),341)
        self.assertEqual(set(p.Order),set(self.test.Order))
        self.assertAlmostEqual(mean_absolute_error(p.actual_usd,p.predicted_usd),self.metrics["test"]["mae_usd"],places=5)
        self.assertAlmostEqual(root_mean_squared_error(p.actual_usd,p.predicted_usd),self.metrics["test"]["rmse_usd"],places=5)
        self.assertAlmostEqual(r2_score(p.actual_usd,p.predicted_usd),self.metrics["test"]["r2"],places=7)
        self.assertAlmostEqual(mean_absolute_error(p.actual_usd,p.baseline_usd),self.metrics["median_baseline_test"]["mae_usd"],places=5)
        self.assertTrue(np.allclose(p.residual_usd,p.actual_usd-p.predicted_usd))
        self.assertTrue(p.baseline_usd.eq(self.train[TARGET].median()).all())
        self.assertGreater(self.metrics["test"]["r2"],.85)
        self.assertLess(self.metrics["test"]["mae_usd"],self.metrics["median_baseline_test"]["mae_usd"])

    def test_06_saved_pipeline_and_training_preprocessing(self):
        model=load_trusted_model()
        pre=model.named_steps["preprocess"]
        num=pre.named_transformers_["numeric"]
        reference=make_features(self.train)
        np.testing.assert_allclose(num.named_steps["impute"].statistics_,reference[NUM].median().to_numpy(),rtol=1e-12)
        score=predict_rows(self.test[["Order",*INPUTS]],model)
        stored=self.pred.set_index("Order").loc[score.Order]
        np.testing.assert_allclose(score.predicted_sale_price_usd,stored.predicted_usd,rtol=1e-9)
        self.assertEqual(self.metadata["raw_input_columns"],INPUTS)
        self.assertEqual(self.metadata["engineered_features"],FEATURES)

    def test_07_real_prediction_example(self):
        self.assertNotIn(TARGET,self.example)
        self.assertEqual(len(self.example),10)
        self.assertTrue(set(self.example.Order).issubset(self.test.Order))
        scored=predict_rows(self.example,load_trusted_model())
        stored=pd.read_csv(self.report/"prediction_output_example.csv")
        self.assertEqual(scored.Order.tolist(),stored.Order.tolist())
        np.testing.assert_allclose(scored.predicted_sale_price_usd,stored.predicted_sale_price_usd,rtol=1e-9)

    def test_08_invalid_and_unknown_input(self):
        model=load_trusted_model()
        a=self.example.iloc[:1].copy()
        a[YEAR]=2026
        with self.assertRaises(ValueError):predict_rows(a,model)
        a=self.example.iloc[:1].copy();a["Lot Area"]=-1
        with self.assertRaises(ValueError):predict_rows(a,model)
        with self.assertRaises(ValueError):predict_rows(self.example.drop(columns=["Overall Qual"]),model)
        a=self.example.iloc[:1].copy();a["Neighborhood"]="UNSEEN_CATEGORY_TEST"
        self.assertTrue(np.isfinite(predict_rows(a,model).predicted_sale_price_usd).all())

    def test_09_diagnostic_tables(self):
        for key in ["actual_price_band","neighborhood","overall_quality"]:
            d=pd.read_csv(self.report/f"test_errors_by_{key}.csv")
            self.assertEqual(d.n.sum(),341)
            self.assertAlmostEqual(np.average(d.mae_usd,weights=d.n),self.metrics["test"]["mae_usd"],places=5)
        i=pd.read_csv(self.report/"permutation_importance.csv")
        self.assertEqual(set(i.feature),set(FEATURES))
        self.assertEqual(len(i),35)
        self.assertEqual(len(list((self.report/"figures").glob("*.png"))),10)

    def test_10_executed_notebook(self):
        n=json.loads((ROOT/"notebooks/House_Price_Prediction.ipynb").read_text())
        c=[c for c in n["cells"] if c["cell_type"]=="code"]
        self.assertEqual(len(c),10)
        self.assertTrue(all(x["execution_count"] and x["outputs"] for x in c))
        outs=[o for x in c for o in x["outputs"]]
        self.assertFalse(any(o["output_type"]=="error" for o in outs))
        self.assertEqual(sum("image/png" in o.get("data",{}) for o in outs),11)
        self.assertTrue(any("Notebook reconciliation checks: PASS" in str(o.get("text","")) for o in outs))
        self.assertGreater((self.report/"House_Price_Prediction.html").stat().st_size,100000)

if __name__=="__main__":unittest.main()
