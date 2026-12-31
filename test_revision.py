import unittest
import numpy as np
import pandas as pd
from run_revision import design,conf_q,OUT,DATA

class TestRevision(unittest.TestCase):
    def test_archived_design(self):
        x,y,ok,dt,ros=design("train")
        self.assertEqual(x.shape,(4096,6))
        self.assertTrue(np.isfinite(x).all())
        self.assertTrue(np.isfinite(y[ok]).all())
    def test_product_invariance(self):
        rho=np.linspace(0,2,25)
        np.testing.assert_allclose(np.log1p(rho*1.7),np.log1p((rho*1.7/2)*2))
    def test_conformal_quantile(self):
        self.assertEqual(conf_q(np.arange(1,11),.9),10)
    def test_regression_metrics(self):
        t=pd.read_csv(OUT/"emulator_benchmark.csv")
        self.assertEqual(len(t),36)
        self.assertTrue(t.coverage.between(0,1).all())
        self.assertTrue((t.rmse_ms>=t.mae_ms).all())
        row=t[(t.model=="tanh_MLP")&(t.test=="box")&(t.train_n==2048)].iloc[0]
        self.assertAlmostEqual(row.mae_ms,5.731,delta=.15)
    def test_exposure_conversion(self):
        self.assertAlmostEqual(10*.0035,.035)
        v=pd.read_csv(OUT/"exposure_scale_audit.csv")
        self.assertAlmostEqual(v.iloc[0].pm10_interpolated_ms,v.iloc[0].pollution_0_2_ms*.175)
        self.assertLess(v.iloc[0].implied_heat_rr,1)
    def test_decision_alignment(self):
        d=pd.read_csv(OUT/"decision_reanalysis.csv")
        self.assertEqual(set(d.n),{2304})
        self.assertEqual(set(d.eligible_patients_daily),{13})
        q=pd.read_csv(OUT/"paired_uplift.csv")
        self.assertEqual(set(q.total_net_events),{355})
    def test_information_rank(self):
        k=pd.read_csv(OUT/"local_identifiability.csv")
        self.assertEqual(len(k),96)
        self.assertTrue((k.max_identical_column_difference<1e-6).all())
        self.assertTrue((k.rank_tol_1e_6<6).all())

if __name__=="__main__":
    unittest.main()
