"""Run with python -B -m unittest -v test_gd_hc_checks."""
import math
import unittest
from pathlib import Path
from itertools import repeat

import gd_hc_checks as g


class Checks(unittest.TestCase):
    def test_mean_complete_nonleap_years(self):
        self.assertEqual(g.annual_kwh(range(8760), repeat(1, 8760)), 8760)
        kw = [0] * 8760 + [4] * 8760
        self.assertEqual(g.annual_kwh(range(17520), kw), 17520)
        self.assertEqual(g.annual_kwh(range(26280), kw + [8] * 8760), 35040)

    def test_malformed_series(self):
        for hours in [range(8759), range(8784), [], range(1, 8761),
                      list(range(8759)) + [8758], range(8760, 0, -1)]:
            with self.assertRaises(ValueError):
                g.annual_kwh(hours, [1] * len(hours))
        for bad in [math.nan, math.inf, -1, True, None, '2']:
            with self.assertRaises(ValueError):
                g.annual_kwh(range(8760), [1] * 8759 + [bad])
        with self.assertRaises(ValueError):
            g.annual_kwh(range(8760), [0])

    def test_boundary(self):
        q, b = g.limits(50, 140, 70)
        self.assertEqual(q, 14630)
        self.assertAlmostEqual(b, 3255.9564051692373, places=7)
        self.assertEqual(g.limits(0, 120, 80), (0, 0))
        self.assertEqual(g.limits(10, 55, 55), (0, 0))
        self.assertEqual(g.check_output(50, 140, 70, 800, 4000), (800, 4000))
        for point in [(1, 70, 140), (1, 100, 10), (-1, 90, 50), (math.nan, 90, 50)]:
            with self.assertRaises(ValueError):
                g.limits(*point)

    def test_reject_raw_data_without_clipping(self):
        for pair in [(5000, 3500), (100, 14600), (-1, 0), (0, -1), (1, math.nan)]:
            with self.assertRaises(ValueError):
                g.check_output(50, 140, 70, *pair)
        with self.assertRaisesRegex(ValueError, 'parallel'):
            g.encode(50, 140, 70, 2500, 8000)
        with self.assertRaisesRegex(ValueError, 'exergy'):
            g.encode(50, 140, 70, 5000, 3500)

    def test_parallel_head_extreme_logits(self):
        for m, tin, tout in [(0, 75, 70), (50, 140, 70), (25, 90, 20)]:
            q, w = g.limits(m, tin, tout)
            for u in [-1e6, -1, 0, 3, 1e6]:
                for v in [-1e6, -1, 0, 3, 1e6]:
                    e, h = g.decode(m, tin, tout, u, v)
                    self.assertTrue(0 <= e <= w and 0 <= h <= q)
                    self.assertLessEqual(e+h, q + 1e-7)
                    if q:
                        self.assertLessEqual(e, w * (1 - h/q) + 1e-7)
        with self.assertRaises(ValueError):
            g.decode(50, 140, 70, math.inf, 0)

    def test_physical_roundtrip(self):
        args = (50, 140, 70)
        for k in range(2):
            raw = g.synthetic_pair(555, *args, k)
            e, h = g.decode(*args, *g.encode(*args, *raw))
            self.assertAlmostEqual(e, raw[0])
            self.assertAlmostEqual(h, raw[1])
        with self.assertRaises(ValueError):
            g.map_pairs(g.decode, [args, args], [(0, 0)])

    def evaluate(self, flow=50, gross=1000, aux=100, **changes):
        params = dict(lifetime=2, rate=.10, capex=1e6, opex=1e5, electric_cost_share=.4)
        rows = ((i, flow, 140, 70, gross, 2000, aux) for i in range(17520))
        return g.evaluate_chp(rows, **(params | changes))

    def test_discount_and_joint_cost_conservation(self):
        for rate in [0, .1]:
            x = self.evaluate(rate=rate)
            weight = (1 + rate)**-1 + (1 + rate)**-2
            self.assertAlmostEqual(x['pv_usd'], 1e6 + 1e5 * weight)
            self.assertEqual(x['gross_kwh_y'], 8760000)
            self.assertAlmostEqual(x['pv_net_kwh'], 900 * 8760 * weight)
            self.assertAlmostEqual(x['pv_heat_kwh'], 2000 * 8760 * weight)
            self.assertAlmostEqual(x['lcoe_usd_kwh'] * x['pv_net_kwh'], .4 * x['pv_usd'])
            self.assertAlmostEqual(x['lcoh_usd_kwh'] * x['pv_heat_kwh'], .6 * x['pv_usd'])
            self.assertFalse(x['commercial_use'])

    def test_reject_invalid_cost_basis(self):
        for settings in [dict(gross=5000), dict(aux=1001), dict(aux=1000),
                         dict(rate=math.inf), dict(electric_cost_share=None),
                         dict(electric_cost_share=1.1), dict(opex=-10), dict(lifetime=0)]:
            with self.assertRaises(ValueError):
                self.evaluate(**settings)

    def test_calendar_blocks(self):
        hours = list(range(17520)) * 2
        groups = g.seasonal_folds(hours)
        self.assertEqual([len(x) for x in groups], [24528, 5256, 5256])
        phases = [set(hours[i] % 8760 for i in group) for group in groups]
        self.assertEqual(sum(map(len, phases)), 8760)
        self.assertEqual(len(set.union(*phases)), 8760)
        for bad in [[1.5], [-1], []]:
            with self.assertRaises(ValueError):
                g.seasonal_folds(bad)

    def test_entry_points(self):
        root = Path(__file__).resolve().parent
        for name, calls in [('Electricity-Heat-Scenarios-of-GDHC-using-DL.py', 1),
                            ('TEA-LCA-LCOE-NPV-GHG-of-GDHC-using-DL.py', 2)]:
            script = (root / name).read_text(encoding='utf8')
            compile(script, name, 'exec')
            self.assertIn('checks.seasonal_folds(time)', script)
            self.assertNotIn('train_test_split', script)
            self.assertNotIn('pinn_model.save', script)
            self.assertNotIn('ModelCheckpoint', script)
            self.assertEqual(script.count('checks.prediction_kw('), calls)
            self.assertEqual(script.count('target_scaler.inverse_transform('), calls)
            self.assertIn('checks.training_pairs(X_train, y_train)', script)
        self.assertIn('checks.evaluate_chp(', script)
        self.assertNotIn('total_lifetime_electricity', script)
        self.assertIn("analysis['gross_kwh_y'] * project_lifetime", script)


if __name__ == '__main__':
    unittest.main()
