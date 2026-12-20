import json
import re
import unittest

from analysis.simulate import HERE, HTML, inputs, read, scenario


class TestSimulation(unittest.TestCase):
    def test_published_data(self):
        rows = list(inputs())
        self.assertEqual(len(rows), 12)
        payload = re.search(r'<script id="data" type="application/json">(.*?)</script>', HTML.read_text())
        self.assertEqual(json.loads(payload[1]), rows)
        table = read(HERE / "scenarios.csv")
        self.assertEqual(len(table), 60)
        for actual, expected in zip(table, (scenario(d, u / 100) for d in rows for u in (50, 0, 25, 75, 100))):
            for field, value in expected.items():
                if field == "endpoint":
                    self.assertEqual(actual[field], value)
                else:
                    self.assertAlmostEqual(float(actual[field]), value)

    def test_default_and_boundaries(self):
        vascular, circulatory = [scenario(d) for d in inputs() if d["percent"] == 10]
        self.assertEqual(vascular["shared"], 133)
        self.assertEqual(vascular["expected_delta_per1000"], 0)
        self.assertAlmostEqual(vascular["clinical_expected_per1000"], 22 * 60 / 1911)
        self.assertAlmostEqual(vascular["image_p_at_least_one"], 1 - (1 - 22 / 191 * .06)**100)
        self.assertAlmostEqual(circulatory["expected_delta_per1000"], 4 * 60 / 1911)
        for row in inputs():
            for u, r in [(0, .12), (.5, 0)]:
                result = scenario(row, u, r)
                for key in ("image_p_at_least_one", "clinical_expected_per1000", "expected_delta_per1000"):
                    self.assertEqual(result[key], 0)
            with self.assertRaises(ValueError):
                scenario(row, 1.1)
