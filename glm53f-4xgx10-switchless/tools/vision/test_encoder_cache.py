"""CPU tests of the GLM-5.3 vision encoder's span-row SHA-256 LRU cache.

    python3 -m unittest discover -s tools/vision -p test_encoder_cache.py -v

Rows are bf16 x 4096 (8 KiB/row), so 50 rows = 400 KiB and 200 rows = 1.6 MiB.
"""
import base64
import os
import sys
import unittest

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from test_encoder_limits import load_encoder  # noqa: E402


def image(rows, variant=0):
    return {"url": "data:image/png;base64," +
            base64.b64encode(((" " * variant) + str(rows)).encode()).decode()}


class CacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enc = load_encoder(max_rows=40000, cache_mb=1)
        enc = cls.enc

        def encode(pv, gthw, n_rows, grid):  # 8 KiB/row = bf16 x 4096
            enc.calls.append(pv)
            return torch.zeros((n_rows, 4096), dtype=torch.bfloat16), grid

        enc.encode = encode

    def setUp(self):
        self.enc.calls.clear()
        self.enc.measured.clear()
        self.enc._cache.clear()
        self.enc._cache_bytes = 0

    def test_a_repeated_image_is_served_from_the_cache(self):
        req = {"images": [image(50)]}
        out1, data1 = self.enc.handle(req)
        out2, data2 = self.enc.handle(req)
        self.assertFalse(out1[0].get("cached"))
        self.assertTrue(out2[0].get("cached"))
        self.assertEqual(out2[0]["ms"], 0.0)
        self.assertEqual(out2[0]["hash"], out1[0]["hash"])
        self.assertEqual(data1, data2)
        self.assertEqual(len(self.enc.calls), 1)
        self.assertEqual(len(self.enc.measured), 1)

    def test_another_image_is_encoded(self):
        self.enc.handle({"images": [image(50)]})
        self.enc.handle({"images": [image(50, 1)]})
        self.assertEqual(len(self.enc.calls), 2)
        self.assertEqual(len(self.enc._cache), 2)

    def test_an_image_over_the_budget_is_not_kept(self):
        # 200 rows * 8 KiB = 1.6 MiB > 1 MiB budget
        out1, _ = self.enc.handle({"images": [image(200)]})
        self.assertFalse(out1[0].get("cached"))
        self.assertEqual(self.enc._cache_bytes, 0)
        self.assertEqual(len(self.enc._cache), 0)
        out2, _ = self.enc.handle({"images": [image(200)]})
        self.assertFalse(out2[0].get("cached"))
        self.assertEqual(len(self.enc.calls), 2)

    def test_the_oldest_goes_at_the_budget(self):
        # 50 rows * 8 KiB = 400 KiB: two fit in 1 MiB, third evicts first
        for v in (0, 1, 2):
            self.enc.handle({"images": [image(50, v)]})
        self.assertEqual(len(self.enc._cache), 2)
        self.assertEqual(len(self.enc.calls), 3)
        self.enc.handle({"images": [image(50, 0)]})
        self.assertEqual(len(self.enc.calls), 4)
        self.enc.handle({"images": [image(50, 2)]})
        self.assertEqual(len(self.enc.calls), 4)
        self.assertLessEqual(self.enc._cache_bytes, 1 << 20)

    def test_the_cache_is_off_at_budget_zero(self):
        enc = load_encoder(max_rows=40000, cache_mb=0)

        def encode(pv, gthw, n_rows, grid):
            enc.calls.append(pv)
            return torch.zeros((n_rows, 4096), dtype=torch.bfloat16), grid

        enc.encode = encode
        enc.handle({"images": [image(50)]})
        out2, _ = enc.handle({"images": [image(50)]})
        self.assertFalse(out2[0].get("cached"))
        self.assertEqual(len(enc.calls), 2)


if __name__ == "__main__":
    unittest.main()
