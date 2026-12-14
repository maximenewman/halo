"""Roofline peaks by exact device name: a listed GPU gets its own peak, and a variant or unknown device gets none."""

import unittest

from assay.kernel.hardware import dram_peak_bytes_per_s


class HardwareTest(unittest.TestCase):
    def test_listed_devices_get_their_own_peak(self):
        self.assertEqual(dram_peak_bytes_per_s("NVIDIA H200"), 4.8e12)
        self.assertEqual(dram_peak_bytes_per_s("NVIDIA H100 80GB HBM3"), 3.35e12)
        self.assertEqual(dram_peak_bytes_per_s("NVIDIA H100 PCIe"), 2.0e12)
        self.assertEqual(dram_peak_bytes_per_s("NVIDIA A100-SXM4-80GB"), 2.039e12)

    def test_variants_and_unknown_devices_get_none(self):
        for name in ("NVIDIA H100 NVL", "NVIDIA GH200 480GB", "NVIDIA A100 80GB PCIe", "NVIDIA GeForce RTX 3050"):
            self.assertIsNone(dram_peak_bytes_per_s(name), name)


if __name__ == "__main__":
    unittest.main()
