import json
import unittest
from pathlib import Path

import torch
import torch_flux


class CoverageRegistryTest(unittest.TestCase):
    def test_native_entries_are_registered(self):
        manifest = Path(__file__).resolve().parents[1] / "coverage.json"
        registry = json.loads(manifest.read_text(encoding="utf-8"))
        self.assertEqual(registry["pytorch"], torch.__version__)
        names = [entry["schema"] for entry in registry["operators"]]
        self.assertEqual(len(names), len(set(names)))
        registered = {name for name in torch._C._dispatch_get_registrations_for_dispatch_key("PrivateUse1")
                      if name.startswith("aten::")}
        self.assertEqual(set(names), registered)
        for entry in registry["operators"]:
            self.assertIn(entry["dtype_set"], registry["dtype_sets"])
        for name in names:
            with self.subTest(schema=name):
                self.assertTrue(torch._C._dispatch_has_kernel_for_dispatch_key(name, "PrivateUse1"))
