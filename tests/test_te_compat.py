"""Tests for megatron_bridge.patches.te_compat."""

import sys
import unittest


class TestTeCompat(unittest.TestCase):
    def setUp(self):
        for key in list(sys.modules.keys()):
            if key.startswith("transformer_engine"):
                del sys.modules[key]
        import megatron_bridge.patches.te_compat as tc
        tc._PATCHED = False

    def test_patch_installs_stub(self):
        from megatron_bridge.patches.te_compat import patch_transformer_engine
        patch_transformer_engine()
        self.assertIn("transformer_engine", sys.modules)
        te = sys.modules["transformer_engine"]
        self.assertEqual(te.__version__, "0.0.0")

    def test_patch_is_idempotent(self):
        from megatron_bridge.patches.te_compat import patch_transformer_engine
        patch_transformer_engine()
        patch_transformer_engine()
        self.assertIn("transformer_engine", sys.modules)

    def test_sub_modules_are_importable(self):
        from megatron_bridge.patches.te_compat import patch_transformer_engine
        patch_transformer_engine()
        import transformer_engine.pytorch  # should not raise


class TestTeCompatRealTE(unittest.TestCase):
    """When real TE is present, the stub should NOT replace it."""

    def test_real_te_not_overwritten(self):
        fake_te = type(sys)("transformer_engine")
        fake_te.__version__ = "1.10.0"
        sys.modules["transformer_engine"] = fake_te

        import megatron_bridge.patches.te_compat as tc
        tc._PATCHED = False
        tc.patch_transformer_engine()

        self.assertIs(sys.modules["transformer_engine"], fake_te)

        del sys.modules["transformer_engine"]
        tc._PATCHED = False


if __name__ == "__main__":
    unittest.main()
