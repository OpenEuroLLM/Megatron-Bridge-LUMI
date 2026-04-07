"""Tests for megatron_bridge top-level apply_patches."""

import os
import sys
import unittest
from unittest.mock import patch


class TestApplyPatches(unittest.TestCase):
    def setUp(self):
        # Reset the module-level state before each test.
        import megatron_bridge as mb
        mb._PATCHES_APPLIED = False
        # Also reset individual patch states.
        for mod_name in [
            "megatron_bridge.patches.apex_compat",
            "megatron_bridge.patches.te_compat",
            "megatron_bridge.patches.fused_kernels_compat",
        ]:
            if mod_name in sys.modules:
                sys.modules[mod_name]._PATCHED = False

    def test_apply_patches_noop_on_non_rocm(self):
        """apply_patches() without force does nothing on a non-ROCm build."""
        with patch("megatron_bridge.is_rocm_available", return_value=False):
            import megatron_bridge as mb
            mb._PATCHES_APPLIED = False
            mb.apply_patches()
            # Should complete without raising.
            self.assertTrue(mb._PATCHES_APPLIED)

    def test_apply_patches_force_on_non_rocm(self):
        """force=True should apply patches even on non-ROCm."""
        with patch("megatron_bridge.is_rocm_available", return_value=False):
            import megatron_bridge as mb
            mb._PATCHES_APPLIED = False
            mb.apply_patches(force=True)
            self.assertTrue(mb._PATCHES_APPLIED)
            self.assertIn("apex", sys.modules)
            self.assertIn("transformer_engine", sys.modules)

    def test_apply_patches_idempotent(self):
        with patch("megatron_bridge.is_rocm_available", return_value=False):
            import megatron_bridge as mb
            mb._PATCHES_APPLIED = False
            mb.apply_patches(force=True)
            mb.apply_patches(force=True)  # Second call should not raise.

    def test_version_string(self):
        import megatron_bridge as mb
        self.assertIsInstance(mb.__version__, str)
        self.assertTrue(mb.__version__)


if __name__ == "__main__":
    unittest.main()
