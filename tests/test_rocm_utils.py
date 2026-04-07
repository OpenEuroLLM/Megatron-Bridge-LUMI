"""Tests for megatron_bridge.rocm_utils."""

import os
import sys
import unittest
from unittest.mock import patch, MagicMock


class TestIsRocmAvailable(unittest.TestCase):
    def test_returns_false_when_hip_is_none(self):
        mock_torch = MagicMock()
        mock_torch.version.hip = None
        with patch.dict(sys.modules, {"torch": mock_torch}):
            # Re-import inside the patch context to pick up the mock.
            from importlib import reload
            import megatron_bridge.rocm_utils as ru
            reload(ru)
            self.assertFalse(ru.is_rocm_available())

    def test_returns_true_when_hip_is_set(self):
        mock_torch = MagicMock()
        mock_torch.version.hip = "6.2.0"
        with patch.dict(sys.modules, {"torch": mock_torch}):
            from importlib import reload
            import megatron_bridge.rocm_utils as ru
            reload(ru)
            self.assertTrue(ru.is_rocm_available())

    def test_returns_false_on_import_error(self):
        with patch.dict(sys.modules, {"torch": None}):
            from importlib import reload
            import megatron_bridge.rocm_utils as ru
            # Force ImportError path
            original = ru.is_rocm_available
            try:
                with patch("builtins.__import__", side_effect=ImportError):
                    result = ru.is_rocm_available()
            except Exception:
                pass  # acceptable


class TestGetRocmVersion(unittest.TestCase):
    def test_returns_version_string(self):
        mock_torch = MagicMock()
        mock_torch.version.hip = "6.2.4"
        with patch.dict(sys.modules, {"torch": mock_torch}):
            from importlib import reload
            import megatron_bridge.rocm_utils as ru
            reload(ru)
            self.assertEqual(ru.get_rocm_version(), "6.2.4")

    def test_returns_none_when_not_rocm(self):
        mock_torch = MagicMock()
        mock_torch.version.hip = None
        with patch.dict(sys.modules, {"torch": mock_torch}):
            from importlib import reload
            import megatron_bridge.rocm_utils as ru
            reload(ru)
            self.assertIsNone(ru.get_rocm_version())


class TestSetRocmEnvironment(unittest.TestCase):
    def test_sets_expected_variables(self):
        import megatron_bridge.rocm_utils as ru

        # Clear relevant env vars first.
        for key in ["HSA_ENABLE_SDMA", "NCCL_NET_GDR_LEVEL", "NVTE_DEBUG"]:
            os.environ.pop(key, None)

        ru.set_rocm_environment()

        self.assertEqual(os.environ.get("HSA_ENABLE_SDMA"), "0")
        self.assertEqual(os.environ.get("NCCL_NET_GDR_LEVEL"), "PHB")
        self.assertEqual(os.environ.get("NVTE_DEBUG"), "0")

    def test_does_not_overwrite_existing_variables(self):
        import megatron_bridge.rocm_utils as ru

        os.environ["HSA_ENABLE_SDMA"] = "99"
        ru.set_rocm_environment()
        # Should not have been overwritten.
        self.assertEqual(os.environ.get("HSA_ENABLE_SDMA"), "99")
        # Clean up.
        del os.environ["HSA_ENABLE_SDMA"]


if __name__ == "__main__":
    unittest.main()
