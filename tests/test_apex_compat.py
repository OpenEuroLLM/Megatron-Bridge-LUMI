"""Tests for megatron_bridge.patches.apex_compat."""

import sys
import unittest
import torch


class TestApexCompat(unittest.TestCase):
    def setUp(self):
        # Ensure apex is NOT in sys.modules so the stubs are installed.
        for key in list(sys.modules.keys()):
            if key.startswith("apex"):
                del sys.modules[key]
        # Reset patch state.
        import megatron_bridge.patches.apex_compat as ac
        ac._PATCHED = False

    def test_patch_apex_installs_modules(self):
        from megatron_bridge.patches.apex_compat import patch_apex
        patch_apex()
        self.assertIn("apex", sys.modules)
        self.assertIn("apex.normalization", sys.modules)
        self.assertIn("apex.normalization.fused_layer_norm", sys.modules)
        self.assertIn("apex.contrib.layer_norm.layer_norm", sys.modules)
        self.assertIn("apex.optimizers", sys.modules)
        self.assertIn("apex.multi_tensor_apply", sys.modules)
        self.assertIn("apex.clip_grad", sys.modules)

    def test_fused_layer_norm_affine_function(self):
        from megatron_bridge.patches.apex_compat import patch_apex, _FusedLayerNormAffineFunction
        patch_apex()

        x = torch.randn(4, 8, requires_grad=True)
        weight = torch.ones(8, requires_grad=True)
        bias = torch.zeros(8, requires_grad=True)
        out = _FusedLayerNormAffineFunction.apply(x, weight, bias, (8,), 1e-5)
        self.assertEqual(out.shape, x.shape)
        # Check gradients flow.
        out.sum().backward()
        self.assertIsNotNone(x.grad)

    def test_fast_layer_norm_fn(self):
        from megatron_bridge.patches.apex_compat import patch_apex, _FastLayerNormFN
        patch_apex()

        x = torch.randn(4, 8, requires_grad=True)
        weight = torch.ones(8, requires_grad=True)
        bias = torch.zeros(8, requires_grad=True)
        out = _FastLayerNormFN.apply(x, weight, bias, 1e-5)
        self.assertEqual(out.shape, x.shape)

    def test_fused_adam_is_adamw(self):
        from megatron_bridge.patches.apex_compat import patch_apex, _FusedAdam
        patch_apex()

        model = torch.nn.Linear(4, 4)
        opt = _FusedAdam(model.parameters(), lr=1e-3)
        self.assertIsInstance(opt, torch.optim.AdamW)

    def test_clip_grad_norm_fp32(self):
        from megatron_bridge.patches.apex_compat import _clip_grad_norm_fp32
        p = torch.nn.Parameter(torch.randn(4, 4))
        p.grad = torch.randn(4, 4)
        norm = _clip_grad_norm_fp32([p], max_norm=1.0)
        self.assertIsInstance(norm, torch.Tensor)

    def test_patch_is_idempotent(self):
        from megatron_bridge.patches.apex_compat import patch_apex
        patch_apex()
        patch_apex()  # Second call should not raise.
        self.assertIn("apex", sys.modules)

    def test_multi_tensor_applier_callable(self):
        from megatron_bridge.patches.apex_compat import patch_apex, _multi_tensor_applier
        patch_apex()
        # Should not raise when called.
        called_with = []

        def dummy_op(flag, tensor_lists, *args):
            called_with.append(tensor_lists)

        a = torch.randn(3)
        b = torch.randn(3)
        flag = torch.zeros(1, dtype=torch.int32)
        _multi_tensor_applier(dummy_op, flag, [[a], [b]])
        self.assertEqual(len(called_with), 1)


class TestApexCompatImportedApex(unittest.TestCase):
    """When real apex IS available, the stubs should NOT be installed."""

    def test_real_apex_not_overwritten(self):
        # Create a fake 'real' apex module.
        fake_apex = type(sys)("apex")
        fake_apex.__version__ = "99.0.0"
        sys.modules["apex"] = fake_apex

        import megatron_bridge.patches.apex_compat as ac
        ac._PATCHED = False
        ac.patch_apex()

        # Verify we did NOT install the stub (the real module is still there).
        self.assertIs(sys.modules["apex"], fake_apex)

        # Cleanup.
        del sys.modules["apex"]
        ac._PATCHED = False


if __name__ == "__main__":
    unittest.main()
