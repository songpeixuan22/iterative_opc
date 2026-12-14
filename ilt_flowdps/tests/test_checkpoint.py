"""CPU checkpoint and workstation-policy regressions without external weights."""

from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import patch
import os

import torch

from ilt_flowdps.prior.checkpoint import load_prior
from ilt_flowdps.prior.unet import UNet2D


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        network = UNet2D(base=4)
        self.state = network.state_dict()
        self.legacy = dict(objective="rectified_flow", conditional=False,
                           model_arch=UNet2D.architecture, base=4, image_size=32,
                           epoch=2, global_step=10, model=self.state, ema=deepcopy(self.state))
        self.new = dict(stage="rf", step=16000, base_channels=4, image_size=32,
                        identity=dict(stage="rf", objective_version=2, base_channels=4, image_size=32),
                        model=self.state, ema=deepcopy(self.state))
        self.new["ema"]["out.2.bias"] = self.state["out.2.bias"] + 0.1

    def load(self, payload, grid=32):
        with patch("ilt_flowdps.prior.checkpoint.torch.load", return_value=payload) as loader:
            result = load_prior(Path("checkpoint.pt"), torch.device("cpu"), grid)
            loader.assert_called_once_with(Path("checkpoint.pt"), map_location="cpu", weights_only=True)
            return result

    def test_supported_formats_strict_ema_and_eval(self):
        for payload, expected in ((self.legacy, "legacy-ilt-rf"), (self.new, "diffusion4ilt-flow-v2")):
            model, metadata = self.load(payload)
            self.assertEqual(metadata["format"], expected)
            self.assertEqual(metadata["weights"], "ema")
            self.assertFalse(model.training)
            self.assertFalse(any(p.requires_grad for p in model.parameters()))
            torch.testing.assert_close(model.out[2].bias, payload["ema"]["out.2.bias"])

    def test_legacy_model_fallback_and_reflow(self):
        payload = dict(self.legacy, ema=None)
        _, metadata = self.load(payload)
        self.assertEqual(metadata["weights"], "model")
        payload = deepcopy(self.new)
        payload["stage"] = payload["identity"]["stage"] = "reflow"
        _, metadata = self.load(payload)
        self.assertEqual(metadata["stage"], "reflow")

    def test_incompatible_process_identity_grid_and_weights_fail(self):
        cases = [dict(self.legacy, objective="vp_sde"), dict(self.legacy, conditional=True),
                 dict(self.legacy, model_arch="unknown"), dict(self.new, stage="diffusion"),
                 dict(self.new, image_size=800), dict(self.new, ema={}),
                 dict(self.new, step=-1), dict(self.new, base_channels=0), {}, []]
        payload = deepcopy(self.new)
        payload["identity"]["objective_version"] = 1
        cases.append(payload)
        for payload in cases:
            with self.subTest(keys=list(payload)[:4]), self.assertRaises(ValueError):
                self.load(payload)
        malformed = deepcopy(self.new)
        malformed["ema"].pop("in_conv.weight")
        with self.assertRaises(RuntimeError):
            self.load(malformed)
        with self.assertRaises(ValueError):
            self.load(self.legacy, grid=64)


if __name__ == "__main__":
    unittest.main()
