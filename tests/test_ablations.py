"""Behavioral checks for guided/unguided frequency-enhancement experiments."""
import copy
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from checkpoints import MODEL_FLAGS, model_from_checkpoint, read_checkpoint
from net.HVIFENet import HVIFENet
from net.IGFE import IGFE


ROOT = Path(__file__).resolve().parents[1]


class AblationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_unguided_igfe_has_no_intensity_dependency(self):
        block = IGFE(4, use_illumination_guidance=False)
        block.scale.data.fill_(0.25)
        features = torch.randn(1, 4, 13, 17, requires_grad=True)
        intensity = torch.randn_like(features, requires_grad=True)
        output = block(features)
        torch.testing.assert_close(output, block(features, intensity), rtol=0, atol=0)
        torch.testing.assert_close(output, block(features, intensity + 10), rtol=0, atol=0)
        block(features, intensity).square().mean().backward()
        self.assertIsNone(intensity.grad)
        self.assertGreater(block.spectral_encode.weight.grad.abs().sum().item(), 0)
        self.assertFalse(any('guidance' in key for key in block.state_dict()))
        with self.assertRaisesRegex(ValueError, 'constructed without'):
            block(features, intensity, True)

    def test_guided_igfe_uses_intensity_and_trains_both_guides(self):
        block = IGFE(4, use_illumination_guidance=True)
        # The default zero residual scale would hide either guide's effect.
        block.scale.data.fill_(0.25)
        features = torch.randn(1, 4, 13, 17)
        intensity = torch.randn_like(features, requires_grad=True)
        output = block(features, intensity)
        self.assertFalse(torch.allclose(output, block(features, intensity + 10)))
        output.square().mean().backward()
        for gradient in (intensity.grad, block.spatial_guidance[0].weight.grad,
                         block.channel_guidance[1].weight.grad):
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(gradient.abs().sum().item(), 0)
        with self.assertRaisesRegex(ValueError, 'requires intensity'):
            block(features)

    def test_all_module_combinations_forward_and_backward(self):
        for igfe, guidance, mse in itertools.product((False, True), repeat=3):
            with self.subTest(igfe=igfe, guidance=guidance, mse=mse):
                model = HVIFENet(channels=[8, 8, 16, 32], use_igfe=igfe,
                                 use_illumination_guidance=guidance, use_mse=mse)
                if igfe:
                    model.igfe1.scale.data.fill_(0.1)
                    model.igfe2.scale.data.fill_(0.1)
                output = model(torch.rand(1, 3, 16, 24))
                self.assertEqual(output.shape, (1, 3, 16, 24))
                output.square().mean().backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()
                                    if p.grad is not None))
                self.assertEqual(hasattr(model, 'igfe1'), igfe)
                self.assertEqual(hasattr(model, 'mse4'), mse)
                if igfe:
                    self.assertEqual(hasattr(model.igfe1, 'spatial_guidance'), guidance)

    def test_old_unguided_checkpoint_preserves_optimizer_and_predictions(self):
        # Earlier unguided runs registered guides but bypassed them in forward.
        model = HVIFENet(use_mse=False)
        model.use_illumination_guidance = False
        config = dict(use_igfe=True, use_illumination_guidance=False, use_mse=False)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        inputs = torch.rand(1, 3, 16, 24)
        model(inputs).square().mean().backward()
        optimizer.step()
        restored, actual = model_from_checkpoint({'model': model.state_dict(), 'model_config': config})
        self.assertEqual(actual, config)
        restored_optimizer = torch.optim.Adam(restored.parameters(), lr=1e-4)
        restored_optimizer.load_state_dict(copy.deepcopy(optimizer.state_dict()))
        for network, opt in ((model, optimizer), (restored, restored_optimizer)):
            opt.zero_grad(set_to_none=True)
            network(inputs).square().mean().backward()
            opt.step()
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, restored.state_dict()[key], rtol=0, atol=0)

    def test_cli_training_and_evaluation_for_both_guidance_modes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pixels = np.random.default_rng(42).integers(20, 220, (16, 24, 3), dtype=np.uint8)
            for split in ('train', 'val'):
                for exposure in ('low', 'high'):
                    folder = root / split / exposure
                    folder.mkdir(parents=True)
                    Image.fromarray(pixels // 2 if exposure == 'low' else pixels).save(folder / 'a.png')
            for guided in (False, True):
                with self.subTest(guided=guided):
                    run = root / ('guided' if guided else 'unguided')
                    result = self.run_cli(
                        'train.py', '--device', 'cpu', '--nEpochs', '1', '--batchSize', '1',
                        '--cropSize', '16', '--threads', '0', '--P_weight', '0',
                        '--skip_lpips', 'true', '--use_igfe', 'true',
                        '--use_illumination_guidance', str(guided).lower(),
                        '--use_mse', 'false', '--use_component_loss', 'false',
                        '--data_train_lol_v1', root / 'train', '--data_val_lol_v1', root / 'val/low',
                        '--data_valgt_lol_v1', root / 'val/high', '--checkpoint_dir', run / 'weights',
                        '--val_folder', run / 'results')
                    self.assertIn('IGFE: ' + ('with guidance' if guided else 'without guidance'), result.stdout)
                    checkpoint = read_checkpoint(run / 'weights/best.pth')
                    config = dict(use_igfe=True, use_illumination_guidance=guided, use_mse=False)
                    self.assertEqual(checkpoint['model_config'], config)
                    self.assertFalse(checkpoint['train_config']['use_component_loss'])
                    history = json.loads((run / 'results/metrics.json').read_text())
                    for flag in MODEL_FLAGS:
                        self.assertEqual(history['config'][flag], config[flag])
                    restored, _ = model_from_checkpoint(checkpoint)
                    self.assertEqual(hasattr(restored.igfe1, 'spatial_guidance'), guided)
                    # No ablation flags at evaluation: the checkpoint restores them.
                    self.run_cli('eval.py', '--checkpoint', run / 'weights/best.pth',
                                 '--input_dir', root / 'val/low', '--output_dir', run / 'eval',
                                 '--device', 'cpu', '--threads', '0')
                    with Image.open(run / 'eval/a.png') as actual, Image.open(
                            run / 'results/validation/epoch_1/a.png') as expected:
                        np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))

    def run_cli(self, script, *args):
        environment = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
        result = subprocess.run([sys.executable, str(ROOT / script), *map(str, args)],
                                cwd=ROOT, env=environment, capture_output=True, text=True, timeout=180)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result


if __name__ == '__main__':
    unittest.main()
