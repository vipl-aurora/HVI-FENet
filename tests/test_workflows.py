import os
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, RandomCrop, RandomHorizontalFlip, ToTensor

from checkpoints import (capture_rng, model_from_checkpoint, read_checkpoint,
                         restore_rng)
from data.data import get_eval_set
from data.LOLdataset import LOLDatasetFromFolder
from data.fivek import FiveKDatasetFromFolder
from data.SICE_blur_SID import SIDDatasetFromFolder, SICEDatasetFromFolder
from data.options import option
from data.util import paired_files, evaluation_targets
from eval import eval as evaluate
from measure import metrics
from net.HVIFENet import HVIFENet

ROOT = Path(__file__).resolve().parents[1]


def image(path, value=80, size=(19, 17)):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = np.random.default_rng(value).integers(0, 220, (size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(pixels).save(path)
    return path


class DataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_dynamic_pairs_and_synchronized_crops(self):
        for name in ['z.png', 'a.png', 'nested/b.PNG']:
            image(self.root / 'low' / name)
            image(self.root / 'high' / name)
        transform = Compose([RandomCrop(16), RandomHorizontalFlip(), ToTensor()])
        dataset = LOLDatasetFromFolder(self.root, transform)
        self.assertEqual(len(dataset), 3)
        self.assertEqual(Path(dataset.pairs[0][0]).name, 'a.png')
        for low, high, *_ in dataset:
            torch.testing.assert_close(low, high)
        (self.root / 'high/a.png').unlink()
        with self.assertRaisesRegex(ValueError, 'Unpaired'):
            LOLDatasetFromFolder(self.root)

    def test_empty_and_duplicate_identities_fail(self):
        (self.root / 'low').mkdir()
        (self.root / 'high').mkdir()
        with self.assertRaisesRegex(ValueError, 'No images'):
            LOLDatasetFromFolder(self.root)
        image(self.root / 'low/a.jpg')
        image(self.root / 'low/a.png')
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            LOLDatasetFromFolder(self.root)

    def test_fivek_argument_alias_and_jpeg_pairs(self):
        args = option().parse_args(['--data_test_fivek', 'custom'])
        self.assertEqual(args.data_val_fivek, 'custom')
        image(self.root / 'input/a.JPG')
        image(self.root / 'target/a.jpg')
        self.assertEqual(len(FiveKDatasetFromFolder(self.root)), 1)

    def test_exif_rotation_aligns_fivek_pairs(self):
        source = image(self.root / 'input/a.jpg', size=(24, 16))
        with Image.open(source) as original:
            exif = original.getexif()
            exif[274] = 6
            original.save(source, exif=exif)
        (self.root / 'target').mkdir()
        with Image.open(source) as original:
            ImageOps.exif_transpose(original).save(self.root / 'target/a.png')
        low, high, *_ = FiveKDatasetFromFolder(self.root, ToTensor())[0]
        self.assertEqual(low.shape, (3, 24, 16))
        torch.testing.assert_close(low, high)

    def test_sid_one_target_per_scene_and_sice_labels(self):
        image(self.root / 'short/00001/low_a.png')
        image(self.root / 'short/00001/low_b.png')
        image(self.root / 'long/00001/gt.png')
        self.assertEqual(len(SIDDatasetFromFolder(self.root)), 2)
        image(self.root / 'long/00001/other.png')
        with self.assertRaisesRegex(ValueError, 'unambiguous'):
            SIDDatasetFromFolder(self.root)
        image(self.root / 'sice/train/1/a.png')
        image(self.root / 'sice/train/1/b.png')
        image(self.root / 'sice/label/1.JPG')
        self.assertEqual(len(SICEDatasetFromFolder(self.root / 'sice/train')), 2)

    def test_validation_target_bank_and_missing_targets(self):
        image(self.root / 'input/a.png')
        image(self.root / 'targets/a.png')
        image(self.root / 'targets/unused.png')
        with self.assertRaisesRegex(ValueError, 'Unpaired'):
            paired_files(self.root / 'input', self.root / 'targets')
        selected = evaluation_targets(self.root / 'input', self.root / 'targets', allow_extra_targets=True)
        self.assertEqual(set(selected), {'a'})
        (self.root / 'targets/a.png').unlink()
        with self.assertRaisesRegex(ValueError, 'missing targets'):
            evaluation_targets(self.root / 'input', self.root / 'targets', allow_extra_targets=True)

    def test_audited_sice_rotation_preserves_original_files(self):
        source = image(self.root / 'train/487/1.png', size=(24, 16))
        original = source.read_bytes()
        (self.root / 'label').mkdir()
        with Image.open(source) as low:
            low.transpose(Image.Transpose.ROTATE_270).save(self.root / 'label/487.png')
        dataset = SICEDatasetFromFolder(self.root / 'train', ToTensor())
        low, high, *_ = dataset[0]
        torch.testing.assert_close(low, high)
        self.assertEqual(source.read_bytes(), original)


class WorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_rng_round_trip(self):
        state = capture_rng()
        expected = (random.random(), np.random.rand(), torch.rand(3))
        restore_rng(state)
        self.assertEqual(expected[0], random.random())
        self.assertEqual(expected[1], np.random.rand())
        torch.testing.assert_close(expected[2], torch.rand(3))

    def test_ablation_metadata_and_legacy_loading(self):
        for igfe, mse, guidance in [(True, True, False), (False, False, True), (True, False, True)]:
            config = dict(use_igfe=igfe, use_mse=mse, use_illumination_guidance=guidance)
            model = HVIFENet(**config)
            path = self.root / 'model.pth'
            torch.save({'model': model.state_dict(), 'model_config': config}, path)
            restored, actual = model_from_checkpoint(read_checkpoint(path))
            self.assertEqual(actual, config)
            self.assertEqual(restored(torch.rand(1, 3, 16, 24)).shape, (1, 3, 16, 24))
        legacy, config = model_from_checkpoint(HVIFENet(use_igfe=False, use_mse=False).state_dict())
        self.assertFalse(config['use_igfe'])
        self.assertFalse(config['use_mse'])

    def test_eval_infer_equivalence_odd_sizes_and_state_restoration(self):
        image(self.root / 'input/sub/a.JPG')
        model = HVIFENet()
        config = dict(use_igfe=True, use_mse=True, use_illumination_guidance=True)
        path = self.root / 'model.pth'
        torch.save({'model': model.state_dict(), 'model_config': config}, path)
        model.train()
        model.trans.gated = True
        model.trans.alpha_s = 1.7
        loader = DataLoader(get_eval_set(self.root / 'input'), batch_size=1)
        evaluate(model, loader, None, self.root / 'eval')
        self.assertTrue(model.training)
        self.assertTrue(model.trans.gated)
        self.assertEqual(model.trans.alpha_s, 1.7)
        self.assertTrue(torch.is_grad_enabled())
        self.run_cli('infer.py', '--checkpoint', path, '--input_dir', self.root / 'input',
                     '--output_dir', self.root / 'infer', '--device', 'cpu')
        with Image.open(self.root / 'eval/sub/a.png') as left, Image.open(self.root / 'infer/sub/a.png') as right:
            self.assertEqual(left.size, (19, 17))
            np.testing.assert_array_equal(np.asarray(left), np.asarray(right))
        # Error paths must restore transform and training mode too.
        with self.assertRaises(FileNotFoundError):
            evaluate(model, loader, self.root / 'absent.pth', self.root / 'error')
        self.assertTrue(model.training)

    def test_metrics_mixed_extensions_empty_and_shape_mismatch(self):
        target = image(self.root / 'target/a.JPG')
        with Image.open(target) as im:
            (self.root / 'output').mkdir()
            im.save(self.root / 'output/a.png')
        scores = metrics(self.root / 'output', self.root / 'target', compute_lpips=False)
        self.assertAlmostEqual(scores[1], 1.0)
        self.assertGreater(scores[0], 100)
        image(self.root / 'output/a.png', size=(24, 24))
        with self.assertRaisesRegex(ValueError, 'dimensions differ'):
            metrics(self.root / 'output', self.root / 'target', compute_lpips=False)
        (self.root / 'empty').mkdir()
        with self.assertRaisesRegex(ValueError, 'No images'):
            metrics(self.root / 'empty', self.root / 'target', compute_lpips=False)

    def run_cli(self, script, *args):
        environment = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
        result = subprocess.run([sys.executable, str(ROOT / script), *map(str, args)],
                                cwd=ROOT, env=environment, capture_output=True, text=True, timeout=180)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    def test_training_resume_matches_uninterrupted_run(self):
        for name in ['a.png', 'b.png']:
            image(self.root / 'train/low' / name, size=(24, 24))
            image(self.root / 'train/high' / name, value=100, size=(24, 24))
        image(self.root / 'val/low/a.png', size=(19, 17))
        image(self.root / 'val/high/a.png', value=100, size=(19, 17))
        common = ['--device', 'cpu', '--nEpochs', '3', '--batchSize', '1', '--cropSize', '16',
                  '--threads', '0', '--P_weight', '0', '--skip_lpips', 'true', '--snapshots', '1',
                  '--data_train_lol_v1', self.root / 'train',
                  '--data_val_lol_v1', self.root / 'val/low',
                  '--data_valgt_lol_v1', self.root / 'val/high']
        legacy = self.root / 'legacy.pth'
        torch.save(HVIFENet(use_illumination_guidance=False).state_dict(), legacy)
        self.run_cli('train.py', *common, '--init_checkpoint', legacy,
                     '--use_illumination_guidance', 'false', '--checkpoint_dir', self.root / 'full',
                     '--val_folder', self.root / 'full_results')
        self.run_cli('train.py', *common, '--resume', self.root / 'full/epoch_1.pth',
                     '--checkpoint_dir', self.root / 'resumed', '--val_folder', self.root / 'resumed_results')
        full = read_checkpoint(self.root / 'full/latest.pth')
        resumed = read_checkpoint(self.root / 'resumed/latest.pth')
        self.assertEqual(resumed['epoch'], 3)
        self.assertFalse(full['model_config']['use_illumination_guidance'])
        self.assertFalse(resumed['model_config']['use_illumination_guidance'])
        self.assertEqual(full['history'], resumed['history'])
        self.assertEqual(full['scheduler'], resumed['scheduler'])
        for key in full['model']:
            torch.testing.assert_close(full['model'][key], resumed['model'][key], rtol=0, atol=0)
        self.assertTrue((self.root / 'resumed/best.pth').is_file() or (self.root / 'full/best.pth').is_file())
        self.assertTrue((self.root / 'resumed_results/metrics.json').is_file())


if __name__ == '__main__':
    unittest.main()
