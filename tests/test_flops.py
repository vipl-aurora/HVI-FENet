"""Analytical checks for the model's real, complex and FFT counting rules."""
import math
import unittest

import torch
from torch.nn import functional as F

from net.HVIFENet import HVIFENet
from tools.profile_flops import FlopCounter, profile_model


class FlopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_conv_linear_and_attention_mac_convention(self):
        image = torch.ones(2, 4, 8, 8)
        weight = torch.ones(6, 2, 3, 3)
        bias = torch.ones(6)
        left, right = torch.ones(2, 3, 5, 7), torch.ones(2, 3, 7, 9)
        with torch.no_grad(), FlopCounter() as counter:
            output = F.conv2d(image, weight, bias, groups=2)
            F.linear(torch.ones(3, 5), torch.ones(7, 5), torch.ones(7))
            left @ right
        self.assertEqual(counter.macs['conv2d'], output.numel() * 2 * 3 * 3)
        self.assertEqual(counter.macs['linear'], 3 * 7 * 5)
        self.assertEqual(counter.macs['matmul'], 2 * 3 * 5 * 9 * 7)
        for name, macs in counter.macs.items():
            self.assertEqual(counter.flops[name], 2 * macs)
        self.assertEqual(counter.flops['bias_add'], output.numel() + 3 * 7)
        self.assertFalse(counter.unsupported)

    def test_fft_body_normalization_and_hermitian_complex_arithmetic(self):
        image = torch.ones(2, 3, 8, 16)
        with torch.no_grad(), FlopCounter() as counter:
            spectrum = torch.fft.fft2(image, norm='ortho')
            torch.fft.ifft2(spectrum, norm='ortho').real
            (spectrum + spectrum.conj()) * .5
        count = image.numel()
        self.assertEqual(counter.flops['fft_reference'], 2 * 5 * count * math.log2(8 * 16))
        self.assertEqual(counter.flops['fft_normalization'], 2 * 2 * count)
        self.assertEqual(counter.flops['complex_elementwise'], 4 * count)
        self.assertEqual(len(counter.fft_calls), 2)
        self.assertEqual(counter.fft_calls[0]['input_dtype'], 'torch.float32')
        self.assertEqual(counter.fft_calls[1]['input_dtype'], 'torch.complex64')
        self.assertFalse(counter.unsupported)

    def test_complex_multiplication_is_six_real_flops_not_one(self):
        left = torch.ones(2, 3, dtype=torch.complex64)
        right = torch.ones_like(left)
        with torch.no_grad(), FlopCounter() as counter:
            left * right
            left * .5
            left + right
        self.assertEqual(counter.flops['complex_elementwise'], left.numel() * (6 + 2 + 2))

    def test_special_functions_are_not_silently_counted_as_zero_cost(self):
        value = torch.ones(2, 3)
        with torch.no_grad(), FlopCounter() as counter:
            torch.sin(value)
            torch.sqrt(value)
            torch.sigmoid(value)
            F.gelu(value)
        self.assertEqual(counter.special, {'sin': 6, 'sqrt': 6, 'exp': 6, 'erf': 6})
        self.assertEqual(counter.flops['nonlinear_arithmetic'], 6 * (2 + 4))
        self.assertFalse(counter.unsupported)

    def test_reductions_normalization_and_bilinear(self):
        image = torch.ones(2, 3, 8, 16)
        with torch.no_grad(), FlopCounter() as counter:
            image.mean(dim=1)
            image.sum(dim=-1)
            F.normalize(image, dim=-1)
            F.softmax(image, dim=-1)
            F.interpolate(image, size=(16, 32), mode='bilinear', align_corners=False)
        self.assertEqual(counter.flops['reductions'], image.numel() + image.numel() - 2 * 3 * 8)
        self.assertEqual(counter.flops['normalization_arithmetic'], 3 * image.numel() - 2 * 3 * 8)
        self.assertEqual(counter.flops['nonlinear_arithmetic'], 3 * image.numel() - 2 * 3 * 8)
        self.assertEqual(counter.flops['bilinear_estimate'], 7 * 2 * 3 * 16 * 32)
        self.assertFalse(counter.unsupported)

    def test_unrecognized_operation_is_visible(self):
        image = torch.ones(2, 3)
        with torch.no_grad(), FlopCounter() as counter:
            torch.erfc(image)
        self.assertEqual(counter.unsupported, {'erfc': 1})

    def test_model_output_state_and_fft_calls_for_ablations(self):
        image = torch.rand(1, 3, 16, 24)
        for igfe, guidance, mse in ((False, False, False), (True, False, False),
                                    (True, True, False), (True, True, True)):
            with self.subTest(igfe=igfe, guidance=guidance, mse=mse):
                model = HVIFENet(use_igfe=igfe, use_illumination_guidance=guidance, use_mse=mse)
                model.train()
                model.trans.this_k = .123
                with torch.no_grad():
                    expected = model(image)
                previous_k = model.trans.this_k
                report = profile_model(model, image)
                self.assertTrue(model.training)
                self.assertEqual(model.trans.this_k, previous_k)
                with torch.no_grad():
                    actual = model(image)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                self.assertFalse(report['unsupported_ops'])
                self.assertEqual(len(report['fft_calls']), 4 if igfe else 0)
                self.assertEqual(report['parameters'], sum(p.numel() for p in model.parameters()))
                self.assertEqual(report['arithmetic_flops_estimate'], sum(report['flops_by_category'].values()))


if __name__ == '__main__':
    unittest.main()
