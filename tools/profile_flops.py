"""Count HVI-FENet forward arithmetic, with an explicit full-complex FFT estimate.

One real MAC = two FLOPs. Special-function evaluations are reported separately,
not assigned a fictitious hardware FLOP cost. FFTs use 5*N*log2(N) real FLOPs
per full complex-equivalent transform, including for real-input fft2. This is
an algorithmic reference estimate, not a measurement of cuFFT/MKL instructions.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from torch.overrides import TorchFunctionMode
from torch.nn import functional as F

from checkpoints import MODEL_FLAGS, add_model_arguments, model_from_checkpoint, read_checkpoint
from net.HVIFENet import HVIFENet


class FlopCounter(TorchFunctionMode):
    # Data movement, shape operations, allocation and comparisons: zero
    # floating-point arithmetic by this convention, not zero execution cost.
    ZERO = set('''__get__ __getitem__ __setitem__ item numel size dim to float
        double half type_as contiguous clone detach view reshape flatten permute
        transpose unsqueeze squeeze expand expand_as repeat chunk split unbind
        cat stack complex conj real imag flip roll fft_fftshift fft_ifftshift
        pad unfold zeros_like ones_like empty_like empty zeros ones arange
        eq ne lt le gt ge clamp clamp_min clamp_max max min abs neg'''.split())

    def __init__(self):
        super().__init__()
        self.flops = Counter()
        self.macs = Counter()
        self.special = Counter()
        self.unsupported = Counter()
        self.ignored = Counter()
        self.fft_calls = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        result = func(*args, **kwargs)
        self.count(func.__name__, args, kwargs, result)
        return result

    def count(self, name, args, kwargs, output):
        def arg(index, key, default=None):
            return args[index] if len(args) > index else kwargs.get(key, default)

        def matrix(category, macs, complex_values=False):
            self.macs[category] += int(macs)
            self.flops[category] += int(macs) * (8 if complex_values else 2)

        if name in ('conv2d', 'linear'):
            weight = arg(1, 'weight')
            kernel = math.prod(weight.shape[1:])
            matrix(name, output.numel() * kernel, output.is_complex())
            if arg(2, 'bias') is not None:
                self.flops['bias_add'] += output.numel() * (2 if output.is_complex() else 1)
        elif name in ('matmul', 'mm', 'bmm'):
            matrix('matmul', output.numel() * args[0].shape[-1], output.is_complex())
        elif name in ('fft_fft2', 'fft_ifft2'):
            dims = arg(2, 'dim', (-2, -1))
            size = math.prod(output.shape[dim] for dim in dims)
            reference = 5 * output.numel() * math.log2(size)
            self.flops['fft_reference'] += reference
            norm = arg(3, 'norm')
            normalized = norm == 'ortho' or (name == 'fft_fft2' and norm == 'forward') or (
                name == 'fft_ifft2' and norm in (None, 'backward'))
            scaling = 2 * output.numel() if normalized else 0
            self.flops['fft_normalization'] += scaling
            self.fft_calls.append(dict(operation=name, shape=list(output.shape),
                                       input_dtype=str(args[0].dtype), output_dtype=str(output.dtype),
                                       norm=norm, reference_flops=reference, scaling_flops=scaling))
        elif name in ('add', 'sub', '__rsub__', 'mul', 'div', 'true_divide'):
            left, right = args[:2]
            left_complex = isinstance(left, torch.Tensor) and left.is_complex() or isinstance(left, complex)
            right_complex = isinstance(right, torch.Tensor) and right.is_complex() or isinstance(right, complex)
            if left_complex or right_complex:
                if name in ('add', 'sub', '__rsub__'):
                    factor = 2 if left_complex and right_complex else 1
                elif name == 'mul':
                    factor = 6 if left_complex and right_complex else 2
                else:
                    factor = 11 if left_complex and right_complex else (2 if left_complex else 7)
                self.flops['complex_elementwise'] += factor * output.numel()
            else:
                self.flops['real_elementwise'] += output.numel()
            if name in ('add', 'sub') and kwargs.get('alpha', 1) != 1:
                self.flops['real_elementwise'] += output.numel() * (2 if right_complex else 1)
        elif name == 'square' or (name == 'pow' and isinstance(arg(1, 'exponent'), (int, float))
                                  and arg(1, 'exponent') == 2):
            category = 'complex_elementwise' if output.is_complex() else 'real_elementwise'
            self.flops[category] += output.numel() * (6 if output.is_complex() else 1)
        elif name in ('mean', 'sum'):
            count = args[0].numel() if name == 'mean' else args[0].numel() - output.numel()
            self.flops['reductions'] += count * (2 if args[0].is_complex() else 1)
        elif name == 'normalize':
            if arg(1, 'p', 2) != 2 or args[0].is_complex():
                self.unsupported[name] += 1
            else:
                dim = arg(2, 'dim', 1)
                groups = args[0].numel() // args[0].shape[dim]
                self.flops['normalization_arithmetic'] += 3 * args[0].numel() - groups
                self.special['sqrt'] += groups
        elif name == 'softmax':
            dim = arg(1, 'dim')
            groups = args[0].numel() // args[0].shape[dim]
            self.flops['nonlinear_arithmetic'] += 3 * output.numel() - groups
            self.special['exp'] += output.numel()
        elif name == 'sigmoid':
            # 1 / (1 + exp(-x)): one add + one divide; sign-bit flip is free
            # under this convention, and exp is reported separately.
            self.flops['nonlinear_arithmetic'] += 2 * output.numel()
            self.special['exp'] += output.numel()
        elif name == 'gelu':
            if kwargs.get('approximate', 'none') != 'none':
                self.unsupported[name] += 1
            else:
                self.flops['nonlinear_arithmetic'] += 4 * output.numel()
                self.special['erf'] += output.numel()
        elif name == 'prelu':
            self.flops['nonlinear_arithmetic'] += output.numel()
        elif name == 'adaptive_avg_pool2d':
            ih, iw = args[0].shape[-2:]
            oh, ow = output.shape[-2:]
            spans_h = sum(math.ceil((i + 1) * ih / oh) - math.floor(i * ih / oh) for i in range(oh))
            spans_w = sum(math.ceil((i + 1) * iw / ow) - math.floor(i * iw / ow) for i in range(ow))
            self.flops['reductions'] += math.prod(output.shape[:-2]) * spans_h * spans_w
        elif name == 'interpolate':
            mode = arg(3, 'mode', 'nearest')
            if mode == 'bilinear':
                # Four weighted neighbors: 4 products + 3 additions. Coordinate
                # and interpolation-weight generation are not included.
                self.flops['bilinear_estimate'] += 7 * output.numel()
            elif mode not in ('nearest', 'nearest-exact'):
                self.unsupported[name + ':' + mode] += 1
        elif name in ('sin', 'cos', 'tanh', 'sqrt', 'rsqrt', 'atan2', 'pow', 'exp', 'log',
                      'log1p', 'remainder', 'floor'):
            self.special[name] += output.numel()
        elif name == 'abs' and args[0].is_complex():
            self.flops['complex_elementwise'] += 3 * output.numel()
            self.special['sqrt'] += output.numel()
        elif name in self.ZERO:
            self.ignored[name] += 1
        else:
            self.unsupported[name] += 1


def profile_model(model, image):
    was_training = model.training
    saved_k = model.trans.this_k if hasattr(model, 'trans') else None
    counter = FlopCounter()
    try:
        model.eval()
        with torch.no_grad(), counter:
            model(image)
    finally:
        model.train(was_training)
        if hasattr(model, 'trans'):
            model.trans.this_k = saved_k
    return dict(parameters=sum(p.numel() for p in model.parameters()),
                arithmetic_flops_estimate=sum(counter.flops.values()),
                flops_by_category=dict(sorted(counter.flops.items())),
                core_macs=dict(sorted(counter.macs.items())),
                special_function_evaluations=dict(sorted(counter.special.items())),
                unsupported_ops=dict(sorted(counter.unsupported.items())),
                zero_arithmetic_ops=dict(sorted(counter.ignored.items())), fft_calls=counter.fft_calls)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--height', type=int, default=256)
    parser.add_argument('--width', type=int, default=256)
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--output', type=Path, help='Optional JSON report; otherwise only print')
    add_model_arguments(parser)
    args = parser.parse_args()
    if min(args.height, args.width, args.batch_size) <= 0:
        parser.error('height, width and batch_size must be positive')
    torch.set_num_threads(1)
    device = torch.device(args.device)
    overrides = {key: getattr(args, key) for key in MODEL_FLAGS}
    if args.checkpoint:
        model, config = model_from_checkpoint(read_checkpoint(args.checkpoint), device, overrides)
    else:
        config = {key: True if value is None else value for key, value in overrides.items()}
        torch.manual_seed(0)
        model = HVIFENet(**config).to(device)
    image = torch.rand(args.batch_size, 3, args.height, args.width,
                       generator=torch.Generator(device=device).manual_seed(0), device=device)
    image = F.pad(image, (0, (-args.width) % 8, 0, (-args.height) % 8), mode='replicate')
    report = profile_model(model, image)
    report.update(input_shape=list(image.shape), requested_shape=[args.batch_size, 3, args.height, args.width],
                  model_config=config, dtype='float32', torch_version=torch.__version__,
                  checkpoint=str(args.checkpoint.resolve()) if args.checkpoint else None, input_seed=0,
                  convention='1 real MAC = 2 FLOPs; full-complex-equivalent FFT = 5*N*log2(N); '
                             'complex normalization scaling counted separately; nonlinear special functions '
                             'reported as evaluations, not converted to hardware FLOPs; '
                             'bilinear interpolation = 7 FLOPs/output, excludes coordinate/weight generation; '
                             'data movement, comparisons and sign-bit changes excluded; forward only')
    print(f'Input: {report["input_shape"]}; FP32; config: {config}')
    print(f'Parameters: {report["parameters"]:,}')
    print(f'Conv/linear/matmul MACs: {sum(report["core_macs"].values()) / 1e9:.9f} G')
    for name, count in report['flops_by_category'].items():
        print(f'  {name:30s} {count / 1e9:14.9f} GFLOPs')
    print(f'Arithmetic FLOPs estimate incl FFT: {report["arithmetic_flops_estimate"] / 1e9:.9f} G')
    print('Special functions (evaluations, excluded from FLOPs):', report['special_function_evaluations'])
    print('Unsupported operations:', report['unsupported_ops'])
    print(report['convention'])
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + '\n')
    if report['unsupported_ops']:
        raise SystemExit('Incomplete accounting: add rules for the unsupported operations above.')


if __name__ == '__main__':
    main()
