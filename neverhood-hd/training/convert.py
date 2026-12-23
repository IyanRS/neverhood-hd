"""Converts a trained model for realesrgan-ncnn-vulkan, and checks that the results stay the same.

    python convert.py runs/my-model.pth --upscaler realesrgan-ncnn-vulkan.exe

Writes neverhood-hd/models/neverhood-x4.param and .bin, which bake.py uses. The size of the network is read from the
checkpoint, so differently sized Compact models work too. The check needs --upscaler.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np
import torch

from network import load_compact

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FLOAT16 = 0x01306B47


def write_ncnn(model, base):
    """The network is a plain chain of layers, so ncnn's two files can be written directly."""
    layers, blobs = [], 0

    def layer(kind, inputs, outputs, *parameters):
        name = f'{kind.lower()}_{len(layers)}'
        layers.append(f'{kind:<24} {name:<24} {len(inputs)} {len(outputs)} ' + ' '.join([*inputs, *outputs, *parameters]))

    with open(base + '.bin', 'wb') as f:
        def write(tensor, half=False):
            data = tensor.detach().cpu().numpy()
            if half:
                f.write(np.uint32(FLOAT16).tobytes())
            data = data.astype(np.float16 if half else np.float32).tobytes()
            f.write(data + b'\0' * (-len(data) % 4))

        layer('Input', [], ['data'])
        layer('Split', ['data'], ['image', 'skip'])
        blob = 'image'
        for module in model.body:
            blobs += 1
            following = f'b{blobs}'
            if isinstance(module, torch.nn.Conv2d):
                layer('Convolution', [blob], [following], f'0={module.out_channels}', '1=3', '4=1', '5=1',
                      f'6={module.weight.numel()}')
                write(module.weight, half=True)
                write(module.bias)
            else:
                layer('PReLU', [blob], [following], f'0={module.weight.numel()}')
                write(module.weight)
            blob = following
        layer('PixelShuffle', [blob], ['detail'], f'0={model.scale}')
        layer('Interp', ['skip'], ['enlarged'], '0=1', f'1={model.scale:e}', f'2={model.scale:e}')
        layer('BinaryOp', ['detail', 'enlarged'], ['output'])
    with open(base + '.param', 'w', newline='\n') as f:
        # The last number counts the blobs, one for each output of a layer
        f.write(f'7767517\n{len(layers)} {len(layers) + 1}\n' + '\n'.join(layers) + '\n')


def test_image():
    """Shapes, gradients and noise, so all parts of the network are used."""
    random = np.random.RandomState(1)
    y, x = np.mgrid[0:160, 0:240].astype(np.float32)
    image = np.dstack([x, 255 - y * 1.5, 128 + 100 * np.sin(x / 9) * np.cos(y / 13)])
    cv2.circle(image, (70, 80), 45, (60, 90, 220), -1)
    cv2.rectangle(image, (140, 30), (210, 130), (190, 150, 110), -1)
    cv2.line(image, (160, 50), (170, 110), (15, 15, 40), 3)
    return np.clip(image + random.randn(*image.shape) * 6, 0, 255).astype(np.uint8)


def check(model, base, upscaler):
    with tempfile.TemporaryDirectory() as folder:
        image = test_image()
        cv2.imwrite(f'{folder}/in.png', image)
        result = subprocess.run([os.path.abspath(upscaler), '-i', f'{folder}/in.png', '-o', f'{folder}/out.png',
                                 '-m', os.path.dirname(base), '-n', os.path.basename(base), '-s', str(model.scale), '-t', '1024'],
                                capture_output=True, text=True, errors='replace')
        converted = cv2.imread(f'{folder}/out.png') if os.path.exists(f'{folder}/out.png') else None
        if converted is None:
            sys.exit('The upscaler failed: ' + result.stderr[-500:])
    with torch.no_grad():
        x = torch.from_numpy(image[..., ::-1].copy()).permute(2, 0, 1)[None].float() / 255
        expected = (model.eval()(x)[0].clamp(0, 1) * 255).round().permute(1, 2, 0).numpy()[..., ::-1]
    # The upscaler extends the borders differently, compare what's inside
    border = 40 * model.scale
    difference = np.abs(converted.astype(float) - expected)[border:-border, border:-border]
    print(f'Difference to PyTorch: average {difference.mean():.3f}, largest {difference.max():.0f} of 255')
    return difference.mean() < 0.5 and difference.max() <= 6


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('checkpoint')
    parser.add_argument('--name', default='neverhood-x4')
    parser.add_argument('--out', default=os.path.join(ROOT, 'models'))
    parser.add_argument('--upscaler', help='path to realesrgan-ncnn-vulkan, to check the result')
    args = parser.parse_args()
    model = load_compact(args.checkpoint)
    os.makedirs(args.out, exist_ok=True)
    final = os.path.join(os.path.abspath(args.out), args.name)
    # Convert into a temporary folder, a bad result must not replace a working model
    with tempfile.TemporaryDirectory() as folder:
        # The upscaler only accepts folders with 'models' in their name
        base = os.path.join(folder, 'models', args.name)
        os.makedirs(os.path.dirname(base))
        write_ncnn(model, base)
        if args.upscaler and not check(model, base, args.upscaler):
            sys.exit('The converted model gives different results, nothing was replaced')
        for extension in ('.param', '.bin'):
            shutil.copy(base + extension, final + extension)
    print(f'Wrote {final}.param and .bin' + ('' if args.upscaler else ' (not checked, use --upscaler)'))


if __name__ == '__main__':
    main()
