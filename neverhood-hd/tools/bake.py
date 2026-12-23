"""Creates the HD art for the first room and Klaymen from your own copy of the game.

    python bake.py --game "D:/Neverhood" --upscaler realesrgan-ncnn-vulkan.exe --models models

Finished images are cached in the work folder, so after changing how images are
prepared or packed only what changed is upscaled again.
"""
import argparse
import functools
import glob
import gzip
import hashlib
import os
import re
import shutil
import struct
import subprocess
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

import blb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE = os.path.join(os.path.dirname(ROOT), 'engines', 'neverhood')
SCALE, PAD = 4, 8

ROOM = 0x4086520E
SPRITES = [ROOM, 0x2080A3A8, 0x809861A6, 0x89C03848, 0x15288120, 0x8C066150, 0x6520A400]
ANIMATIONS = [0x624C0498, 0x022C90D4, 0xC68C2299, 0x04A98C36]
SHADOW = 64  # Klaymen uses the colors 1-63 in every room, 64 is his shadow


def klaymen_animations():
    """Collects the animations from the engine's Klaymen code."""
    with open(os.path.join(ENGINE, 'klaymen.cpp')) as f:
        source = f.read()
    with open(os.path.join(ENGINE, 'modules', 'module1000_sprites.cpp')) as f:
        room = f.read()
    source += room[room.index('KmScene1001::KmScene1001'):room.index('KmScene1002::KmScene1002')]
    return sorted({int(h, 16) for h in re.findall(r'(?:startAnimation(?:ByHash)?\(|_nextAnimFileHash = )(0x[0-9A-Fa-f]+)', source)})


def dedither(image, radius=1, spatial=0.9, tolerance=7.0, guide_blur=0.9):
    """Joint bilateral filter. The weights come from a blurred guide, so dot patterns average out but edges stay."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    guide = cv2.GaussianBlur(lab, (0, 0), guide_blur)
    p, g = (cv2.copyMakeBorder(a, *[radius] * 4, cv2.BORDER_REFLECT) for a in (lab, guide))
    height, width = lab.shape[:2]
    total, weights = np.zeros_like(lab), np.zeros((height, width, 1), np.float32)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            area = np.s_[radius + dy:radius + dy + height, radius + dx:radius + dx + width]
            w = np.exp(-(dx * dx + dy * dy) / (2 * spatial ** 2)
                       - ((g[area] - guide) ** 2).sum(2, keepdims=True) / (2 * tolerance ** 2))
            total += w * p[area]
            weights += w
    return cv2.cvtColor(np.clip(total / weights, 0, 255).round().astype(np.uint8), cv2.COLOR_LAB2BGR)


def masks(pixels, opaque, shadow):
    is_shadow = pixels == SHADOW if shadow else np.zeros(pixels.shape, bool)
    solid = np.ones(pixels.shape, bool) if opaque else (pixels > 0) & ~is_shadow
    return solid, is_shadow


def prepare(work, colors, item):
    key, pixels, opaque, shadow = item
    path = f'{work}/in/{key}.png'
    if os.path.exists(path):
        return
    solid, _ = masks(pixels, opaque, shadow)
    if not solid.any():
        solid = np.ones(pixels.shape, bool)
    image = np.pad(colors[pixels][..., ::-1], ((PAD, PAD), (PAD, PAD), (0, 0)), 'edge')
    # Extend the edge colors outwards, otherwise the upscaler creates a halo
    nearest = distance_transform_edt(~np.pad(solid, PAD, 'edge' if opaque else 'constant'), return_indices=True)[1]
    image = np.ascontiguousarray(image[nearest[0], nearest[1]])
    cv2.imwrite(path, cv2.addWeighted(image, 0.5, dedither(image), 0.5, 0), [cv2.IMWRITE_PNG_COMPRESSION, 1])


def smooth_mask(mask):
    mask = cv2.GaussianBlur(np.pad(mask, PAD).astype(np.float32), (0, 0), 0.7)
    mask = cv2.resize(mask, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
    border = SCALE * PAD
    return np.clip((mask - 0.5) * 3 + 0.5, 0, 1)[border:-border, border:-border]


def pack(work, out, colors, item):
    key, pixels, opaque, shadow = item
    border = SCALE * PAD
    image = cv2.imread(f'{work}/up/{key}.png')[border:-border, border:-border].astype(np.float32)
    height, width = pixels.shape
    if opaque:
        alpha = np.ones(image.shape[:2], np.float32)
    else:
        solid, is_shadow = masks(pixels, opaque, shadow)
        a = smooth_mask(solid)
        s = smooth_mask(is_shadow) * (1 - a)
        alpha = a + s
        shadow_color = colors[SHADOW][::-1].astype(np.float32)
        image = (image * a[..., None] + shadow_color * s[..., None]) / np.maximum(alpha, 1e-3)[..., None]
    bgra = np.dstack([image, alpha * 255]).clip(0, 255).round().astype(np.uint8)
    bgra[bgra[..., 3] == 0] = 0
    data = b'NHD1' + struct.pack('<HH', width, height) + bgra.tobytes()
    with open(f'{out}/{key}.hdz', 'wb') as f:
        f.write(gzip.compress(data, 1, mtime=0))


def upscale(work, args, keys):
    todo = [k for k in keys if not os.path.exists(f'{work}/up/{k}.png')]
    batch, result = f'{work}/batch', f'{work}/batch-out'
    # Small batches, the upscaler slows down badly when it runs out of video memory
    for i in range(0, len(todo), 150):
        for folder in (batch, result):
            shutil.rmtree(folder, ignore_errors=True)
            os.makedirs(folder)
        for k in todo[i:i + 150]:
            shutil.copy(f'{work}/in/{k}.png', batch)
        subprocess.run([args.upscaler, '-i', batch, '-o', result, '-n', args.model, '-m', args.models,
                        '-s', str(SCALE), '-t', '200', '-j', '1:1:3'], check=True, stderr=subprocess.DEVNULL)
        for path in glob.glob(f'{result}/*.png'):
            shutil.move(path, f'{work}/up/{os.path.basename(path)}')
        print(f'Upscaled {min(i + 150, len(todo))} of {len(todo)}', flush=True)
    for folder in (batch, result):
        shutil.rmtree(folder, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--game', required=True, help='folder with the .blb files')
    parser.add_argument('--upscaler', required=True, help='path to realesrgan-ncnn-vulkan')
    parser.add_argument('--models', required=True, help='folder with the model')
    parser.add_argument('--model', default='4xNomos8kSC')
    parser.add_argument('--work', default=os.path.join(ROOT, 'work'))
    parser.add_argument('--out', default=os.path.join(ROOT, 'hd'))
    args = parser.parse_args()
    args.upscaler, args.models, work, out = map(os.path.abspath, (args.upscaler, args.models, args.work, args.out))
    for folder in (f'{work}/in', f'{work}/up', out):
        os.makedirs(folder, exist_ok=True)

    game = blb.Game(args.game)
    colors = blb.bitmap(game.load(ROOM)[1])[1].copy()
    items, index = {}, []

    def add(file_hash, frame, pixels, opaque, shadow):
        # The model is part of the key, so changing it never mixes results
        key = hashlib.md5(pixels.tobytes() + repr((pixels.shape, opaque, args.model)).encode()).hexdigest()[:16]
        items.setdefault(key, (key, pixels, opaque, shadow))
        index.append(f'{file_hash:08X} {frame} {key}')

    for file_hash in SPRITES:
        add(file_hash, 0, blb.bitmap(game.load(file_hash)[1])[0], file_hash == ROOM, False)
    for file_hash in klaymen_animations() + ANIMATIONS:
        if file_hash not in game.entries:
            continue
        data = game.load(file_hash)[1]
        for frame, pixels in enumerate(blb.animation(data, file_hash)):
            add(file_hash, frame, pixels, False, True)

    print(f'{len(index)} frames, {len(items)} unique images')
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(functools.partial(prepare, work, colors), items.values(), chunksize=16))
    upscale(work, args, list(items))
    with ProcessPoolExecutor(8) as pool:
        list(pool.map(functools.partial(pack, work, out, colors), items.values(), chunksize=8))
    with open(f'{out}/index.txt', 'w', newline='\n') as f:
        f.write('\n'.join(index) + '\n')
    with open(f'{out}/palette.bin', 'wb') as f:
        f.write(colors.tobytes())
    print(f'Done: {out}')


if __name__ == '__main__':
    main()
