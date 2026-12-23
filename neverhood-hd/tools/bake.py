"""Creates the HD art for the first room and Klaymen from your own copy of the game.

    python bake.py --game "D:/Neverhood" --upscaler realesrgan-ncnn-vulkan.exe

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
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

import blb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE = os.path.join(os.path.dirname(ROOT), 'engines', 'neverhood')
SCALE, PAD = 4, 8

ROOM = 0x4086520E
CURSOR = 0x6520A400
# The pieces of the first room, back to front: (hash, x, y, flipped). Sprites know their own position.
PIECES = [
    (0xC68C2299, 320, 240, False),  # Window
    (0x15288120, None, None, False),  # Pressed button
    (0x8C066150, None, None, False),  # Window frame
    (0x624C0498, 726, 440, False),  # Door
    (0x022C90D4, 547, 206, False),  # Hammer
    (0x809861A6, None, None, False),
    (0x04A98C36, 150, 433, True),  # Lever
    (0x89C03848, None, None, False),
    (0x2080A3A8, None, None, False),
]
# Not used as the background of other pieces, because they disappear: the window opens, the button is only shown when pressed
TEMPORARY = [0xC68C2299, 0x15288120]
SHADOW = 64  # Klaymen uses the colors 1-63 in every room, 64 is his shadow
FRINGE_COLORS = [28, 29, 30, 32, 33, 34, 35, 36, 38, 39, 40]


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


def fill_outside(image, solid):
    """Continues the colors smoothly outside of the mask, so the upscaler sees neither a halo nor streaks."""
    nearest = distance_transform_edt(~solid, return_indices=True)[1]
    image = image[nearest[0], nearest[1]].astype(np.float32)
    smooth = cv2.GaussianBlur(image, (0, 0), 2)
    return np.where(solid[..., None], image, smooth).round().astype(np.uint8)


def body(pixels):
    """Returns Klaymen's mask without his shadow and without fringe pixels which stick out of his outline."""
    solid = np.pad((pixels > 0) & (pixels != SHADOW), 1)
    neighbors = cv2.filter2D(solid.astype(np.uint8), -1, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT) - solid
    return (solid & ~(np.pad(np.isin(pixels, FRINGE_COLORS), 1) & (neighbors <= 4)))[1:-1, 1:-1]


def clean_outline(image, pixels):
    """Removes the olive fringe which the original green screen left around Klaymen."""
    solid = body(pixels)
    depth = distance_transform_edt(solid)
    # The fringe always has the same few colors. Inside of him they are real, so only follow them in from the outline.
    olive = np.isin(pixels, FRINGE_COLORS)
    fringe = olive & (depth < 1.5)
    for limit in (2.3, 3.3):
        fringe |= olive & (depth < limit) & (cv2.dilate(fringe.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    # Replace it with the average of the nearest real colors. Dark parts such as his fingers have none, keep those.
    image = image.astype(np.float32)
    real = (solid & ~fringe).astype(np.float32)
    result, done = image.copy(), ~fringe
    for sigma in (0.9, 1.6):
        weight = cv2.GaussianBlur(real, (0, 0), sigma)
        average = cv2.GaussianBlur(image * real[..., None], (0, 0), sigma) / np.maximum(weight, 1e-6)[..., None]
        area = ~done & (weight > 0.08)
        result[area] = average[area]
        done |= area
    # Take the remaining green out of the shading next to the outline
    strength = np.clip((4.5 - depth) / 2.5, 0, 1) * solid
    limit = np.minimum(result[..., 1], 0.54 * result[..., 2] + 0.5 * result[..., 0])
    result[..., 1] += (limit - result[..., 1]) * strength
    return result.round().astype(np.uint8)


def prepare(work, colors, item):
    """Writes the upscaler's input and returns its name, which depends on the content."""
    pixels, kind, context = item['pixels'], item['kind'], item['context']
    if kind == 'piece':
        image = dedither(context)
    else:
        image = np.ascontiguousarray(np.pad(colors[pixels][..., ::-1], ((PAD, PAD), (PAD, PAD), (0, 0)), 'edge'))
        if kind != 'room':
            solid = np.pad(body(pixels) if kind == 'klaymen' else pixels > 0, PAD)
            if solid.any():
                if kind == 'klaymen':
                    image = clean_outline(image, np.pad(pixels, PAD))
                image = fill_outside(image, solid)
        else:
            image = dedither(image)
    name = hashlib.md5(image.tobytes() + repr((image.shape, item['model'])).encode()).hexdigest()[:16]
    path = f'{work}/in/{name}.png'
    if not os.path.exists(path):
        cv2.imwrite(path, image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    return name


def enlarge_mask(mask, blur, mode='constant'):
    mask = cv2.GaussianBlur(np.pad(mask, PAD, mode).astype(np.float32), (0, 0), blur)
    mask = cv2.resize(mask, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
    border = SCALE * PAD
    return np.clip((mask - 0.5) * 3.5 + 0.5, 0, 1)[border:-border, border:-border]


def smooth_outline(mask):
    """Rounds off the pixel steps of an outline, but keeps parts which are too thin for that."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    solid = np.pad(mask, PAD).astype(np.uint8)
    thin = solid & ~cv2.dilate(cv2.morphologyEx(solid, cv2.MORPH_OPEN, kernel), np.ones((3, 3), np.uint8))
    thin = cv2.dilate(thin, np.ones((3, 3), np.uint8))[PAD:-PAD, PAD:-PAD] & mask
    smooth = np.maximum(enlarge_mask(mask, 1.25), enlarge_mask(mask, 0.7) * enlarge_mask(thin, 1.0))
    # Don't fill notches, such as between the stem and his head
    return np.minimum(smooth, np.clip(enlarge(mask.astype(np.float32), 0.6, 'constant') * 3.5 - 0.95, 0, 1))


def enlarge(image, blur=0.0, mode='edge'):
    image = np.pad(image, [(PAD, PAD), (PAD, PAD)] + [(0, 0)] * (image.ndim - 2), mode).astype(np.float32)
    if blur:
        image = cv2.GaussianBlur(image, (0, 0), blur)
    image = cv2.resize(image, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
    border = SCALE * PAD
    return image[border:-border, border:-border]


def soft_shadow(pixels):
    """Rebuilds a soft shadow. The original has the real shadows from the set, reduced to a few pixels of one color."""
    border = 2 * PAD
    pixels = np.pad(pixels, border)
    shadow = pixels == SHADOW
    if not shadow.any():
        return np.zeros([SCALE * (n - 2 * border) for n in pixels.shape], np.float32)
    solid = (pixels > 0) & ~shadow
    # Continue the shadow behind his feet, so it doesn't fade out in front of them
    closed = cv2.morphologyEx(shadow.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 41), np.uint8)) > 0
    shape = (shadow | (closed & solid)).astype(np.float32)
    # Shadows get softer and lighter further away from what casts them
    distance = np.clip(distance_transform_edt(~solid) / 40, 0, 1).astype(np.float32)
    near = np.clip(1.5 * cv2.GaussianBlur(shape, (0, 0), 1.4, sigmaY=0.75), 0, 1)
    far = np.clip(1.7 * cv2.GaussianBlur(shape, (0, 0), 4.0, sigmaY=1.15), 0, 1)
    alpha = (near * (1 - distance) + far * distance) * (0.85 - 0.25 * distance)
    # The frames are cropped tightly around the shadow, fade it out instead of cutting it off
    width = pixels.shape[1] - 2 * border
    x = np.arange(pixels.shape[1]) - border
    alpha *= np.clip((np.minimum(x, width - 1 - x) + 0.5) / 4, 0, 1)
    alpha = cv2.resize(alpha, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
    border *= SCALE
    return np.clip(alpha, 0, 1)[border:-border, border:-border]


def pack(work, out, colors, item):
    pixels, kind = item['pixels'], item['kind']
    border = SCALE * PAD
    image = cv2.imread(f"{work}/up/{item['input']}.png")[border:-border, border:-border].astype(np.float32)
    height, width = pixels.shape
    if kind == 'room':
        alpha = np.ones(image.shape[:2], np.float32)
    elif kind == 'piece':
        # Pieces may be cut off by their bounding box, don't fade them out there
        alpha = enlarge_mask(pixels > 0, 0.7, 'edge')
    elif kind == 'cursor':
        alpha = enlarge_mask(pixels > 0, 0.7)
    else:
        a = smooth_outline(body(pixels))
        s = soft_shadow(pixels) * (1 - a)
        alpha = a + s
        shadow_color = colors[SHADOW][::-1].astype(np.float32)
        image = (image * a[..., None] + shadow_color * s[..., None]) / np.maximum(alpha, 1e-3)[..., None]
    bgra = np.dstack([image, alpha * 255]).clip(0, 255).round().astype(np.uint8)
    bgra[bgra[..., 3] == 0] = 0
    data = b'NHD1' + struct.pack('<HH', width, height) + bgra.tobytes()
    with open(f"{out}/{item['name']}.hdz", 'wb') as f:
        f.write(gzip.compress(data, 1, mtime=0))


def room_pieces(game, colors):
    """Yields (hash, frame, pixels, context). The context is the piece in its place in the room, with a border."""
    behind = blb.bitmap(game.load(ROOM)[1])[0]
    for file_hash, x, y, flipped in PIECES:
        data = game.load(file_hash)[1]
        if x is None:
            frames = [(*struct.unpack_from('<hh', data, 6), blb.bitmap(data)[0])]
        else:
            frames = []
            for (dx, dy), pixels in zip(blb.frame_offsets(data, file_hash), blb.animation(data, file_hash)):
                left = x - dx - pixels.shape[1] + 1 if flipped else x + dx
                frames.append((left, y + dy, pixels[:, ::-1] if flipped else pixels))
        first = None
        for frame, (left, top, pixels) in enumerate(frames):
            room = np.pad(behind, 256, 'edge')
            height, width = pixels.shape
            area = room[top + 256:top + 256 + height, left + 256:left + 256 + width]
            area[pixels > 0] = pixels[pixels > 0]
            if first is None:
                first = room[256:-256, 256:-256]
            context = room[top + 256 - PAD:top + 256 + height + PAD, left + 256 - PAD:left + 256 + width + PAD]
            if flipped:
                context, pixels = context[:, ::-1], pixels[:, ::-1]
            yield file_hash, frame, pixels.copy(), np.ascontiguousarray(colors[context][..., ::-1])
        if file_hash not in TEMPORARY:
            behind = first


def upscale(work, args, keys):
    todo = [k for k in keys if not os.path.exists(f'{work}/up/{k}.png')]
    batch, result = f'{work}/batch', f'{work}/batch-out'
    # In batches, the upscaler slows down badly when it runs out of video memory
    for i in range(0, len(todo), 400):
        for folder in (batch, result):
            shutil.rmtree(folder, ignore_errors=True)
            os.makedirs(folder)
        for k in todo[i:i + 400]:
            shutil.copy(f'{work}/in/{k}.png', batch)
        subprocess.run([args.upscaler, '-i', batch, '-o', result, '-n', args.model, '-m', args.models,
                        '-s', str(SCALE), '-t', '1024', '-j', '1:1:4'], check=True, stderr=subprocess.DEVNULL)
        if len(os.listdir(result)) < len(todo[i:i + 400]):
            sys.exit('The upscaler failed, does this computer have a graphics card with Vulkan?')
        for path in glob.glob(f'{result}/*.png'):
            shutil.move(path, f'{work}/up/{os.path.basename(path)}')
        print(f'Upscaled {min(i + 400, len(todo))} of {len(todo)}', flush=True)
    for folder in (batch, result):
        shutil.rmtree(folder, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--game', required=True, help='folder with the .blb files')
    parser.add_argument('--upscaler', required=True, help='path to realesrgan-ncnn-vulkan')
    parser.add_argument('--models', default=os.path.join(ROOT, 'models'), help='folder with the model')
    parser.add_argument('--model', default='neverhood-x4')
    parser.add_argument('--work', default=os.path.join(ROOT, 'work'))
    parser.add_argument('--out', default=os.path.join(ROOT, 'hd'))
    args = parser.parse_args()
    args.upscaler, args.models, work, out = map(os.path.abspath, (args.upscaler, args.models, args.work, args.out))
    for folder in (f'{work}/in', f'{work}/up', out):
        os.makedirs(folder, exist_ok=True)

    game = blb.Game(args.game)
    colors = blb.bitmap(game.load(ROOM)[1])[1].copy()
    with open(os.path.join(args.models, args.model + '.bin'), 'rb') as f:
        model = hashlib.md5(f.read()).hexdigest()  # Part of the cache key, a retrained model may have the same name
    items, index = {}, []

    def add(file_hash, frame, pixels, kind, context=None):
        content = pixels.tobytes() + repr((pixels.shape, kind)).encode()
        if context is not None:
            content += context.tobytes()
        name = hashlib.md5(content).hexdigest()[:16]
        items.setdefault(name, dict(name=name, pixels=pixels, kind=kind, context=context, model=model))
        index.append(f'{file_hash:08X} {frame} {name}')

    add(ROOM, 0, blb.bitmap(game.load(ROOM)[1])[0], 'room')
    add(CURSOR, 0, blb.bitmap(game.load(CURSOR)[1])[0], 'cursor')
    for file_hash, frame, pixels, context in room_pieces(game, colors):
        add(file_hash, frame, pixels, 'piece', context)
    for file_hash in klaymen_animations():
        if file_hash in game.entries and file_hash not in [p[0] for p in PIECES]:
            for frame, pixels in enumerate(blb.animation(game.load(file_hash)[1], file_hash)):
                add(file_hash, frame, pixels, 'klaymen')

    print(f'{len(index)} frames, {len(items)} unique images')
    images = list(items.values())
    with ProcessPoolExecutor(6) as pool:
        for item, name in zip(images, pool.map(functools.partial(prepare, work, colors), images, chunksize=16)):
            item['input'] = name
        upscale(work, args, sorted({item['input'] for item in images}))
        list(pool.map(functools.partial(pack, work, out, colors), images, chunksize=8))
    keep = {item['name'] for item in images}
    for path in glob.glob(f'{out}/*.hdz'):
        if os.path.basename(path)[:-4] not in keep:
            os.remove(path)
    with open(f'{out}/index.txt', 'w', newline='\n') as f:
        f.write('\n'.join(index) + '\n')
    with open(f'{out}/palette.bin', 'wb') as f:
        f.write(colors.tobytes())
    print(f'Done: {out}')


if __name__ == '__main__':
    main()
