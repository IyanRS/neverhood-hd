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
# He stands still in these, only his eyes move. The frames also differ by noise, and the upscaler makes small changes of his
# shape out of that. So everything but his eyes comes from the average of the group's first animation.
STILL = [[0x5420E254, 0x5900C41E], [0x582EC138, 0x5C24C018], [0x90D0D1D0]]
LIGHT, LIGHT_BLUR = 3, 2.5  # Strength of the change of light between those frames, and how soft it is
SHADOW = 64  # Klaymen uses the colors 1-63 in every room, 64 is his shadow
FRINGE_COLORS = [28, 29, 30, 32, 33, 34, 35, 36, 38, 39, 40]
STEM_BROWNS = np.float32([[5, 5, 12], [11, 19, 35], [22, 24, 55], [35, 40, 80], [62, 67, 107], [90, 99, 140]])  # BGR


def klaymen_animations():
    """Collects the animations from the engine's Klaymen code."""
    with open(os.path.join(ENGINE, 'klaymen.cpp')) as f:
        source = f.read()
    with open(os.path.join(ENGINE, 'modules', 'module1000_sprites.cpp')) as f:
        room = f.read()
    source += room[room.index('KmScene1001::KmScene1001'):room.index('KmScene1002::KmScene1002')]
    return sorted({int(h, 16) for h in re.findall(r'(?:startAnimation(?:ByHash)?\(|_nextAnimFileHash = )(0x[0-9A-Fa-f]+)', source)})


def fill_outside(image, solid):
    """Continues the colors smoothly outside of the mask, so the upscaler sees neither a halo nor streaks."""
    nearest = distance_transform_edt(~solid, return_indices=True)[1]
    image = image[nearest[0], nearest[1]].astype(np.float32)
    smooth = cv2.GaussianBlur(image, (0, 0), 2)
    return np.where(solid[..., None], image, smooth).round().astype(np.uint8)


def body(pixels, keep_corners=False):
    """Returns Klaymen's mask without his shadow and without fringe pixels which stick out of his outline."""
    solid = np.pad((pixels > 0) & (pixels != SHADOW), 1)
    neighbors = cv2.filter2D(solid.astype(np.uint8), -1, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT) - solid
    loose = np.pad(np.isin(pixels, FRINGE_COLORS), 1) & (neighbors <= 4)
    if keep_corners:  # A corner of something solid isn't loose, such as at the flat top of his head
        for y, x in ((0, 0), (0, 2), (2, 0), (2, 2)):
            block = cv2.erode(solid.astype(np.uint8), np.ones((3, 3), np.uint8), anchor=(x, y), borderValue=0)
            loose &= block == 0
    return (solid & ~loose)[1:-1, 1:-1]


def clean_outline(image, pixels, solid):
    """Removes the olive fringe which the original green screen left around Klaymen."""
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


def brightness(image):
    return image.astype(np.float32) @ np.float32([0.114, 0.587, 0.299])


def find_stem(pixels, colors):
    """Returns the mask of the stem on Klaymen's head, or None if it can't be told apart in this frame."""
    solid, image = body(pixels), colors[pixels][..., ::-1].astype(np.float32)
    if pixels.shape[0] < 60 or solid.sum() < 400:
        return None
    light, top = brightness(image), np.flatnonzero(solid.any(1))[0]
    _, labels, stats, _ = cv2.connectedComponentsWithStats((solid & (light < 92)).astype(np.uint8), connectivity=4)
    found = [i for i, (x, y, w, h, area) in enumerate(stats)
             if i and y <= top + 3 and 18 <= area <= 140 and w <= 26 and h <= 22]
    if not found:
        return None
    stem = labels == max(found, key=lambda i: stats[i][4])
    # Pixels which are surrounded by it belong to it, single ones which stick into the head don't
    around = functools.partial(cv2.filter2D, ddepth=-1, kernel=np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT)
    for _ in range(2):
        count = around(stem.astype(np.uint8))
        stem = solid & ((stem & (count >= 4)) | (~stem & (count * 2 > around(solid.astype(np.uint8))) & (light < 150)))
    if stem.sum() < 15:
        return None
    # So do light spots which aren't connected to the head
    count, labels, stats, _ = cv2.connectedComponentsWithStats((solid & ~stem).astype(np.uint8), connectivity=4)
    if count < 2:
        return None
    near = cv2.dilate(stem.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    head = 1 + stats[1:, 4].argmax()
    for i in range(1, count):
        if i != head and stats[i][4] <= 12 and near[labels == i].any():
            stem = stem | (labels == i)
    # It's brown and stands on something of the color of his skin
    below = near & (labels == head)
    if not below.any() or image[below][:, 2].mean() < image[below][:, 0].mean() + 15:
        return None
    return stem


def brown_stem(image, pixels, stem):
    """Most of the stem is as thin as the green fringe. Replaces the green with brown of the same brightness."""
    light, known = np.maximum(brightness(image), 16), brightness(STEM_BROWNS)
    brown = np.dstack([np.interp(light, known, STEM_BROWNS[:, i]) for i in range(3)])
    return np.where((stem & np.isin(pixels, FRINGE_COLORS))[..., None], brown, image).round().astype(np.uint8)


def clean(pixels, colors, klaymen):
    """Returns the picture for the upscaler, with a border and without what's only there because of the green screen."""
    image = np.ascontiguousarray(np.pad(colors[pixels][..., ::-1], ((PAD, PAD), (PAD, PAD), (0, 0)), 'edge'))
    stem = find_stem(pixels, colors) if klaymen else None
    pixels = np.pad(pixels, PAD)
    solid = body(pixels) if klaymen else pixels > 0
    if not solid.any():
        return image
    if stem is not None:  # Separately, so their colors don't mix where they meet
        stem = np.pad(stem, PAD)
        rest = clean_outline(image, pixels, solid & ~stem)
        image = np.where(stem[..., None], brown_stem(image, pixels, stem), rest)
    elif klaymen:
        image = clean_outline(image, pixels, solid)
    return fill_outside(image, solid)


def find_movement(image, average, solid):
    """Returns a soft mask of what really moved. Single dots along the outline also change a lot, but they're noise."""
    weight = cv2.GaussianBlur(solid.astype(np.float32), (0, 0), 1.2)
    change = cv2.GaussianBlur((image.astype(np.float32) - average) * solid[..., None], (0, 0), 1.2)
    change = np.abs(change).max(axis=2) / np.maximum(weight, 0.3) * solid
    _, labels = cv2.connectedComponents((change > 16).astype(np.uint8))
    moved = np.isin(labels, np.setdiff1d(labels[change > 35], 0)).astype(np.uint8)
    return cv2.GaussianBlur(cv2.dilate(moved, np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), 0.8)


def hold_still(item, colors):
    """Returns the average picture of an animation in which he stands still, this frame, and a mask of what moved in it."""
    still = [clean(pixels, colors, True) for pixels in item['still']]
    average = np.mean(still, axis=0, dtype=np.float32)
    image, moved = average, np.zeros(average.shape[:2], np.float32)
    if not any(np.array_equal(item['pixels'], pixels) for pixels in item['still']):
        image = clean(item['pixels'], colors, True)
        moved = find_movement(image, average, body(np.pad(item['pixels'], PAD)) & body(np.pad(item['still'][0], PAD)))
        image = average + (image - average) * moved[..., None]
    return average.round().astype(np.uint8), image.round().astype(np.uint8), moved


def light_change(item, colors, moved):
    """Returns how much brighter this frame is than the average one, without the details. The lamps flickered a little."""
    frames = [item['pixels'], *item['still']]
    solid = np.logical_and.reduce([body(pixels) for pixels in frames]) & (moved < 0.01)
    light = [brightness(colors[pixels][..., ::-1]) for pixels in frames]
    change = (light[0] - np.mean(light[1:], axis=0)) * solid
    weight = cv2.GaussianBlur(solid.astype(np.float32), (0, 0), LIGHT_BLUR)
    return LIGHT * cv2.GaussianBlur(change, (0, 0), LIGHT_BLUR) / np.maximum(weight, 0.05)


def prepare(work, colors, item):
    """Writes the upscaler's inputs and returns their names, which depend on the content. The second one is what stands still."""
    kind = item['kind']
    if kind == 'piece':
        images = [item['context']]
    elif kind == 'room':
        images = [np.ascontiguousarray(np.pad(colors[item['pixels']][..., ::-1], ((PAD, PAD), (PAD, PAD), (0, 0)), 'edge'))]
    elif item['still']:
        average, image, _ = hold_still(item, colors)
        images = [image, average]
    else:
        images = [clean(item['pixels'], colors, kind == 'klaymen')]
    names = []
    for image in images:
        names.append(hashlib.md5(image.tobytes() + repr((image.shape, item['model'])).encode()).hexdigest()[:16])
        path = f'{work}/in/{names[-1]}.png'
        if not os.path.exists(path):
            cv2.imwrite(path, image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    return names


def enlarge_mask(mask, blur, mode='constant', corners=0.0):
    mask = cv2.GaussianBlur(np.pad(mask, PAD, mode).astype(np.float32), (0, 0), blur)
    if corners:  # The blur rounds off corners, this brings back a part of them
        mask += corners * (mask - cv2.GaussianBlur(mask, (0, 0), blur))
    mask = cv2.resize(mask, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
    border = SCALE * PAD
    return np.clip((mask - 0.5) * 3.5 + 0.5, 0, 1)[border:-border, border:-border]


def small_parts(mask):
    """Finds parts, and gaps, which are less than about 11 pixels wide. Returns them enlarged, with soft edges."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    small = np.zeros(mask.shape, np.float32)
    for part in (mask, ~mask):
        solid = np.pad(part, 2 * PAD, 'edge').astype(np.uint8)
        found = solid & ~cv2.dilate(cv2.morphologyEx(solid, cv2.MORPH_OPEN, kernel), np.ones((5, 5), np.uint8))
        found = cv2.dilate(found, np.ones((3, 3), np.uint8))[2 * PAD:-2 * PAD, 2 * PAD:-2 * PAD]
        small = np.maximum(small, found.astype(np.float32))
    return np.clip(enlarge(small, 1.0) * 2, 0, 1)


def straighten_outline(mask, small):
    """Turns the pixel steps of a piece into a smooth line. Almost upright edges have long steps, a blur can't hide them.

    The outline is pulled tight like a string, but it can't move further than about a pixel from where it was."""
    solid = np.pad(mask, PAD, 'edge').repeat(SCALE, 0).repeat(SCALE, 1)
    depth = np.maximum(distance_transform_edt(solid), distance_transform_edt(~solid))
    steps = solid.astype(np.float32)
    fixed, line = depth > 0.75 * SCALE, steps.copy()
    for _ in range(20):
        line = np.clip((cv2.GaussianBlur(line, (0, 0), SCALE) - 0.5) * 3 + 0.5, 0, 1)
        line[fixed] = steps[fixed]
    border = SCALE * PAD
    line = np.clip((cv2.GaussianBlur(line, (0, 0), 3) - 0.5) * 5 + 0.5, 0, 1)[border:-border, border:-border]
    # Small parts would become angular or too thin, those keep their shape
    return line * (1 - small) + enlarge_mask(mask, 0.7, 'edge') * small


def smooth_outline(mask):
    """Rounds off the pixel steps of an outline, but keeps parts which are too thin for that."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    solid = np.pad(mask, PAD).astype(np.uint8)
    thin = solid & ~cv2.dilate(cv2.morphologyEx(solid, cv2.MORPH_OPEN, kernel), np.ones((3, 3), np.uint8))
    thin = cv2.dilate(thin, np.ones((3, 3), np.uint8))[PAD:-PAD, PAD:-PAD] & mask
    smooth = np.maximum(enlarge_mask(mask, 1.25, corners=1.5), enlarge_mask(mask, 0.7) * enlarge_mask(thin, 1.0))
    # Don't fill notches, such as between the stem and his head
    return np.minimum(smooth, np.clip(enlarge(mask.astype(np.float32), 0.6, 'constant') * 3.5 - 0.95, 0, 1))


def enlarge(image, blur=0.0, mode='edge'):
    image = np.pad(image, [(PAD, PAD), (PAD, PAD)] + [(0, 0)] * (image.ndim - 2), mode).astype(np.float32)
    if blur:
        image = cv2.GaussianBlur(image, (0, 0), blur)
    image = cv2.resize(image, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
    border = SCALE * PAD
    return image[border:-border, border:-border]


def restore_light(image, original, solid):
    """The model shades him like a round lump, too dark along the outline. That made the flat top of his head a dome.

    Compares the light with the original's, at a scale where the dots of the dithering don't matter. Only the brightness:
    his palette has few dark colors, so his skin turns green in the shadow, and the model repairs that."""
    small = cv2.resize(image, None, fx=1 / SCALE, fy=1 / SCALE, interpolation=cv2.INTER_AREA)
    weight = np.pad(solid, PAD).astype(np.float32)
    error = (original - small).mean(axis=2, keepdims=True)
    error = np.pad(error, ((PAD, PAD), (PAD, PAD), (0, 0))) * weight[..., None]
    error = cv2.GaussianBlur(error, (0, 0), 1)[..., None] / np.maximum(cv2.GaussianBlur(weight, (0, 0), 1), 0.02)[..., None]
    border = SCALE * PAD
    error = cv2.resize(error, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)[border:-border, border:-border]
    return np.clip(image + error[..., None], 0, 255)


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
    pixels, kind = item['still'][0] if item['still'] else item['pixels'], item['kind']
    border = SCALE * PAD
    image = cv2.imread(f"{work}/up/{item['inputs'][0]}.png")[border:-border, border:-border].astype(np.float32)
    height, width = pixels.shape
    if kind == 'room':
        alpha = np.ones(image.shape[:2], np.float32)
    elif kind == 'piece':
        # Pieces may be cut off by their bounding box, don't fade them out there
        small = small_parts(pixels > 0)
        alpha = straighten_outline(pixels > 0, small)
        # Next to the outline the colors are mixed with what's behind the piece, continue the ones from further inside
        solid = np.pad((pixels > 0).repeat(SCALE, 0).repeat(SCALE, 1) & (alpha > 0.5), 1, 'edge')
        inside = distance_transform_edt(solid)[1:-1, 1:-1] > SCALE * 0.75
        if inside.any():
            nearest = distance_transform_edt(~inside, return_indices=True)[1]
            smooth = cv2.GaussianBlur(image[nearest[0], nearest[1]], (0, 0), 2)
            image = np.where(inside[..., None], image, smooth * (1 - small[..., None]) + image * small[..., None])
    elif kind == 'cursor':
        alpha = enlarge_mask(pixels > 0, 0.7)
    else:
        def finished(name):
            upscaled = cv2.imread(f'{work}/up/{name}.png')[border:-border, border:-border].astype(np.float32)
            return restore_light(upscaled, cv2.imread(f'{work}/in/{name}.png')[PAD:-PAD, PAD:-PAD].astype(np.float32), body(pixels))

        image = finished(item['inputs'][0])
        if item['still']:
            moved = hold_still(item, colors)[2][PAD:-PAD, PAD:-PAD]
            still = finished(item['inputs'][1])
            image = still + (image - still) * np.clip(enlarge(moved), 0, 1)[..., None]
            # Brighter or darker in the same color
            change = enlarge(light_change(item, colors, moved)) / np.maximum(cv2.GaussianBlur(brightness(image), (0, 0), 4), 24)
            image = np.clip(image * (1 + change[..., None]), 0, 255)
        a = smooth_outline(body(pixels, keep_corners=True))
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


def upscale(work, args, model, keys, kind='png'):
    todo = [k for k in keys if not os.path.exists(f'{work}/up/{k}.{kind}')]
    batch, result = f'{work}/batch', f'{work}/batch-out'
    # In batches, the upscaler slows down badly when it runs out of video memory
    for i in range(0, len(todo), 400):
        for folder in (batch, result):
            shutil.rmtree(folder, ignore_errors=True)
            os.makedirs(folder)
        for k in todo[i:i + 400]:
            shutil.copy(f'{work}/in/{k}.png', batch)
        subprocess.run([args.upscaler, '-i', batch, '-o', result, '-n', model, '-m', args.models,
                        '-s', str(SCALE), '-t', '1024', '-j', '1:1:4', '-f', kind], check=True, stderr=subprocess.DEVNULL)
        if len(os.listdir(result)) < len(todo[i:i + 400]):
            sys.exit('The upscaler failed, does this computer have a graphics card with Vulkan?')
        for path in glob.glob(f'{result}/*.{kind}'):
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
    # Characters have no dithering, so they can have their own model
    characters = args.model + '-characters'
    if not os.path.exists(os.path.join(args.models, characters + '.bin')):
        characters = args.model
    contents = {}
    for model in {args.model, characters}:
        with open(os.path.join(args.models, model + '.bin'), 'rb') as f:
            contents[model] = hashlib.md5(f.read()).hexdigest()  # Part of the cache key, a retrained model may have the same name
    items, index = {}, []

    def add(file_hash, frame, pixels, kind, context=None, still=()):
        content = pixels.tobytes() + repr((pixels.shape, kind)).encode()
        if context is not None:
            content += context.tobytes()
        content += b''.join(p.tobytes() for p in still)
        name = hashlib.md5(content).hexdigest()[:16]
        model = characters if kind == 'klaymen' else args.model
        items.setdefault(name, dict(name=name, pixels=pixels, kind=kind, context=context, still=still, upscaler=model, model=contents[model]))
        index.append(f'{file_hash:08X} {frame} {name}')

    add(ROOM, 0, blb.bitmap(game.load(ROOM)[1])[0], 'room')
    add(CURSOR, 0, blb.bitmap(game.load(CURSOR)[1])[0], 'cursor')
    for file_hash, frame, pixels, context in room_pieces(game, colors):
        add(file_hash, frame, pixels, 'piece', context)
    still = {}
    for group in STILL:
        frames = blb.animation(game.load(group[0])[1], group[0])
        still.update(dict.fromkeys(group, frames))
    for file_hash in klaymen_animations():
        if file_hash in game.entries and file_hash not in [p[0] for p in PIECES]:
            for frame, pixels in enumerate(blb.animation(game.load(file_hash)[1], file_hash)):
                add(file_hash, frame, pixels, 'klaymen', still=still.get(file_hash, ()))

    print(f'{len(index)} frames, {len(items)} unique images')
    images = list(items.values())
    with ProcessPoolExecutor(6) as pool:
        for item, names in zip(images, pool.map(functools.partial(prepare, work, colors), images, chunksize=16)):
            item['inputs'] = names
        for model in contents:
            upscale(work, args, model, sorted({name for item in images if item['upscaler'] == model for name in item['inputs']}))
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
