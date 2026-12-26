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
# Between frames which show the same, the light flickers a little. LIGHT makes that stronger, because it's hardly visible
# without the dots of the original, but not stronger than LIGHT_LIMIT. LIGHT_BLUR is how soft it is.
LIGHT, LIGHT_LIMIT, LIGHT_BLUR = 3, 0.9, 2.5
REACH = 12  # Frames before and after which are averaged where he stands still
STILL_WEIGHT = 8  # How much more the frames in which he only stands count there
SHADOW = 64  # Klaymen uses the colors 1-63 in every room, 64 is his shadow
FRINGE_COLORS = [28, 29, 30, 32, 33, 34, 35, 36, 38, 39, 40]
SHADOW_BROWN = 1  # How much of the green is taken out of the shadows on him, 0 to 1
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


def find_lines(solid):
    """Returns the mask of lines which are only one or two pixels wide, such as a string he holds."""
    solid = np.pad(solid, 2).astype(np.uint8)
    square = np.ones((3, 3), np.uint8)
    thin = solid & ~cv2.dilate(cv2.morphologyEx(solid, cv2.MORPH_OPEN, square), square)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(thin)
    length = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    lines = (length >= 10) & (stats[:, cv2.CC_STAT_AREA] <= 2 * length) & (np.arange(len(stats)) > 0)
    return lines[labels][2:-2, 2:-2]


def body(pixels, keep_corners=False):
    """Returns Klaymen's mask without his shadow and without fringe pixels which stick out of his outline."""
    solid = np.pad((pixels > 0) & (pixels != SHADOW), 1)
    neighbors = cv2.filter2D(solid.astype(np.uint8), -1, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT) - solid
    loose = np.pad(np.isin(pixels, FRINGE_COLORS), 1) & (neighbors <= 4)
    if keep_corners:  # A corner of something solid isn't loose, such as at the flat top of his head
        for y, x in ((0, 0), (0, 2), (2, 0), (2, 2)):
            block = cv2.erode(solid.astype(np.uint8), np.ones((3, 3), np.uint8), anchor=(x, y), borderValue=0)
            loose &= block == 0
    if loose.any():
        loose &= ~find_lines(solid)
    return (solid & ~loose)[1:-1, 1:-1]


def find_shadows(pixels, solid):
    """Returns the mask of the shadows on him, such as his hand's on his leg. They have the colors of the green fringe,
    because the green screen shone on him there, but the fringe is only a thin strip."""
    olive = (np.isin(pixels, FRINGE_COLORS) & solid).astype(np.uint8)
    thick = cv2.morphologyEx(olive, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(thick)
    large = (stats[:, cv2.CC_STAT_AREA] >= 30) & (np.arange(len(stats)) > 0)
    return (cv2.dilate(large[labels].astype(np.uint8), np.ones((3, 3), np.uint8)) & olive) > 0


def clean_outline(image, pixels, solid):
    """Removes the olive fringe which the original green screen left around Klaymen."""
    depth = distance_transform_edt(solid)
    # The fringe always has the same few colors. Inside of him they are real, so only follow them in from the outline.
    shadows = find_shadows(pixels, solid)
    olive = np.isin(pixels, FRINGE_COLORS) & ~shadows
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
    strength = np.maximum(strength * ~shadows, SHADOW_BROWN * shadows)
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


def remove_dots(image, solid):
    """Removes the dots which are left of the fringe around narrow gaps, such as between his legs. The upscaler made
    marks out of them. Darker or brighter dots are real, such as his eyes, and so is what's next to them
    or on his lips."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    gaps = cv2.morphologyEx(solid.astype(np.uint8), cv2.MORPH_CLOSE, kernel) & ~solid.astype(np.uint8) & 1
    _, labels, stats, _ = cv2.connectedComponentsWithStats(gaps)
    long = (np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) >= 5) & (np.arange(len(stats)) > 0)
    near = cv2.dilate(long[labels].astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    if not near.any():
        return image
    without = cv2.medianBlur(image, 3)
    contrast = np.abs(brightness(image) - brightness(without))
    red = image[..., 2].astype(int) - image[..., 1] > 70
    real = cv2.dilate((((contrast > 30) | red) & solid).astype(np.uint8), np.ones((5, 5), np.uint8))
    strength = np.clip(contrast / 7 - 1, 0, 1) * (1 - real)
    strength *= cv2.GaussianBlur(near.astype(np.float32), (0, 0), 1)
    return (image + (without.astype(np.float32) - image) * strength[..., None]).round().astype(np.uint8)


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
    image = fill_outside(image, solid)
    return remove_dots(image, solid) if klaymen else image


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


def strengthen_light(change, area):
    """Makes the flicker stronger. Not when all of him gets darker, that would look like a different picture."""
    if area.sum() < 50:
        return np.zeros_like(change)
    overall = change[area].mean()
    strength = np.clip(LIGHT_LIMIT / max((change - overall)[area].std(), 1e-3), 1, LIGHT)
    return overall + strength * (change - overall)


def soften_light(change, solid):
    weight = cv2.GaussianBlur(solid.astype(np.float32), (0, 0), LIGHT_BLUR)
    return cv2.GaussianBlur((change * solid).astype(np.float32), (0, 0), LIGHT_BLUR) / np.maximum(weight, 0.05)


def light_change(item, colors, moved):
    """Returns how much brighter this frame is than the average one, without the details. The lamps flickered a little."""
    frames = [item['pixels'], *item['still']]
    solid = np.logical_and.reduce([body(pixels) for pixels in frames]) & (moved < 0.01)
    light = [brightness(colors[pixels][..., ::-1]) for pixels in frames]
    return strengthen_light(soften_light(light[0] - np.mean(light[1:], axis=0), solid), solid)


def add_light(image, change):
    """Makes it brighter or darker in the same color"""
    return image * (1 + (change / np.maximum(cv2.GaussianBlur(brightness(image), (0, 0), 4), 24))[..., None])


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


def pull_tight(mask, reach):
    """Pulls an outline tight like a string, but it can't move further than about reach pixels. Returns the enlarged mask."""
    solid = mask.repeat(SCALE, 0).repeat(SCALE, 1)
    depth = np.maximum(distance_transform_edt(solid), distance_transform_edt(~solid))
    steps = solid.astype(np.float32)
    fixed, line = depth > reach * SCALE, steps.copy()
    for _ in range(20):
        line = np.clip((cv2.GaussianBlur(line, (0, 0), SCALE) - 0.5) * 3 + 0.5, 0, 1)
        line[fixed] = steps[fixed]
    return line


def straighten_outline(mask, small):
    """Turns the pixel steps of a piece into a smooth line. Almost upright edges have long steps, a blur can't hide them.

    The outline is pulled tight like a string, but it can't move further than about a pixel from where it was."""
    line = pull_tight(np.pad(mask, PAD, 'edge'), 0.75)
    border = SCALE * PAD
    line = np.clip((cv2.GaussianBlur(line, (0, 0), 3) - 0.5) * 5 + 0.5, 0, 1)[border:-border, border:-border]
    # Small parts would become angular or too thin, those keep their shape
    return line * (1 - small) + enlarge_mask(mask, 0.7, 'edge') * small


def thin_parts(mask, width):
    """Finds parts, and gaps, which are thinner than this. Returns them with some space around them, enlarged, with soft edges."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width))
    thin = np.zeros([n + 2 * PAD for n in mask.shape], np.uint8)
    for part in (np.pad(mask, PAD), ~np.pad(mask, PAD)):
        solid = part.astype(np.uint8)
        thin |= solid & ~cv2.dilate(cv2.morphologyEx(solid, cv2.MORPH_OPEN, kernel), np.ones((3, 3), np.uint8))
    thin = cv2.dilate(thin, np.ones((5, 5), np.uint8))[PAD:-PAD, PAD:-PAD]
    return np.clip(enlarge(thin.astype(np.float32), 1.0, 'constant') * 2, 0, 1)


def round_outline(mask):
    """Rounds off the pixel steps of an outline, but keeps parts which are too thin for that."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    solid = np.pad(mask, PAD).astype(np.uint8)
    thin = solid & ~cv2.dilate(cv2.morphologyEx(solid, cv2.MORPH_OPEN, kernel), np.ones((3, 3), np.uint8))
    thin = cv2.dilate(thin, np.ones((3, 3), np.uint8))[PAD:-PAD, PAD:-PAD] & mask
    smooth = np.maximum(enlarge_mask(mask, 1.25, corners=1.5), enlarge_mask(mask, 0.7) * enlarge_mask(thin, 1.0))
    # Don't fill notches, such as between the stem and his head
    return np.minimum(smooth, np.clip(enlarge(mask.astype(np.float32), 0.6, 'constant') * 3.5 - 0.95, 0, 1))


def edge_distance(mask):
    """Returns how far away the outline is, positive inside of it"""
    inside = mask > 0.5
    distance = distance_transform_edt(inside) - distance_transform_edt(~inside)
    return cv2.GaussianBlur(distance.astype(np.float32), (0, 0), 2)


def draw_lines(mask):
    """Returns the thin lines enlarged. Rounding off their outline would break them, so they're drawn anew along their
    middle, with an even width."""
    lines = find_lines(mask)
    canvas = np.zeros([n * SCALE * 4 for n in mask.shape], np.uint8)
    rest = cv2.dilate((mask & ~lines).astype(np.uint8), np.ones((3, 3), np.uint8))
    count, labels = cv2.connectedComponents(lines.astype(np.uint8))
    for i in range(1, count):
        points = np.argwhere(labels == i)
        axis = int(np.ptp(points[:, 1]) > np.ptp(points[:, 0]))  # The direction in which it's longer
        steps = np.unique(points[:, axis])
        middle = np.array([points[points[:, axis] == n, 1 - axis].mean() for n in steps])
        # Mirrored around its ends, so that smoothing doesn't bend them
        n = min(12, len(middle) - 1)
        padded = np.concatenate([2 * middle[0] - middle[n:0:-1], middle, 2 * middle[-1] - middle[-2:-n - 2:-1]])
        weights = np.exp(-(np.arange(-n, n + 1) / 4) ** 2 / 2)
        middle = np.convolve(padded, weights / weights.sum(), 'valid')
        path = np.stack([steps, middle], 1).astype(np.float64)
        width = len(points) / np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
        for end, inner in ((0, min(4, len(path) - 1)), (-1, max(-5, -len(path)))):
            y, x = path[end].round().astype(int)[::1 if axis == 0 else -1].clip(0, np.array(mask.shape) - 1)
            direction = path[end] - path[inner]
            # Reaches into what it hangs on
            path[end] += direction / np.linalg.norm(direction) * (2.5 if rest[y, x] else 0.2)
        if axis == 0:
            path = path[:, ::-1]
        path = ((path + 0.5) * SCALE * 4 - 0.5) * 16
        cv2.polylines(canvas, [path.round().astype(np.int32)], False, 255, round(np.clip(width, 1.1, 1.6) * SCALE * 4),
                      cv2.LINE_AA, 4)
    return cv2.resize(canvas, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def smooth_outline(mask):
    """Turns the pixel steps of Klaymen's outline into smooth lines.

    Rounding them off isn't enough where an edge is almost level or upright, long steps become waves there. Such edges are
    pulled tight, by at most about half a pixel. Corners, fingers and other small parts are only rounded off."""
    lines = draw_lines(mask)
    mask = mask & ~find_lines(mask)
    thin = np.pad(thin_parts(mask, 7), SCALE * PAD)
    rounded, line = np.pad(round_outline(mask), SCALE * PAD), pull_tight(np.pad(mask, PAD), 0.6)
    line = (cv2.GaussianBlur(line, (0, 0), 2) > 0.5).astype(np.float32)
    edge = line != cv2.erode(line, np.ones((3, 3), np.uint8))
    if edge.any():
        # Half of the area around a straight edge is inside
        bent = np.clip((np.abs(cv2.GaussianBlur(line, (0, 0), 2.5 * SCALE) - 0.5) - 0.05) / 0.05, 0, 1)
        around = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3 * SCALE + 1, 3 * SCALE + 1))
        bent = cv2.dilate((bent * edge).astype(np.float32), around)
        nearest = distance_transform_edt(~edge, return_indices=True)[1]
        bent = np.maximum(cv2.GaussianBlur(bent[nearest[0], nearest[1]], (0, 0), SCALE), thin)
        # Mixing the masks would leave something half transparent between the two lines
        distance = edge_distance(line) * (1 - bent) + edge_distance(rounded) * bent
        rounded = np.clip(distance * 0.4 + 0.5, 0, 1) * (1 - thin) + rounded * thin
    border = SCALE * PAD
    return np.maximum(rounded[border:-border, border:-border], lines)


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
            image = np.clip(add_light(image, enlarge(light_change(item, colors, moved))), 0, 255)
        a = smooth_outline(body(pixels, keep_corners=True))
        s = soft_shadow(pixels) * (1 - a)
        alpha = a + s
        shadow_color = colors[SHADOW][::-1].astype(np.float32)
        image = (image * a[..., None] + shadow_color * s[..., None]) / np.maximum(alpha, 1e-3)[..., None]
    bgra = np.dstack([image, alpha * 255]).clip(0, 255).round().astype(np.uint8)
    bgra[bgra[..., 3] == 0] = 0
    folder = f'{work}/klaymen' if kind == 'klaymen' else out
    write_art(f"{folder}/{item['name']}.hdz", bgra)


def write_art(path, bgra):
    height, width = bgra.shape[:2]
    data = b'NHD1' + struct.pack('<HH', width // SCALE, height // SCALE) + bgra.tobytes()
    with open(path, 'wb') as f:
        f.write(gzip.compress(data, 1, mtime=0))


def read_art(path):
    with gzip.open(path) as f:
        data = f.read()
    width, height = struct.unpack_from('<HH', data, 4)
    return np.frombuffer(data, np.uint8, offset=8).reshape(height * SCALE, width * SCALE, 4)


class Steady:
    """Finds the parts of an animation which don't change, and averages them. The upscaler draws them differently every time.

    Only what looks the same in all frames in between is averaged. So nothing is frozen, and slow movements stay smooth."""

    def __init__(self, colors, frames):
        """frames: (pixels, x, y, name, weight)"""
        self.frames, self.cache = frames, {}
        self.left, self.top = min(f[1] for f in frames) - PAD, min(f[2] for f in frames) - PAD
        size = (max(f[2] + f[0].shape[0] for f in frames) + PAD - self.top, max(f[1] + f[0].shape[1] for f in frames) + PAD - self.left)
        self.solid, self.light, self.images, self.masks, self.shadows = [], [], [], [], []
        for pixels, x, y, *_ in frames:
            whole = np.zeros(size, np.uint8)
            whole[y - self.top:y - self.top + pixels.shape[0], x - self.left:x - self.left + pixels.shape[1]] = pixels
            image = colors[whole][..., ::-1].astype(np.float32)
            self.images.append(image)
            self.solid.append(body(whole))
            self.light.append(brightness(image))
            self.masks.append(cv2.GaussianBlur(self.solid[-1].astype(np.float32), (0, 0), 2.5))
            self.shadows.append(cv2.GaussianBlur((whole == SHADOW).astype(np.float32), (0, 0), 2))

    def same(self, a, b):
        """Returns where two frames show the same, 0 to 1. The limits are above what the dots of the dithering change."""
        key = min(a, b), max(a, b)
        if key not in self.cache:
            both = (self.solid[a] & self.solid[b]).astype(np.float32)
            weight = cv2.GaussianBlur(both, (0, 0), 2.5)
            color = np.abs(cv2.GaussianBlur((self.images[a] - self.images[b]) * both[..., None], (0, 0), 2.5)).max(axis=2)
            color = color / np.maximum(weight, 0.25) * (weight > 0.05)
            change = np.maximum((color - 3.5) / 3, (np.abs(self.masks[a] - self.masks[b]) - 0.055) / 0.045)
            change = np.clip(np.maximum(change, (np.abs(self.shadows[a] - self.shadows[b]) - 0.1) / 0.1), 0, 1)
            change = cv2.dilate(change, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
            if len(self.cache) > REACH ** 2 * 4:
                del self.cache[next(iter(self.cache))]
            self.cache[key] = 1 - np.clip(cv2.GaussianBlur(change, (0, 0), 1.5), 0, 1)
        return self.cache[key]

    def still_part(self, a, b):
        solid = self.solid[a] | self.solid[b]
        return float(self.same(a, b)[solid].mean()) if solid.any() else 0.0

    def similar(self, frame, loop):
        """Returns the frames to average with this one, and how much each counts at every pixel"""
        count = len(self.frames)
        found = [(frame, np.ones(self.solid[0].shape, np.float32))]
        for step in (-1, 1):
            still = found[0][1]
            for distance in range(1, min(REACH, (count - 1) // 2 if loop else count) + 1):
                other = frame + step * distance
                if loop:
                    other %= count
                elif not 0 <= other < count:
                    break
                still = np.minimum(still, self.same(frame, other))
                weight = np.clip((still - 0.3) / 0.7, 0, 1)
                if not weight[self.solid[frame] | self.solid[other]].any():
                    break
                found.append((other, weight))
        return [(other, weight * self.frames[other][4]) for other, weight in found]

    def light_change(self, frame, similar):
        total, light = np.zeros_like(self.light[0]), np.zeros_like(self.light[0])
        for other, weight in similar:
            weight = weight * self.solid[other]
            light += self.light[other] * weight
            total += weight
        still = np.clip((total - self.frames[frame][4]) / 2, 0, 1) * self.solid[frame]
        change = soften_light(self.light[frame] - light / np.maximum(total, 1e-3), still)
        edge = np.clip(cv2.GaussianBlur(still.astype(np.float32), (0, 0), LIGHT_BLUR) * 1.5, 0, 1)
        return strengthen_light(change, still > 0.5) * edge

    def average(self, frame, loop, read):
        """Returns the finished picture of a frame. read: returns the upscaled picture for a name"""
        pixels, x, y, name, _ = self.frames[frame]
        similar = self.similar(frame, loop)
        if len(similar) == 1:
            return read(name)
        height, width = pixels.shape

        def part(values):  # The part of this frame, enlarged
            top, left = y - self.top, x - self.left
            border = SCALE * PAD
            values = values[top - PAD:top + height + PAD, left - PAD:left + width + PAD]
            return cv2.resize(values, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_LINEAR)[border:-border, border:-border]

        total, weights = np.zeros((height * SCALE, width * SCALE, 4), np.float32), np.zeros((height * SCALE, width * SCALE), np.float32)
        for other, weight in similar:
            weight = part(weight)
            weights += weight
            other_pixels, other_x, other_y, other_name, _ = self.frames[other]
            dx, dy = other_x - x, other_y - y
            x0, x1 = max(0, dx) * SCALE, min(width, dx + other_pixels.shape[1]) * SCALE
            y0, y1 = max(0, dy) * SCALE, min(height, dy + other_pixels.shape[0]) * SCALE
            if x0 >= x1 or y0 >= y1:
                continue
            image = read(other_name)[y0 - dy * SCALE:y1 - dy * SCALE, x0 - dx * SCALE:x1 - dx * SCALE].astype(np.float32)
            image[..., :3] *= image[..., 3:] / 255
            total[y0:y1, x0:x1] += image * weight[y0:y1, x0:x1, None]
        total /= weights[..., None]
        image = total[..., :3] / np.maximum(total[..., 3:] / 255, 1e-3)
        image = add_light(image, part(self.light_change(frame, similar)))
        bgra = np.dstack([image, total[..., 3]]).clip(0, 255).round().astype(np.uint8)
        bgra[bgra[..., 3] == 0] = 0
        return bgra


def finish_animation(work, out, colors, standing, animation):
    """Writes the finished pictures of one of Klaymen's animations and returns their names.

    standing: the animations in which he stands still. Most others start or end like one of them, so that nothing jumps."""
    cv2.setNumThreads(1)
    read = functools.lru_cache(maxsize=2 * REACH + 20)(lambda name: read_art(f'{work}/klaymen/{name}.hdz'))

    def similar_standing(frame):
        best, found = 0.3, []
        for frames in standing:
            part = Steady(colors, [frame, frames[0]]).still_part(0, 1)
            if part > best:
                best, found = part, frames
        return found

    if any(animation[0][3] == frames[0][3] for frames in standing) or len(animation) < 2:
        pictures = [read(frame[3]) for frame in animation]
    else:
        before, after = similar_standing(animation[0]), similar_standing(animation[-1])
        steady = Steady(colors, before + animation + after)
        parts = [steady.still_part(i - 1, i) for i in range(1, len(animation))]
        loop = not before and not after and steady.still_part(len(animation) - 1, 0) >= np.median(parts)
        pictures = [steady.average(len(before) + i, loop, read) for i in range(len(animation))]
    names = []
    for picture in pictures:
        names.append(hashlib.md5(picture.tobytes() + repr(picture.shape).encode()).hexdigest()[:16])
        write_art(f'{out}/{names[-1]}.hdz', picture)
    return names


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
    for folder in (f'{work}/in', f'{work}/up', f'{work}/klaymen', out):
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
        if kind != 'klaymen':
            index.append(f'{file_hash:08X} {frame} {name}')
        return name

    add(ROOM, 0, blb.bitmap(game.load(ROOM)[1])[0], 'room')
    add(CURSOR, 0, blb.bitmap(game.load(CURSOR)[1])[0], 'cursor')
    for file_hash, frame, pixels, context in room_pieces(game, colors):
        add(file_hash, frame, pixels, 'piece', context)
    still, animations = {}, {}
    for group in STILL:
        frames = blb.animation(game.load(group[0])[1], group[0])
        still.update(dict.fromkeys(group, frames))
    for file_hash in klaymen_animations():
        if file_hash in game.entries and file_hash not in [p[0] for p in PIECES]:
            data = game.load(file_hash)[1]
            frames = zip(blb.animation(data, file_hash), blb.frame_positions(data, file_hash))
            animations[file_hash] = [(pixels, x, y, add(file_hash, frame, pixels, 'klaymen', still=still.get(file_hash, ())), 1)
                                     for frame, (pixels, (x, y)) in enumerate(frames)]
    standing = [[(*frame[:4], STILL_WEIGHT) for frame in animations[group[0]]] for group in STILL if group[0] in animations]

    print(f'{len(index) + sum(map(len, animations.values()))} frames, {len(items)} unique images')
    images = list(items.values())
    with ProcessPoolExecutor(6) as pool:
        for item, names in zip(images, pool.map(functools.partial(prepare, work, colors), images, chunksize=16)):
            item['inputs'] = names
        for model in contents:
            upscale(work, args, model, sorted({name for item in images if item['upscaler'] == model for name in item['inputs']}))
        list(pool.map(functools.partial(pack, work, out, colors), images, chunksize=8))
        # The longest ones first, so that none of them is left over at the end
        order = sorted((h for h in animations if animations[h]), key=lambda h: -len(animations[h]))
        finish = functools.partial(finish_animation, work, out, colors, standing)
        for file_hash, names in zip(order, pool.map(finish, [animations[h] for h in order])):
            index += [f'{file_hash:08X} {frame} {name}' for frame, name in enumerate(names)]
    keep = {line.split()[2] for line in index}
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
