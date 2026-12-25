"""Renders clay scenes to train with, and reduces pictures like the game did.

    python scenes.py --data DATA --count 3000

The scenes are made of lumps, limbs, stems and slabs of colored clay, with slits and holes like Klaymen's eyes. The
surfaces come from the height maps which download.py gets.
"""
import argparse
import ctypes
import functools
import glob
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tools'))
from bake import fill_outside  # noqa: E402, the figures must be prepared in the same way

HERE = os.path.dirname(os.path.abspath(__file__))
SIZE = 384
CLAY_COLORS = [
    (231, 183, 159), (199, 159, 131), (175, 131, 115), (143, 27, 43), (159, 39, 55), (240, 130, 145), (200, 90, 105),
    (110, 45, 55), (120, 150, 185), (150, 165, 205), (70, 95, 125), (120, 50, 20), (170, 70, 30), (60, 30, 20),
    (43, 25, 15), (90, 140, 40), (60, 110, 30), (200, 200, 90), (225, 70, 40), (90, 60, 40), (230, 225, 200),
    (120, 90, 150), (40, 60, 40), (235, 190, 70)]


@functools.lru_cache(1)
def dither_library():
    library = os.path.join(HERE, 'dither.dll' if os.name == 'nt' else 'dither.so')
    source = os.path.join(HERE, 'dither.c')
    if not os.path.exists(library) or os.path.getmtime(library) < os.path.getmtime(source):
        flags = ['-static'] if os.name == 'nt' else ['-fPIC']
        subprocess.run(['gcc', '-O2', '-shared', *flags, '-o', library, source], check=True)
    return ctypes.CDLL(library)


@functools.lru_cache(1)
def height_maps(data):
    maps = []
    for path in sorted(glob.glob(f'{data}/ph/*_disp.*') + glob.glob(f'{data}/acg/*_Displacement.jpg')):
        image = cv2.imread(path, 0)
        if image is None:
            continue
        image = cv2.resize(image, (1024, 1024), interpolation=cv2.INTER_AREA).astype(np.float32)
        image -= cv2.GaussianBlur(image, (0, 0), 40)
        if image.std() > 0.5:
            maps.append((image / image.std()).astype(np.float16))
    return maps


def surface(maps, n, r):
    """A piece of a height map. Coarse pieces are large lumps, fine ones give the clay a crisp texture."""
    image = r.choice(maps)
    fine = r.random() < 0.5
    size = min(1024, int(n * (r.uniform(0.75, 2) if fine else r.uniform(0.16, 0.75))))
    y, x = r.randint(0, 1024 - size), r.randint(0, 1024 - size)
    image = np.rot90(image[y:y + size, x:x + size].astype(np.float32), r.randint(0, 3)).copy()
    image = cv2.resize(image, (n, n), interpolation=cv2.INTER_AREA if size > n else cv2.INTER_CUBIC)
    blur = r.choice([0, 0.6, 1.0] if fine else [1.0, 1.5, 2.5, 4.0])
    if blur:
        image = cv2.GaussianBlur(image, (0, 0), blur)
    return image * r.choice([0.15, 0.3, 0.5, 0.8] if fine else [0.25, 0.5, 0.5, 1.0, 1.0, 1.6])


def marks(n, r):
    """What hands and tools leave behind in the clay: fingerprints, scratches and dents with crisp edges."""
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    height = np.zeros((n, n), np.float32)
    for _ in range(r.choice([0, 0, 1, 2])):
        # Finer ridges than this can't be seen in the small picture, the model would have to make them up
        x, y, radius, period = r.uniform(0, n), r.uniform(0, n), r.uniform(20, 55), r.uniform(9, 15)
        angle, stretch = r.uniform(0, np.pi), r.uniform(1.2, 2.2)
        u = (xx - x) * np.cos(angle) + (yy - y) * np.sin(angle)
        v = (-(xx - x) * np.sin(angle) + (yy - y) * np.cos(angle)) * stretch
        rings = np.hypot(u + r.uniform(-1, 1) * radius, v + r.uniform(-1, 1) * radius) + noise(n, n / 12, r) * 1.5
        height += np.sin(rings * 2 * np.pi / period) * np.exp(-((u ** 2 + v ** 2) / radius ** 2) ** 2) * r.uniform(0.3, 1.1)
    scratches = np.zeros((n, n), np.uint8)
    for _ in range(r.choice([0, 2, 5, 12])):
        x, y, angle, points, bend = r.uniform(0, n), r.uniform(0, n), r.uniform(0, 2 * np.pi), [], r.uniform(-0.04, 0.04)
        for _ in range(r.randint(3, 22)):
            points.append((x, y))
            angle += bend + r.gauss(0, 0.05)
            x, y = x + 5 * np.cos(angle), y + 5 * np.sin(angle)
        cv2.polylines(scratches, [np.int32(points)], False, 255, r.choice([1, 2, 2, 3]), cv2.LINE_AA)
    height -= cv2.GaussianBlur(scratches.astype(np.float32) / 255, (0, 0), r.uniform(0.4, 0.9)) * r.uniform(0.8, 3)
    for _ in range(r.choice([0, 0, 2, 4])):  # Pressed hollows: steep on one side, flat on the other
        x, y, a, b, angle = r.uniform(0, n), r.uniform(0, n), r.uniform(8, 40), r.uniform(5, 18), r.uniform(0, 2 * np.pi)
        u = ((xx - x) * np.cos(angle) + (yy - y) * np.sin(angle)) / a + noise(n, n / 10, r) * 0.08
        v = (-(xx - x) * np.sin(angle) + (yy - y) * np.cos(angle)) / b + noise(n, n / 10, r) * 0.08
        inside = np.clip(1 - u ** 2 - v ** 2, 0, 1)
        height -= np.sqrt(inside) * (0.55 + 0.45 * u) * b * r.uniform(0.2, 0.7)
    return height


def finger_dents(n, r):
    """Clay which was pressed into place with the fingers: hollows which cut into each other, with sharp ridges between
    them, and here and there thin folds. Returns the height, and how deep the folds are."""
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    size, main, stretch = r.uniform(22, 75), r.uniform(0, np.pi), r.uniform(1, 2.6)
    bend = size * r.uniform(0.15, 0.5)
    xx, yy = xx + noise(n, size * 0.9, r) * np.float32(bend), yy + noise(n, size * 0.9, r) * np.float32(bend)
    xx, yy = xx + noise(n, size * 0.25, r) * np.float32(bend * 0.12), yy + noise(n, size * 0.25, r) * np.float32(bend * 0.12)
    first, second = np.full((n, n), 1e6, np.float32), np.full((n, n), 1e6, np.float32)
    step = np.zeros((n, n), np.float32)
    for _ in range(min(160, int(1.3 * ((n + 2 * size) / size) ** 2 / stretch) + 3)):
        x, y, angle = r.uniform(-size, n + size), r.uniform(-size, n + size), main + r.gauss(0, 0.45)
        # Only where it can be the nearest one, this is slow
        reach = size * 1.6 * stretch + 3 * bend
        part = np.s_[max(0, int(y - reach)):max(0, int(y + reach)), max(0, int(x - reach)):max(0, int(x + reach))]
        dx, dy, one, two = xx[part] - np.float32(x), yy[part] - np.float32(y), first[part], second[part]
        u = (dx * np.float32(np.cos(angle)) + dy * np.float32(np.sin(angle))) * np.float32(1 / stretch)
        v = dy * np.float32(np.cos(angle)) - dx * np.float32(np.sin(angle))
        bowl = (u * u + v * v) * np.float32(r.uniform(0.7, 1.4) / size ** 2) + np.float32(r.uniform(0, 0.35))
        nearest = bowl < one
        second[part] = np.where(nearest, one, np.minimum(two, bowl))
        step[part] = np.where(nearest, np.float32(r.uniform(-1, 1)) + np.float32(r.uniform(-1, 1) / size) * v, step[part])
        first[part] = np.where(nearest, bowl, one)
    first, second = np.minimum(first, 5), np.minimum(second, 6)
    # Ridges and steps are only crisp in some places, elsewhere they are rubbed smooth
    crisp = np.clip(noise(n, n / r.uniform(3, 7), r) * 1.2 + r.uniform(0, 1), 0, 1)
    height = np.minimum(first, 1.2) * size * r.uniform(0.12, 0.4) + step * size * r.choice([0, 0.02, 0.05, 0.09])
    height = height * (0.3 + 0.7 * np.clip(noise(n, n / 2, r) + 0.7, 0, 1))
    height = height.astype(np.float32)
    height = cv2.GaussianBlur(height, (0, 0), size * r.uniform(0.05, 0.12)) * (1 - crisp) + cv2.GaussianBlur(height, (0, 0), 0.8) * crisp
    # The distance to the ridge in pixels
    gap = (second - first).astype(np.float32)
    slope = np.hypot(cv2.Sobel(gap, cv2.CV_32F, 1, 0), cv2.Sobel(gap, cv2.CV_32F, 0, 1)) / 8
    line = np.exp(-(gap / np.maximum(slope, 0.004) / r.uniform(0.8, 1.8)) ** 2)
    folds = line * np.clip(noise(n, size * 0.8, r) * 2 - r.uniform(0.8, 3), 0, 1) * crisp * r.uniform(0.5, 1)
    folds = cv2.GaussianBlur(folds.astype(np.float32), (0, 0), 0.6)
    return (height - folds * 2).astype(np.float32), folds


def cylinder(n, r, yy, xx, joint=None):
    """A flat cut roll of clay, like Klaymen's head. Like body_part, and also returns the height."""
    x, y = joint or (r.uniform(0, n), r.uniform(0, n))
    angle, b = r.uniform(0, 2 * np.pi), r.uniform(0.05, 0.17) * n
    a, tilt = b * r.uniform(0.7, 2.6), r.choice([0, r.uniform(0.05, 0.5)])
    u = (xx - x) * np.cos(angle) + (yy - y) * np.sin(angle)
    v = -(xx - x) * np.sin(angle) + (yy - y) * np.cos(angle)
    width = b * (1 + r.uniform(-0.15, 0.15) * np.clip(u / a, -1, 1))
    across = np.clip(1 - (v / width) ** 2, 0, 1)
    # The end is round when it's seen at an angle. Its edge is only a little worn.
    end = a + b * tilt * np.sqrt(across)
    worn = r.uniform(0.02, 0.18) * b
    du, dv = np.maximum(u - end, -a - u) + worn, np.abs(v) - width + worn
    distance = np.hypot(np.maximum(du, 0), np.maximum(dv, 0)) + np.minimum(np.maximum(du, dv), 0) - worn
    height = np.sqrt(across) * b * r.uniform(0.5, 1)
    if tilt:  # The cut faces the camera more or less
        start = a - b * tilt * np.sqrt(across)
        cut = np.clip((u - start) / 1.5, 0, 1)
        height = height * (1 - cut) + ((start - u) * r.uniform(-0.2, 0.8) + b * 0.6) * cut
    joint = tuple(float(np.clip(c, 0.15 * n, 0.85 * n)) for c in (x + a * np.cos(angle), y + a * np.sin(angle)))
    return distance, min(a, b), joint, height


def noise(n, scale, r):
    size = max(4, int(n / scale)) + 3
    values = np.random.RandomState(r.randint(0, 2 ** 31 - 1)).randn(size, size).astype(np.float32)
    return cv2.resize(values, (n, n), interpolation=cv2.INTER_CUBIC)


def slopes(height):
    height = height.astype(np.float32)
    return [np.clip(cv2.Sobel(height, cv2.CV_32F, dx, dy, ksize=3) / 8, -1.8, 1.8) for dx, dy in ((1, 0), (0, 1))]


def body_part(n, r, yy, xx, joint):
    """Like shape, but sized and placed like a part of a figure: a head, body, limb or stem next to the last part."""
    x, y = joint
    angle = r.uniform(0, np.pi)
    a, b = r.uniform(0.07, 0.24) * n, r.uniform(0.02, 0.1) * n
    if r.random() < 0.35:
        b = a * r.uniform(0.4, 0.9)  # Head or body
    x, y = x + a * 0.8 * np.cos(angle), y + a * 0.8 * np.sin(angle)
    u = (xx - x) * np.cos(angle) + (yy - y) * np.sin(angle)
    v = -(xx - x) * np.sin(angle) + (yy - y) * np.cos(angle)
    v = v + r.uniform(-0.05, 0.05) * n * np.sin(u / a * r.uniform(1, 2.5))
    corner = min(a, b) * r.uniform(0.3, 1)
    du, dv = np.abs(u) - a + corner, np.abs(v) - b + corner
    distance = np.hypot(np.maximum(du, 0), np.maximum(dv, 0)) + np.minimum(np.maximum(du, dv), 0) - corner
    joint = np.clip(x + a * 0.8 * np.cos(angle), 0.15 * n, 0.85 * n), np.clip(y + a * 0.8 * np.sin(angle), 0.15 * n, 0.85 * n)
    return distance, min(a, b), joint


def shape(n, r, yy, xx):
    """Returns the distance to the outline of a random shape, negative inside, and its size."""
    kind = r.random()
    x, y, angle = r.uniform(-0.1, 1.1) * n, r.uniform(-0.1, 1.1) * n, r.uniform(0, np.pi)
    u = (xx - x) * np.cos(angle) + (yy - y) * np.sin(angle)
    v = -(xx - x) * np.sin(angle) + (yy - y) * np.cos(angle)
    a, b = r.uniform(0.05, 0.45) * n, r.uniform(0.05, 0.45) * n
    if kind < 0.35:  # Lump
        distance = (np.sqrt((u / a) ** 2 + (v / b) ** 2) - 1) * min(a, b)
    elif kind < 0.65:  # Limb or stem
        b = r.uniform(0.025, 0.12) * n
        v = v + r.uniform(-0.25, 0.25) * n * np.sin(u / n * r.uniform(1, 5))
        distance = np.maximum(np.abs(v) - b, np.abs(u) - a * 1.6)
    else:  # Slab with round corners
        corner = r.uniform(0.02, 0.08) * n
        du, dv = np.abs(u) - a + corner, np.abs(v) - b + corner
        distance = np.hypot(np.maximum(du, 0), np.maximum(dv, 0)) + np.minimum(np.maximum(du, dv), 0) - corner
    return distance, min(a, b)


def half_closed_eyes(colors, gx, gy, distance, size, mask, r, yy, xx):
    """Adds slits whose upper part is covered by a lid, which ends in a dark horizontal line."""
    inside = np.argwhere(distance < -size * 0.35)
    if len(inside) == 0:
        return colors, gx, gy
    y, x = inside[r.randrange(len(inside))]
    tilt, gap = r.gauss(0, 0.15), r.uniform(20, 44)
    a, b, open_part = r.uniform(12, 26), r.uniform(3, 6), r.uniform(0.1, 0.9)
    dark = np.array([r.uniform(10, 60), r.uniform(8, 30), r.uniform(8, 25)], np.float32)
    for side in (0, 1):
        u = (xx - x - side * gap) * np.cos(tilt) + (yy - y) * np.sin(tilt)
        v = -(xx - x - side * gap) * np.sin(tilt) + (yy - y) * np.cos(tilt)
        # v is 0 at the end of the lid and grows downwards
        slit = np.clip(0.5 - (np.sqrt((v / (a * open_part + 3)) ** 2 + (u / b) ** 2) - 1) * b / 1.2, 0, 1) * np.clip(v + 0.5, 0, 1)
        width = b * r.uniform(1.6, 2.6)
        line = np.clip(1.2 - np.abs(v - (u / width) ** 2 * r.uniform(-2, 2)), 0, 1) * np.clip(width - np.abs(u), 0, 1)
        # The lid is a small bulge above the line
        lid = np.sqrt(np.clip(1 - (u / (width * 1.15)) ** 2 - ((v + a * 0.45) / (a * 0.5)) ** 2, 0, 1)) * b * r.uniform(0.8, 1.8)
        lx, ly = slopes(cv2.GaussianBlur(lid.astype(np.float32), (0, 0), 1.0))
        gx, gy = gx + lx * mask, gy + ly * mask
        hole = (np.maximum(slit, line * r.uniform(0.6, 1)) * mask)[..., None]
        colors = colors * (1 - hole) + dark * hole
    return colors, gx, gy


def render(maps, n, r, figure=False):
    """Returns a scene as RGB. With figure, it's a figure made of clay parts, and its mask is returned too."""
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)

    def clay():
        color = np.array(r.choice(CLAY_COLORS), np.float32) * r.uniform(0.8, 1.15)
        return color + np.array([r.gauss(0, 10) for _ in range(3)], np.float32)

    # The wall behind everything
    height = noise(n, n / 3, r) * r.uniform(0, 18) + noise(n, n / 9, r) * r.uniform(0, 6) + noise(n, n / 22, r) * r.uniform(0, 2)
    # Some walls are large and almost smooth
    plain = r.random() < 0.3
    height = height + surface(maps, n, r) * (r.choice([0, 0, r.uniform(0, 0.4)]) if plain else r.uniform(0.3, 2.2))
    if r.random() < (0.3 if plain else 0.6):
        height = height + marks(n, r)
    folds = np.zeros((n, n), np.float32)
    if r.random() < (0.1 if plain else 0.55):
        dents, folds = finger_dents(n, r)
        height = height * r.uniform(0, 0.6) + dents
    colors = np.ones((n, n, 3), np.float32) * clay()
    shadow = np.ones((n, n), np.float32)
    gx, gy = slopes(height)

    lights = []
    for _ in range(r.choice([1, 2, 2, 3])):
        turn, rise = r.uniform(0, 2 * np.pi), r.uniform(0.35, 1.1)
        direction = np.array([np.cos(turn) * np.cos(rise), np.sin(turn) * np.cos(rise), np.sin(rise)])
        lights.append((direction, r.uniform(0.5, 1.0)))

    cover, joint = np.zeros((n, n), np.float32), (r.uniform(0.3, 0.7) * n, r.uniform(0.3, 0.7) * n)
    for _ in range(r.randint(3, 8) if figure else r.randint(0, 3) if plain else r.randint(1, 7)):
        rolled = None
        if r.random() < (0.3 if figure else 0.12):
            distance, size, joint, rolled = cylinder(n, r, yy, xx, joint if figure else None)
        elif figure:
            distance, size, joint = body_part(n, r, yy, xx, joint)
        else:
            distance, size = shape(n, r, yy, xx)
        distance = distance + noise(n, n / r.uniform(6, 18), r) * r.uniform(0, 1.5 if figure else 3)
        mask = np.clip(0.5 - distance / 1.4, 0, 1)
        cover = np.maximum(cover, mask)
        radius = r.uniform(0.25, 1.0) * size
        rounded = np.sqrt(np.clip(1 - (1 - np.clip(-distance / radius, 0, 1)) ** 2, 0, 1)) * radius * r.uniform(0.5, 1.0)
        if rolled is not None:
            rounded = rolled
        # The first light throws a shadow
        length, direction = r.uniform(4, 40), lights[0][0]
        moved = cv2.warpAffine(mask, np.float32([[1, 0, -direction[0] * length], [0, 1, -direction[1] * length]]), (n, n))
        cast = 1 - r.uniform(0.3, 0.75) * cv2.GaussianBlur(moved, (0, 0), r.uniform(1.5, 12))
        shadow = np.minimum(shadow, cast) * (1 - mask) + mask
        # Really smooth clay is just as important, there the dots must disappear completely
        own = surface(maps, n, r) * r.uniform(0.15, 1.8) if r.random() < 0.7 else np.zeros((n, n), np.float32)
        if r.random() < 0.5:
            own = own + marks(n, r)
        folds = folds * (1 - mask)
        if r.random() < 0.15:
            dents, deep = finger_dents(n, r)
            own, folds = own * 0.5 + dents * 0.5, folds + deep * mask
        sx, sy = slopes(cv2.GaussianBlur(rounded.astype(np.float32), (0, 0), 1.0) + own)
        gx, gy = gx * (1 - mask) + sx * mask, gy * (1 - mask) + sy * mask
        height = height * (1 - mask) + (rounded * 0.3 + own) * mask
        colors = colors * (1 - mask[..., None]) + clay() * mask[..., None]
        if r.random() < 0.45:
            for _ in range(r.randint(1, 3)):  # Dark slits and holes
                inside = np.argwhere(distance < -size * 0.25)
                if len(inside) == 0:
                    break
                y, x = inside[r.randrange(len(inside))]
                angle = r.gauss(np.pi / 2, 0.35)
                u = (xx - x) * np.cos(angle) + (yy - y) * np.sin(angle)
                v = -(xx - x) * np.sin(angle) + (yy - y) * np.cos(angle)
                a, b = r.uniform(6, 26), r.uniform(2, 6)
                hole = np.clip(0.5 - (np.sqrt((u / a) ** 2 + (v / b) ** 2) - 1) * b / 1.2, 0, 1)
                dark = np.array([r.uniform(5, 55), r.uniform(5, 30), r.uniform(5, 25)], np.float32)
                colors = colors * (1 - hole[..., None]) + dark * hole[..., None]
                gx, gy = gx * (1 - hole / 2), gy * (1 - hole / 2)
        if r.random() < 0.3:
            colors, gx, gy = half_closed_eyes(colors, gx, gy, distance, size, mask, r, yy, xx)

    length = 1 / np.sqrt(gx * gx + gy * gy + 1)
    normals = np.dstack([-gx * length, -gy * length, length])
    light = np.full((n, n), r.uniform(0.12, 0.35), np.float32)
    shine = np.zeros((n, n), np.float32)
    hardness, glossy = r.uniform(8, 60), r.choice([0, 0, 0.1, 0.25, 0.5])
    for i, (direction, strength) in enumerate(lights):
        light += np.clip((normals * direction).sum(2), 0, 1) * strength * (shadow if i == 0 else 1)
        half = direction + np.array([0, 0, 1])
        half /= np.linalg.norm(half)
        shine += glossy * np.clip((normals * half).sum(2), 0, 1) ** hardness * strength * shadow
    light *= np.clip(1 + 0.35 * noise(n, n / 2, r) * r.random(), 0.25, 1.6)
    height = height.astype(np.float32)
    creases = np.clip(1 + (height - cv2.GaussianBlur(height, (0, 0), 6)) * 0.03, 0.8, 1.1)
    creases = creases * (1 - r.uniform(0.3, 0.75) * folds)  # No light gets into the folds
    image = (colors * (light * creases)[..., None] * r.uniform(0.75, 1.15) + shine[..., None] * 200) / 255
    image = np.clip(275.4 * image / (1 + 0.15 * image), 0, 255).astype(np.uint8)
    return (image, cover) if figure else image


def smudges(image, r):
    """Paints a few soft spots on an RGB picture. Without them, the model turns every faint speck into a hard dent."""
    n = image.shape[0]
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    image = image.astype(np.float32)
    for _ in range(r.randint(2, 14)):
        size, stretch, angle = 3 * 4 ** (r.random() ** 1.5), r.uniform(1, 2.5), r.uniform(0, np.pi)
        y, x = yy - r.uniform(0, n), xx - r.uniform(0, n)
        along, across = x * np.cos(angle) + y * np.sin(angle), y * np.cos(angle) - x * np.sin(angle)
        spot = np.exp(-0.5 * ((along / stretch) ** 2 + across ** 2) / size ** 2)[..., None] * r.uniform(0.1, 0.6)
        color = image * r.choice([0.2, 0.3, 0.5, 1.4]) if r.random() < 0.8 else np.array([r.uniform(20, 230) for _ in range(3)])
        image = image * (1 - spot) + color * spot
    return np.clip(image, 0, 255).astype(np.uint8)


def darker(image, r):
    """Other light on an RGB picture. The game's characters are darker than the rendered figures."""
    image = (image.astype(np.float32) / 255) ** r.uniform(1, 1.7) * r.uniform(0.55, 1.1)
    return (np.clip(image, 0, 1) * 255).astype(np.uint8)


def camera_noise(small, values, r):
    """Fine noise from before the dithering, probably of the camera. Without this the model takes it for texture of the clay."""
    n = small.shape[0]
    grain = values.randn(n, n, 1) * r.uniform(0, 1) + values.randn(n, n, 3) * r.uniform(0, 1)
    if r.random() < 0.4:
        grain = cv2.GaussianBlur(grain, (0, 0), r.uniform(0.3, 0.6))
    grain *= r.uniform(0, 1) ** 1.3 * 7 / max(grain.std(), 0.01)
    if r.random() < 0.5:  # Often stronger in one kind of light
        light = small.mean(2, keepdims=True) / 255
        grain *= 0.5 + (light if r.random() < 0.5 else 1 - light)
    return grain.astype(np.float32)


def degrade(image, r, out_of_focus=0.0, seed=None, plain=0.0):
    """Reduces an RGB picture to a quarter of its size and a small palette with dithering, like the game's art.

    Some rooms of the game are blurred, such as the first one. out_of_focus is how often to do that.
    seed gives other noise and colors with the same r. plain is how often every pixel just gets the nearest color of a
    palette which was made for other pictures too, without dithering. The game's characters are like that."""
    n = image.shape[0] // 4
    image = image.astype(np.float32)
    if r.random() < out_of_focus:
        image = cv2.GaussianBlur(image, (0, 0), r.uniform(1.6, 6.5))
    elif r.random() < 0.5:
        image = cv2.GaussianBlur(image, (0, 0), r.uniform(0.3, 1.6))
    small = cv2.resize(image, (n, n), interpolation=r.choice([cv2.INTER_AREA, cv2.INTER_AREA, cv2.INTER_LINEAR, cv2.INTER_CUBIC]))
    small = np.ascontiguousarray(np.clip(small, 0, 255), np.float32)
    plain = r.random() < plain
    chosen = r.randint(0, 2 ** 31 - 1)
    values = np.random.RandomState(chosen if seed is None else seed)
    if r.random() < (0.6 if plain else 0.75):
        noise = camera_noise(small, values, r) * (0.7 if plain else 1)
        small = np.ascontiguousarray(np.clip(small + noise, 0, 255), np.float32)
    # A picture has up to 256 colors, but only some of them are useful in this part of it
    count = r.choice([40, 64, 96, 140] if plain else [12, 24, 40, 64, 96, 140, 180])
    pixels = small.reshape(-1, 3)
    pixels = pixels[values.choice(len(pixels), min(len(pixels), 1500), replace=False)]
    pixels = (pixels + values.randn(*pixels.shape) * (r.uniform(2, 11) if plain else r.uniform(0, 5))).astype(np.float32)
    palette = cv2.kmeans(pixels, min(count, len(pixels) // 4), None, (3, 6, 1.0), 1, cv2.KMEANS_RANDOM_CENTERS)[2]
    if not plain and r.random() < 0.15:  # A color is missing and mixed from dots of two very different ones
        for color in pixels[:r.randint(1, 3)]:
            palette = palette[np.linalg.norm(palette - color, axis=1) > r.uniform(30, 100)]
            apart = values.randn(3)
            apart *= r.uniform(50, 230) / np.linalg.norm(apart)
            share = r.uniform(0.1, 0.5)
            palette = np.vstack([palette, color + apart * share, color - apart * (1 - share)])
    if plain and r.random() < 0.7:
        # The palette has few dark colors, and they were chosen for something else. Dark skin turns green in the game
        shift = np.array([-0.5, 1, -0.5]) if r.random() < 0.5 else values.randn(3)
        shift = (shift - shift.mean()) / max(np.linalg.norm(shift - shift.mean()), 0.1) * r.uniform(5, 40)
        light = palette.mean(axis=1, keepdims=True)
        wrong = (light[:, 0] < r.uniform(50, 120)) & (values.rand(len(palette)) < r.uniform(0.2, 0.8))
        palette[wrong] = (light + (palette - light) * r.uniform(0.2, 0.9) + shift)[wrong]
    palette = np.vstack([palette, values.uniform(0, 255, (r.randint(0, 24), 3))])
    # The game's colors only have 6 bits
    palette = np.clip(np.clip(palette / 4, 0, 63).round() * 4 + values.choice([0, 3]), 0, 255).astype(np.uint8)
    palette = np.ascontiguousarray(palette)
    amount = 0.0 if plain else r.choice([1.0, 1.0, 1.0, 1.0, 0.85, 0.6, 0.0])
    indices = np.zeros((n, n), np.uint8)
    pointer = ctypes.c_void_p
    dither_library().dither(small.ctypes.data_as(pointer), n, n, palette.ctypes.data_as(pointer), len(palette),
                            ctypes.c_float(amount), indices.ctypes.data_as(pointer))
    return palette[indices]


def degrade_cutout(image, mask, r, plain=0.8):
    """Like degrade, for a figure which is cut out and prepared by the art tool in the same way as Klaymen."""
    n = image.shape[0] // 4
    small = degrade(image, r, plain=plain)
    solid = cv2.resize(mask, (n, n), interpolation=cv2.INTER_AREA) > r.uniform(0.35, 0.65)
    if not solid.any():
        return small
    # The tool replaces the fringe along the outline with the colors next to it
    if r.random() < 0.7:
        depth = cv2.distanceTransform(np.pad(solid, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
        patches = cv2.resize(np.random.RandomState(r.randint(0, 2 ** 31 - 1)).rand(n // 4, n // 4), (n, n)) < r.uniform(0.3, 0.9)
        fringe = solid & (depth < r.choice([1.5, 1.5, 2.5])) & patches
        real = (solid & ~fringe).astype(np.float32)
        weight = cv2.GaussianBlur(real, (0, 0), 0.9)
        average = cv2.GaussianBlur(small * real[..., None], (0, 0), 0.9) / np.maximum(weight, 1e-6)[..., None]
        replace = fringe & (weight > 0.08)
        small = np.where(replace[..., None], average, small).round().astype(np.uint8)
    return fill_outside(small, solid)


def save_figure(data, seed):
    cv2.setNumThreads(1)
    path = f'{data}/figures/{seed:05d}.png'
    if not os.path.exists(path):
        image, mask = render(height_maps(data), SIZE, random.Random(seed + 500000), figure=True)
        cv2.imwrite(path, np.dstack([image[..., ::-1], (mask * 255).astype(np.uint8)]), [cv2.IMWRITE_PNG_COMPRESSION, 1])


def save_scene(data, seed):
    cv2.setNumThreads(1)
    path = f'{data}/scenes/{seed:05d}.png'
    if not os.path.exists(path):
        scene = render(height_maps(data), SIZE, random.Random(seed))
        cv2.imwrite(path, scene[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', required=True, help='folder which download.py filled')
    parser.add_argument('--count', type=int, default=5000)
    parser.add_argument('--figures', type=int, default=3000, help='number of figures, for cut-out sprites')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--preview', help='only write a few pairs to this picture')
    args = parser.parse_args()
    if args.preview:
        r, columns = random.Random(5), []
        for i in range(10):
            if i < 5:
                scene = render(height_maps(args.data), 256, r)
                small = degrade(scene, r)
            else:
                scene, mask = render(height_maps(args.data), 384, r, figure=True)
                small = degrade_cutout(scene, mask, r)
                scene = cv2.resize((scene * mask[..., None] + 90 * (1 - mask[..., None])).astype(np.uint8), (256, 256), interpolation=cv2.INTER_AREA)
            small = cv2.resize(small, (256, 256), interpolation=cv2.INTER_NEAREST)
            columns.append(np.vstack([scene, small]))
        cv2.imwrite(args.preview, np.hstack(columns)[..., ::-1])
        return
    for folder in ('scenes', 'figures'):
        os.makedirs(f'{args.data}/{folder}', exist_ok=True)
    start = time.time()
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(functools.partial(save_scene, args.data), range(args.count), chunksize=16))
        list(pool.map(functools.partial(save_figure, args.data), range(args.figures), chunksize=16))
    print(f'{args.count} scenes and {args.figures} figures in {time.time() - start:.0f} s')


if __name__ == '__main__':
    main()
