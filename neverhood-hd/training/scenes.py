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
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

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
    """A smoothed piece of a height map. Rough clay would teach the model to turn dithering into roughness."""
    image = r.choice(maps)
    size = min(1024, int(n * r.uniform(0.16, 0.75)))
    y, x = r.randint(0, 1024 - size), r.randint(0, 1024 - size)
    image = np.rot90(image[y:y + size, x:x + size].astype(np.float32), r.randint(0, 3)).copy()
    image = cv2.resize(image, (n, n), interpolation=cv2.INTER_AREA if size > n else cv2.INTER_CUBIC)
    return cv2.GaussianBlur(image, (0, 0), r.choice([1.0, 1.5, 2.5, 4.0])) * r.choice([0.25, 0.5, 0.5, 1.0, 1.0, 1.6])


def noise(n, scale, r):
    size = max(4, int(n / scale)) + 3
    values = np.random.RandomState(r.randint(0, 2 ** 31 - 1)).randn(size, size).astype(np.float32)
    return cv2.resize(values, (n, n), interpolation=cv2.INTER_CUBIC)


def slopes(height):
    height = height.astype(np.float32)
    return [np.clip(cv2.Sobel(height, cv2.CV_32F, dx, dy, ksize=3) / 8, -1.8, 1.8) for dx, dy in ((1, 0), (0, 1))]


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


def render(maps, n, r):
    """Returns a scene as RGB."""
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)

    def clay():
        color = np.array(r.choice(CLAY_COLORS), np.float32) * r.uniform(0.8, 1.15)
        return color + np.array([r.gauss(0, 10) for _ in range(3)], np.float32)

    # The wall behind everything
    height = noise(n, n / 3, r) * r.uniform(0, 18) + noise(n, n / 9, r) * r.uniform(0, 6) + noise(n, n / 22, r) * r.uniform(0, 2)
    height = height + surface(maps, n, r) * r.uniform(0.3, 2.2)
    colors = np.ones((n, n, 3), np.float32) * clay()
    shadow = np.ones((n, n), np.float32)
    gx, gy = slopes(height)

    lights = []
    for _ in range(r.choice([1, 2, 2, 3])):
        turn, rise = r.uniform(0, 2 * np.pi), r.uniform(0.35, 1.1)
        direction = np.array([np.cos(turn) * np.cos(rise), np.sin(turn) * np.cos(rise), np.sin(rise)])
        lights.append((direction, r.uniform(0.5, 1.0)))

    for _ in range(r.randint(1, 7)):
        distance, size = shape(n, r, yy, xx)
        distance = distance + noise(n, n / r.uniform(6, 18), r) * r.uniform(0, 3)
        mask = np.clip(0.5 - distance / 1.4, 0, 1)
        radius = r.uniform(0.25, 1.0) * size
        rounded = np.sqrt(np.clip(1 - (1 - np.clip(-distance / radius, 0, 1)) ** 2, 0, 1)) * radius * r.uniform(0.5, 1.0)
        # The first light throws a shadow
        length, direction = r.uniform(4, 40), lights[0][0]
        moved = cv2.warpAffine(mask, np.float32([[1, 0, -direction[0] * length], [0, 1, -direction[1] * length]]), (n, n))
        cast = 1 - r.uniform(0.3, 0.75) * cv2.GaussianBlur(moved, (0, 0), r.uniform(1.5, 12))
        shadow = np.minimum(shadow, cast) * (1 - mask) + mask
        own = surface(maps, n, r) * r.uniform(0.15, 1.8)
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
    image = (colors * (light * creases)[..., None] * r.uniform(0.75, 1.15) + shine[..., None] * 200) / 255
    return np.clip(275.4 * image / (1 + 0.15 * image), 0, 255).astype(np.uint8)


def degrade(image, r):
    """Reduces an RGB picture to a quarter of its size and a small palette with dithering, like the game's art."""
    n = image.shape[0] // 4
    image = image.astype(np.float32)
    if r.random() < 0.5:
        image = cv2.GaussianBlur(image, (0, 0), r.uniform(0.3, 1.6))
    small = cv2.resize(image, (n, n), interpolation=r.choice([cv2.INTER_AREA, cv2.INTER_AREA, cv2.INTER_LINEAR, cv2.INTER_CUBIC]))
    small = np.ascontiguousarray(np.clip(small, 0, 255), np.float32)
    # A picture has up to 256 colors, but only some of them are useful in this part of it
    count = r.choice([24, 40, 64, 96, 140, 180])
    values = np.random.RandomState(r.randint(0, 2 ** 31 - 1))
    pixels = small.reshape(-1, 3)
    pixels = pixels[values.choice(len(pixels), min(len(pixels), 1500), replace=False)]
    pixels = (pixels + values.randn(*pixels.shape) * r.uniform(0, 5)).astype(np.float32)
    palette = cv2.kmeans(pixels, min(count, len(pixels) // 4), None, (3, 6, 1.0), 1, cv2.KMEANS_RANDOM_CENTERS)[2]
    palette = np.vstack([palette, values.uniform(0, 255, (r.randint(0, 24), 3))])
    # The game's colors only have 6 bits
    palette = np.clip(np.clip(palette / 4, 0, 63).round() * 4 + values.choice([0, 3]), 0, 255).astype(np.uint8)
    palette = np.ascontiguousarray(palette)
    amount = r.choice([1.0, 1.0, 1.0, 1.0, 0.85, 0.6, 0.0])
    indices = np.zeros((n, n), np.uint8)
    pointer = ctypes.c_void_p
    dither_library().dither(small.ctypes.data_as(pointer), n, n, palette.ctypes.data_as(pointer), len(palette),
                            ctypes.c_float(amount), indices.ctypes.data_as(pointer))
    return palette[indices]


def save_scene(data, seed):
    cv2.setNumThreads(1)
    path = f'{data}/scenes/{seed:05d}.png'
    if not os.path.exists(path):
        scene = render(height_maps(data), SIZE, random.Random(seed))
        cv2.imwrite(path, scene[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', required=True, help='folder which download.py filled')
    parser.add_argument('--count', type=int, default=3000)
    parser.add_argument('--preview', help='only write a few pairs to this picture')
    args = parser.parse_args()
    if args.preview:
        r, columns = random.Random(5), []
        for _ in range(8):
            scene = render(height_maps(args.data), 256, r)
            small = cv2.resize(degrade(scene, r), (256, 256), interpolation=cv2.INTER_NEAREST)
            columns.append(np.vstack([scene, small]))
        cv2.imwrite(args.preview, np.hstack(columns)[..., ::-1])
        return
    os.makedirs(f'{args.data}/scenes', exist_ok=True)
    start = time.time()
    with ProcessPoolExecutor(8) as pool:
        list(pool.map(functools.partial(save_scene, args.data), range(args.count), chunksize=16))
    print(f'{args.count} scenes in {time.time() - start:.0f} s')


if __name__ == '__main__':
    main()
