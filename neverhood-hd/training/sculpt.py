"""Makes pictures of sculpted clay: carved lines, rolls, combed and torn clay, holes, slabs and hand-pressed walls.

    python sculpt.py --data DATA --count 5000 --workers 8

Everything is one height map, so the light, the shadows and the dark insides of grooves fit the shape of the clay.
"""
import argparse
import glob
import os
import random
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from scenes import CLAY_COLORS, finger_dents, height_maps, noise, surface

SIZE = 384
LARGER = 1.5  # Drawn larger, then reduced, for clean edges


def blur(image, size):
    return cv2.GaussianBlur(image.astype(np.float32), (0, 0), max(size, 0.05))


def distance_to(lines, n):
    """The distance of every pixel to the lines, a bit more exact than pixels."""
    image = np.full((n * 2, n * 2), 255, np.uint8)
    for line in lines:
        cv2.polylines(image, [np.int32(np.array(line) * 2 * 16)], False, 0, 1, cv2.LINE_8, 4)
    return cv2.resize(cv2.distanceTransform(image, cv2.DIST_L2, 5), (n, n), interpolation=cv2.INTER_AREA) / 2


def hand_drawn(points, r, shake=1.0):
    """Adds points in between, and the small mistakes of a hand."""
    points = np.array(points, np.float32)
    lengths = np.hypot(*np.diff(points, axis=0).T)
    along = np.concatenate([[0], np.cumsum(lengths)])
    count = max(2, int(along[-1] / 3))
    at = np.linspace(0, along[-1], count)
    line = np.stack([np.interp(at, along, points[:, i]) for i in range(2)], 1)
    wobble = np.array([[r.gauss(0, 1) for _ in range(2)] for _ in range(count // 8 + 3)], np.float32)
    x = np.linspace(0, len(wobble) - 1, count)
    return line + np.stack([np.interp(x, range(len(wobble)), wobble[:, i]) for i in range(2)], 1) * shake


def curve(n, r):
    """One line somewhere in the picture: straight, bent, wavy, or a round or angular outline."""
    kind, x, y = r.random(), r.uniform(0, n), r.uniform(0, n)
    angle = r.uniform(0, 2 * np.pi)
    if kind < 0.6:
        length, bend = r.uniform(0.1, 0.9) * n, r.choice([0, 0, r.uniform(-2, 2)])
        wave, waves = r.choice([0, 0, r.uniform(3, 14)]), r.uniform(1, 4)
        t = np.linspace(0, 1, 60)
        a = angle + bend * t
        points = np.stack([np.cumsum(np.cos(a)), np.cumsum(np.sin(a))], 1) * length / 60
        points += np.stack([-np.sin(a), np.cos(a)], 1) * (np.sin(t * waves * 2 * np.pi) * wave)[:, None]
        points += (x, y)
    elif kind < 0.8:
        a, b = r.uniform(6, 60), r.uniform(0.6, 1.5)
        t = np.linspace(0, 2 * np.pi, 60)
        points = np.stack([x + a * np.cos(t), y + a * b * np.sin(t)], 1)
    else:
        corners, a = r.choice([3, 4, 4, 4, 5]), r.uniform(12, 90)
        t = angle + np.arange(corners + 1) * 2 * np.pi / corners
        points = np.stack([x + a * np.cos(t), y + a * r.uniform(0.6, 1.4) * np.sin(t)], 1)
    return hand_drawn(points, r, r.uniform(0.2, 1.6))


def groove(distance, width, depth, rim):
    """A line pressed in with a tool: the clay it displaces makes a rim next to it."""
    return -depth * np.exp(-(distance / width) ** 4) + rim * np.exp(-((distance - width * 1.5) / (width * 0.5)) ** 2)


def carved(height, n, r):
    width = r.uniform(1.6, 10)
    depth, rim = width * r.uniform(0.7, 2), width * r.choice([0, r.uniform(0, 0.5)])
    if r.random() < 0.25:  # Writing, or rows of small signs
        size, lines = r.uniform(12, 36), []
        width, tilt = r.uniform(1.3, 2.6), r.uniform(-0.15, 0.15)
        depth, rim = width * r.uniform(0.8, 1.6), 0
        left, top = r.uniform(0, n / 2), r.uniform(0, n / 2)
        for row in range(r.randint(1, 7)):
            for column in range(r.randint(4, 24)):
                x, y = left + column * size, top + row * size * 1.7 + column * size * tilt
                for _ in range(r.randint(0, 3)):
                    points = [(x + r.uniform(0, 0.7) * size, y + r.uniform(0, 1) * size) for _ in range(r.randint(2, 4))]
                    lines.append(hand_drawn(points, r, 0.3))
    elif r.random() < 0.3:  # Lines next to each other, like planks or drawn hair
        first, angle, gap = curve(n, r), r.uniform(0, 2 * np.pi), r.uniform(5, 45)
        lines = [first + np.array([np.cos(angle), np.sin(angle)]) * gap * (i + r.gauss(0, 0.1)) for i in range(r.randint(2, 9))]
    else:
        lines = [curve(n, r) for _ in range(r.randint(1, 7))]
    distance = distance_to(lines, n) if lines else np.full((n, n), 99, np.float32)
    distance = distance + noise(n, r.uniform(5, 20), r) * width * 0.12
    return height + groove(np.maximum(distance, 0), width, depth, rim)


def rolls(height, n, r):
    """Rolls or ribbons of clay lying on the surface, sometimes several next to each other."""
    line, width = curve(n, r), r.uniform(7, 38)
    angle, flat = r.uniform(0, 2 * np.pi), r.choice([1, 1, 0.5])
    color = np.zeros((n, n), np.float32)
    for i in range(r.choice([1, 1, 2, 3, 4])):
        offset = np.array([np.cos(angle), np.sin(angle)]) * i * width * r.uniform(1.3, 1.9)
        distance = distance_to([line + offset], n) + noise(n, width * 2, r) * width * 0.08
        across = np.clip(1 - (distance / width) ** 2, 0, 1)
        base = blur(height, width)  # It rests on what's below, and hides its details
        height = np.maximum(height, base - 2 + np.sqrt(across) * width * flat * r.uniform(0.7, 1.1) - (across == 0) * 999)
        color = np.maximum(color, np.clip((width - distance) / 1.2 + 0.5, 0, 1))
    return height, color


def slabs(height, n, r):
    """A flat piece laid on top, or an opening cut into the clay, with a rounded edge."""
    distance = -np.full((n, n), 1e3, np.float32)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    x, y, a, b, angle = r.uniform(0, n), r.uniform(0, n), r.uniform(15, 130), r.uniform(15, 130), r.gauss(0, 0.2)
    u, v = (xx - x) * np.cos(angle) + (yy - y) * np.sin(angle), (yy - y) * np.cos(angle) - (xx - x) * np.sin(angle)
    corner = min(a, b) * r.uniform(0.1, 1)
    du, dv = np.abs(u) - a + corner, np.abs(v) - b + corner
    distance = corner - np.hypot(np.maximum(du, 0), np.maximum(dv, 0)) - np.minimum(np.maximum(du, dv), 0)
    distance = distance + noise(n, r.uniform(15, 60), r) * r.uniform(0, 2.5)
    thick, edge = r.uniform(4, 22), r.uniform(1, 9)
    step = np.clip(distance / edge, 0, 1)
    step = np.sqrt(1 - (1 - step) ** 2) * thick
    mask = np.clip(distance / 1.2 + 0.5, 0, 1)
    if r.random() < 0.4:
        inside = blur(height, 6) * mask + height * (1 - mask)
        return inside - np.clip(distance / r.uniform(1, 4), 0, 1) * thick * 1.5, mask
    return height * (1 - mask * r.uniform(0.3, 1)) + step, mask


def combed(n, r):
    """Bark-like strokes of a tool which was pulled through the clay."""
    angle, size = r.uniform(0, np.pi), r.uniform(4, 22)
    stretch = r.uniform(6, 22)
    big = int(n * 1.5)
    rows = np.random.RandomState(r.randint(0, 2 ** 31 - 1))
    height = np.zeros((big, big), np.float32)
    for scale, amount in ((1, 1), (0.5, 0.45), (2.3, 0.9)):
        values = rows.randn(int(big / size / scale) + 3, int(big / size / scale / stretch) + 4).astype(np.float32)
        height += cv2.resize(values, (big, big), interpolation=cv2.INTER_CUBIC) * amount * scale
    # Sharp ridges with round valleys, or the other way around
    height = np.abs(height - blur(height, size * 5)) if r.random() < 0.6 else height
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    bend = size * r.choice([0.3, 0.6, 1.5])
    xx, yy = xx - n / 2 + noise(n, n / 2, r) * bend, yy - n / 2 + noise(n, n / 2, r) * bend
    u, v = xx * np.cos(angle) + yy * np.sin(angle), yy * np.cos(angle) - xx * np.sin(angle)
    height = cv2.remap(height, (u + big / 2).astype(np.float32), (v + big / 2).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return blur(height, 0.7) * size * r.choice([-1, 1]) * r.uniform(0.25, 1.1)


def torn(n, r):
    """Broken or torn clay: rough steps and crumbs."""
    size = r.uniform(12, 60)
    height = sum(noise(n, size / 2 ** i, r) / 1.8 ** i for i in range(4)).astype(np.float32)
    steps = r.uniform(0.6, 1.6)
    level = np.floor(height / steps)
    part = height / steps - level
    height = (level + np.clip(part * r.uniform(2, 7), 0, 1)) * steps * 0.8 + height * 0.35
    return blur(height, r.uniform(0.5, 1.1)) * size * r.uniform(0.12, 0.3)


def holes(height, n, r):
    x, y, gap = r.uniform(0, n), r.uniform(0, n), r.uniform(9, 40)
    size, turn = gap * r.uniform(0.12, 0.35), r.uniform(0, np.pi)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    regular = r.random() < 0.5
    for i in range(r.randint(2, 5)):
        for j in range(r.randint(1, 6)):
            u, v = (i * gap, j * gap) if regular else (r.gauss(0, gap * 3), r.gauss(0, gap * 3))
            a, b = x + u * np.cos(turn) - v * np.sin(turn), y + u * np.sin(turn) + v * np.cos(turn)
            w = size * r.uniform(0.7, 1.3)
            distance = np.hypot((xx - a) * r.uniform(0.7, 1.4), yy - b)
            height = height - w * r.uniform(1.2, 2.5) * np.exp(-(distance / w) ** 4) + w * 0.25 * np.exp(-((distance - w * 1.4) / (w * 0.5)) ** 2)
    return height


def cast_shadow(height, direction, slope, softness):
    """How much of the first light reaches every pixel, going towards it in small steps."""
    n, blocked = height.shape[0], np.full(height.shape, -99, np.float32)
    distance = 1.5
    while distance < 90:
        move = np.float32([[1, 0, -direction[0] * distance], [0, 1, -direction[1] * distance]])
        there = cv2.warpAffine(height, move, (n, n), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        blocked = np.maximum(blocked, (there - height - slope * distance) / (softness * distance ** 0.7 + 0.8))
        distance *= 1.22
    return 1 - np.clip(blocked, 0, 1)


def render(maps, n, r):
    """Returns a picture of sculpted clay as RGB."""
    def clay():
        color = np.array(r.choice(CLAY_COLORS), np.float32) * r.uniform(0.7, 1.2)
        return np.clip(color + np.array([r.gauss(0, 12) for _ in range(3)], np.float32), 4, 255)

    height = noise(n, n / 2, r) * r.uniform(0, 14) + noise(n, n / 6, r) * r.choice([0, 0, r.uniform(0, 3)])
    colors = np.ones((n, n, 3), np.float32) * clay()
    folds = np.zeros((n, n), np.float32)
    base = r.random()
    if base < 0.4:
        dents, folds = finger_dents(n, r)
        height = height + dents * r.uniform(0.3, 1)
    elif base < 0.55:
        height = height + combed(n, r)
    elif base < 0.65:
        height = height + torn(n, r)
    if r.random() < 0.2:  # Another kind of surface in a part of the picture
        part = blur(np.clip(noise(n, n / 3, r) * 4, 0, 1), 2)
        height = height * (1 - part) + (combed(n, r) if r.random() < 0.5 else torn(n, r)) * part
    for _ in range(r.randint(0, 4)):
        kind = r.random()
        if kind < 0.4:
            height = carved(height, n, r)
        elif kind < 0.8:
            height, mask = rolls(height, n, r) if kind < 0.6 else slabs(height, n, r)
            folds = folds * (1 - mask)
            if r.random() < 0.75:
                colors = colors * (1 - mask[..., None]) + clay() * mask[..., None]
        else:
            height = holes(height, n, r)
    if r.random() < 0.75:  # The skin of the clay
        height = height + surface(maps, n, r) * r.uniform(0.05, 0.9)
    height = height.astype(np.float32)

    gx, gy = (np.clip(cv2.Sobel(height, cv2.CV_32F, *d, ksize=3) / 8, -3, 3) for d in ((1, 0), (0, 1)))
    length = 1 / np.sqrt(gx * gx + gy * gy + 1)
    normals = np.dstack([-gx * length, -gy * length, length])
    # Light from everywhere doesn't get into grooves
    hidden = sum(np.clip((blur(height, s) - height) / (s * 0.9), 0, 1) * w for s, w in ((2, 0.3), (6, 0.35), (16, 0.35)))
    light = r.uniform(0.2, 0.5) * (1 - hidden * r.uniform(0.5, 1)) * (0.75 + 0.25 * normals[..., 2])
    light = np.repeat(light[..., None], 3, 2)
    shine, glossy, hardness = np.zeros((n, n), np.float32), r.choice([0, 0, 0, 0, 0.04, 0.1, 0.3]), r.uniform(8, 50)
    for i in range(r.choice([1, 1, 2])):
        turn, rise = r.uniform(0, 2 * np.pi), r.uniform(0.35, 1.1)
        direction = np.array([np.cos(turn) * np.cos(rise), np.sin(turn) * np.cos(rise), np.sin(rise)], np.float32)
        reach = cast_shadow(height, direction[:2] / np.hypot(*direction[:2]), np.tan(rise), r.uniform(0.05, 0.4))
        strength = r.uniform(0.6, 1.1) if i == 0 else r.uniform(0.1, 0.5)
        tint = np.array([1 + r.gauss(0, 0.07) for _ in range(3)], np.float32)
        light = light + (np.clip(normals @ direction, 0, 1) * reach * strength)[..., None] * tint
        half = direction + np.array([0, 0, 1], np.float32)
        shine += glossy * np.clip(normals @ (half / np.linalg.norm(half)), 0, 1) ** hardness * strength * reach
    light = light * np.clip(1 + 0.4 * noise(n, n / 1.5, r) * r.random(), 0.3, 1.6)[..., None]
    image = (colors / 255) ** 2.2 * light * (1 - folds[..., None] * 0.6) + shine[..., None]
    image = np.clip(image, 0, None) * r.uniform(0.7, 1.3)
    image = 1 - np.exp(-image * 1.35)  # Bright parts lose their color slowly, like in a photo
    return (np.clip(image, 0, 1) ** (1 / 2.2) * 255).round().astype(np.uint8)


def save(job):
    data, seeds = job
    cv2.setNumThreads(1)
    maps = height_maps(data)
    for seed in seeds:
        path = f'{data}/sculpted/{seed:05d}.png'
        if not os.path.exists(path):
            image = render(maps, int(SIZE * LARGER), random.Random(seed + 900000))
            image = cv2.resize(image, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
            cv2.imwrite(path, image[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', required=True, help='folder which download.py filled')
    parser.add_argument('--count', type=int, default=5000)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    os.makedirs(f'{args.data}/sculpted', exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(save, [(args.data, range(i, args.count, args.workers * 4)) for i in range(args.workers * 4)]))
    print(len(glob.glob(f'{args.data}/sculpted/*.png')), 'pictures')


if __name__ == '__main__':
    main()
