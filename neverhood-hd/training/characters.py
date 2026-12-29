"""Makes pictures of clay characters which are cut out: thin limbs, hands, faces and buttons, with one strong light.

    python characters.py --data DATA --count 5000 --workers 8

Every character has other proportions, colors and another pose. The picture only shows a part, as large as in the game.
"""
import argparse
import glob
import os
import random
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from scenes import CLAY_COLORS, finger_dents, height_maps, noise, surface
from sculpt import LARGER, SIZE, blur, shade

NOTHING = -1e4


class Clay:
    """A height map to which parts are added. Whatever is nearest to the camera can be seen."""

    def __init__(self, n):
        self.n = n
        self.height = np.full((n, n), NOTHING, np.float32)
        self.colors = np.zeros((n, n, 3), np.float32)
        self.part = np.zeros((n, n), np.int32)
        self.count = 0

    def add(self, box, height, color):
        """Adds a part, with a height for every pixel in the box."""
        nearer = height > self.height[box]
        self.height[box] = np.where(nearer, height, self.height[box])
        self.colors[box][nearer] = color
        self.part[box][nearer] = self.count

    def box(self, x, y, reach):
        y0, y1, x0, x1 = (int(np.clip(c, 0, self.n)) for c in (y - reach, y + reach + 1, x - reach, x + reach + 1))
        if y0 >= y1 or x0 >= x1:
            return None
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        return np.s_[y0:y1, x0:x1], xx - np.float32(x), yy - np.float32(y)

    def limb(self, points, sizes, color, flat=1.0):
        """A roll of clay along points (x, y, z), with a size for each."""
        self.count += 1
        points, sizes = np.array(points, np.float32), np.array(sizes, np.float32)
        lengths = np.maximum(np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1), 1e-3)
        along = np.concatenate([[0], np.cumsum(lengths)])
        for at in np.linspace(0, along[-1], max(2, int(along[-1] / max(sizes.min() * 0.12, 0.7)))):
            x, y, z = (np.interp(at, along, points[:, i]) for i in range(3))
            size = float(np.interp(at, along, sizes))
            found = self.box(x, y, size)
            if found:
                box, dx, dy = found
                inside = size * size - dx * dx - dy * dy
                self.add(box, np.where(inside > 0, z + np.sqrt(np.maximum(inside, 0)) * flat, NOTHING), color)

    def ball(self, x, y, z, a, b, angle, color, flat=1.0):
        self.count += 1
        found = self.box(x, y, max(a, b))
        if found:
            box, dx, dy = found
            u, v = dx * np.cos(angle) + dy * np.sin(angle), dy * np.cos(angle) - dx * np.sin(angle)
            inside = 1 - (u / a) ** 2 - (v / b) ** 2
            self.add(box, np.where(inside > 0, z + np.sqrt(np.maximum(inside, 0)) * min(a, b) * flat, NOTHING), color)

    def cylinder(self, x, y, z, long, wide, angle, tilt, color, r):
        """A flat cut roll. Its upper end faces the camera more or less."""
        self.count += 1
        found = self.box(x, y, long + wide * 1.5)
        if found:
            box, dx, dy = found
            u, v = dx * np.cos(angle) + dy * np.sin(angle), dy * np.cos(angle) - dx * np.sin(angle)
            width = wide * (1 + r.uniform(-0.12, 0.12) * np.clip(u / long, -1, 1))
            across = np.sqrt(np.clip(1 - (v / width) ** 2, 0, 1))
            side = z + across * wide
            worn = r.uniform(0.04, 0.2) * wide
            end = long + wide * tilt * across - u
            side = side - np.where(end < worn, (worn - np.sqrt(np.maximum(worn ** 2 - (worn - end) ** 2, 0))), 0)
            cut = np.clip((u - (long - wide * tilt * across)) / 2, 0, 1) if tilt > 0 else 0
            side = side * (1 - cut) + (z + wide * 0.75) * cut
            self.add(box, np.where((np.abs(v) < width) & (end > 0) & (u > -long), side, NOTHING), color)


def dents(clay, spots, deep):
    """Presses something into the clay at spots (x, y, a, b, angle)."""
    dark = np.zeros((clay.n, clay.n), np.float32)
    for x, y, a, b, angle in spots:
        found = clay.box(x, y, max(a, b) * 1.5)
        if found:
            box, dx, dy = found
            u, v = dx * np.cos(angle) + dy * np.sin(angle), dy * np.cos(angle) - dx * np.sin(angle)
            hole = np.clip((1 - np.hypot(u / a, v / b)) * min(a, b) / 1.5 + 0.5, 0, 1)
            dark[box] = np.maximum(dark[box], hole)
            clay.height[box] = np.where(clay.height[box] > NOTHING / 2, clay.height[box] - hole * min(a, b) * deep, clay.height[box])
    return dark


def hand(clay, x, y, z, size, angle, color, r):
    clay.limb([(x, y, z), (x + np.cos(angle) * size, y + np.sin(angle) * size, z)], [size * 0.75, size * r.uniform(0.75, 1)], color, 0.7)
    spread, curl, count = r.uniform(0.1, 0.45), r.gauss(0, 0.5), r.choice([3, 3, 4, 4, 5])
    thick = size * r.uniform(0.24, 0.36)
    for i in range(count):
        a = angle + (i - (count - 1) / 2) * spread + r.gauss(0, 0.08)
        side = (i - (count - 1) / 2) * thick * 1.5
        px, py = x + np.cos(angle) * size * 1.3 - np.sin(angle) * side, y + np.sin(angle) * size * 1.3 + np.cos(angle) * side
        if i == 0 and r.random() < 0.6:  # The thumb
            px, py, a = x + np.cos(angle - 1) * size * 0.7, y + np.sin(angle - 1) * size * 0.7, angle - r.uniform(0.5, 1.4)
        points, length = [(px, py, z + r.uniform(-0.2, 0.4) * size)], size * r.uniform(0.35, 0.7)
        for _ in range(r.randint(2, 3)):
            points.append((points[-1][0] + np.cos(a) * length, points[-1][1] + np.sin(a) * length, points[-1][2] + r.uniform(-0.2, 0.3) * size))
            a += curl + r.gauss(0, 0.15)
        clay.limb(points, np.linspace(thick, thick * r.uniform(0.7, 1), len(points)), color)


def head(clay, x, y, z, size, angle, color, others, r):
    """angle points to the top of the head."""
    up, side = np.array([np.cos(angle), np.sin(angle)]), np.array([-np.sin(angle), np.cos(angle)])
    long = size * r.uniform(0.9, 2.2)
    x, y = np.array([x, y]) + up * long
    kind = r.random()
    if kind < 0.6:
        clay.cylinder(x, y, z, long, size, angle, r.choice([0, r.uniform(0.05, 0.45)]), color, r)
    else:
        clay.ball(x, y, z, long * 1.1, size, angle, color)
    face = z + size * r.uniform(0.75, 0.95)
    look = r.gauss(0, 0.3) * size
    for _ in range(r.choice([0, 1, 1, 2, 3])):  # Hair, a stem or a hat
        a = angle + r.gauss(0, 0.4)
        points = [(*(np.array([x, y]) + up * long * 0.95 + side * r.gauss(0, 0.25) * size), z + size * r.uniform(0, 0.6))]
        length, bend = size * r.uniform(0.3, 0.6), r.gauss(0, 0.5)
        for _ in range(r.randint(2, 5)):
            points.append((points[-1][0] + np.cos(a) * length, points[-1][1] + np.sin(a) * length, points[-1][2]))
            a += bend
        thick = size * r.uniform(0.12, 0.35)
        clay.limb(points, np.linspace(thick, thick * r.uniform(0.5, 1.4), len(points)), others[0])
    slits, gap = [], size * r.uniform(0.25, 0.45)
    a, b, lean = size * r.uniform(0.15, 0.55), size * r.uniform(0.07, 0.16), r.gauss(0, 0.2)
    height = long * r.uniform(0, 0.55)
    for i, s in enumerate((-1, 1)):
        ex, ey = np.array([x, y]) + side * (s * gap + look) + up * height
        if r.random() < 0.3:  # White eyes, or lids
            clay.ball(ex, ey, face - size * 0.1, b * r.uniform(1.8, 3.2), b * r.uniform(1.8, 3), angle, r.choice([(235, 230, 215), color]))
            slits.append((ex, ey, b * 0.8, b * 0.5, angle))
        else:
            slits.append((ex, ey, a, b, angle + lean * s))
            if r.random() < 0.4:
                over = np.array([ex, ey]) + up * a * r.uniform(0.2, 0.9)
                clay.ball(over[0], over[1], face - b * 0.5, b * r.uniform(1.2, 2), b * r.uniform(1.5, 2.4), angle + r.gauss(0, 0.2), color)
                slits[-1] = (*(np.array([ex, ey]) - up * a * 0.35), a * 0.6, b, angle + lean * s)
    if r.random() < 0.7:  # Lips
        mx, my = np.array([x, y]) - up * long * r.uniform(0.6, 1) + side * look * 0.6
        wide, thick = size * r.uniform(0.3, 1.1), size * r.uniform(0.12, 0.26)
        for s in (-0.8, 0.8):
            ends = [np.array([mx, my]) + side * wide * t + up * thick * s * (1 - 0.5 * t * t) for t in (-1, -0.5, 0, 0.5, 1)]
            clay.limb([(*e, face - size * 0.1) for e in ends], np.array([0.6, 0.9, 1, 0.9, 0.6]) * thick, others[1])
    return slits


def character(n, r):
    """Returns the clay with a part of one character, and its holes."""
    def color():
        found = np.array(r.choice(CLAY_COLORS), np.float32) * r.uniform(0.7, 1.2)
        return np.clip(found + np.array([r.gauss(0, 12) for _ in range(3)], np.float32), 4, 255)

    clay, skin, shirt = Clay(n), color(), color()
    others = [color() for _ in range(3)]
    s = LARGER * r.uniform(0.75, 1.5)  # 1 is about as large as in the game
    limb = 26 * s * r.uniform(0.8, 1.3)
    chest, waist, torso = r.uniform(65, 105) * s, r.uniform(35, 75) * s, r.uniform(110, 230) * s
    lean = r.gauss(0, 0.25)
    down = np.array([np.sin(lean), np.cos(lean)])
    across = np.array([down[1], -down[0]])
    # The camera looks at some part of it
    hip = down * torso
    joints, limbs = [(0, 0), tuple(hip), tuple(-down * 70 * s)], []
    for shoulder in (-1, 1):
        start = across * shoulder * chest * 0.85
        a = np.pi / 2 - shoulder * r.uniform(-0.3, 1.8)
        points = [start]
        for _ in range(2):
            points.append(points[-1] + np.array([np.cos(a), np.sin(a)]) * r.uniform(80, 130) * s)
            a += r.gauss(0, 1.1)
        joints += [tuple(p) for p in points[1:]] * 2
        limbs.append((points, a, r.uniform(-0.6, 1.5) * chest, True))
        start = hip + across * shoulder * waist * 0.55
        a = np.pi / 2 + r.gauss(0, 0.35)
        points = [start]
        for _ in range(2):
            points.append(points[-1] + np.array([np.cos(a), np.sin(a)]) * r.uniform(80, 130) * s)
            a += r.gauss(0, 0.35)
        joints += [tuple(p) for p in points[1:]]
        limbs.append((points, r.choice([0, np.pi]) + r.gauss(0, 0.3), r.uniform(-0.3, 0.3) * chest, False))
    joints += [tuple(-down * r.uniform(90, 190) * s)] * 7
    focus = np.array(r.choice(joints)) + np.array([r.gauss(0, 30), r.gauss(0, 30)]) * s
    move = np.array([n / 2, n / 2]) - focus

    middle = [move + hip * t for t in (0, 0.3, 0.7, 1)]
    clay.limb([(*p, -chest * 0.5) for p in middle], [chest * 0.8, chest, (chest + waist) / 2, waist], shirt, 0.8)
    if r.random() < 0.6:  # A belt
        clay.limb([(*(move + hip * 0.97 + across * waist * t), -chest * 0.5 + waist * 0.75 * np.sqrt(1 - 0.8 * t * t)) for t in (-1, -0.5, 0, 0.5, 1)],
                  [r.uniform(8, 18) * s] * 5, others[2])
    if r.random() < 0.6:  # Buttons
        size, row = r.uniform(10, 22) * s, r.random() < 0.5
        for i in range(r.randint(1, 5)):
            at = move + (across * (i - 1.5) * size * 3 + down * chest * 0.1 if row else hip * (0.1 + 0.2 * i))
            clay.ball(at[0], at[1], chest * 0.25, size * r.uniform(0.8, 1.2), size, 0, skin if r.random() < 0.7 else others[1])
    for points, a, z, arm in limbs:
        points = [move + p for p in points]
        ends = [r.uniform(0.9, 1.25), r.uniform(0.7, 1), r.uniform(0.75, 1.05)]
        clay.limb([(*p, z * t) for p, t in zip(points, (0.3, 1, 1))], np.array(ends) * limb, skin)
        if r.random() < 0.3:  # A sleeve
            clay.limb([(*points[0], z * 0.3), (*(points[0] * 0.6 + points[1] * 0.4), z * 0.6)], np.array([1.35, 1.2]) * limb, shirt)
        if arm:
            hand(clay, *points[-1], z, limb * r.uniform(0.85, 1.2), a, skin, r)
        else:
            toes = points[-1] + np.array([np.cos(a), np.sin(a) * 0.4]) * limb * r.uniform(1.5, 3)
            clay.limb([(*points[-1], z), (*toes, z)], [limb * 0.95, limb * r.uniform(0.6, 1)], skin if r.random() < 0.7 else others[0])
    turn = -np.pi / 2 - lean + r.gauss(0, 0.4)
    neck = move - down * chest * 0.6
    top = neck + np.array([np.cos(turn), np.sin(turn)]) * r.uniform(30, 90) * s
    clay.limb([(*neck, -chest * 0.3), (*top, 0)], [limb * 0.9, limb * 0.8], r.choice([skin, skin, others[0]]))
    slits = head(clay, *top, 0, r.uniform(28, 48) * s, turn + r.gauss(0, 0.3), skin, others, r)
    holes = dents(clay, slits, r.uniform(0.8, 2))
    if r.random() < 0.4:  # A crease or a mouth in the shirt
        at = move + hip * r.uniform(0.2, 0.7)
        holes = np.maximum(holes, dents(clay, [(at[0], at[1], r.uniform(12, 50) * s, r.uniform(3, 7) * s, r.gauss(0, 0.4))], 1.5))
    return clay, holes


def render(maps, n, r):
    """Returns RGB and how much of every pixel is covered."""
    while True:
        clay, holes = character(n, r)
        solid = clay.height > NOTHING / 2
        if solid.mean() > 0.2:
            break
    # Parts of the same clay are pressed together, others touch
    lowest = clay.height[solid].min()
    # Without changing the edges between parts which are far apart, that would leave grooves around them
    smooth, step = r.choice([(2.5, 4), (3.5, 10), (5, 20)])
    height = np.where(solid, clay.height, lowest - 200).astype(np.float32)
    for _ in range(2):
        height = cv2.bilateralFilter(height, 15, step, smooth)
    pressed, folds = finger_dents(n, r)
    strength = r.choice([0, r.uniform(0.05, 0.3), r.uniform(0.15, 0.5)])
    height = height + (pressed - pressed.mean()) * strength + noise(n, r.uniform(15, 45), r) * r.uniform(0, 5) + noise(n, r.uniform(5, 12), r) * r.uniform(0, 0.8)
    if r.random() < 0.6:
        height = height + surface(maps, n, r) * r.uniform(0.05, 0.4)
    height = np.where(solid, height, lowest - 60).astype(np.float32)
    # What's behind the outline doesn't matter, but it must not change the light at the outline
    near = blur(np.where(solid, height, 0), 1.5) / np.maximum(blur(solid, 1.5), 1e-3)
    height = np.where(solid, height, np.where(blur(solid, 1.5) > 0.02, near - 4, height)).astype(np.float32)
    colors = clay.colors * (1 - holes[..., None] * r.uniform(0.6, 0.95))
    image = shade(height, colors, folds * strength, r, dark=r.random() < 0.8)
    return image, solid.astype(np.float32)


def picture(maps, seed):
    r = random.Random(seed + 1300000)
    n = int(SIZE * LARGER)
    image, mask = render(maps, n, r)
    mask = mask[..., None]
    small = cv2.resize(image * mask, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    cover = cv2.resize(mask, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    image = small / np.maximum(cover, 0.02)[..., None]
    return np.clip(image, 0, 255).round().astype(np.uint8), (cover * 255).round().astype(np.uint8)


def save(job):
    data, seeds = job
    cv2.setNumThreads(1)
    maps = height_maps(data)
    for seed in seeds:
        path = f'{data}/characters/{seed:05d}.png'
        if not os.path.exists(path):
            image, mask = picture(maps, seed)
            cv2.imwrite(path, np.dstack([image[..., ::-1], mask]), [cv2.IMWRITE_PNG_COMPRESSION, 1])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', required=True, help='folder which download.py filled')
    parser.add_argument('--count', type=int, default=5000)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    os.makedirs(f'{args.data}/characters', exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(save, [(args.data, range(i, args.count, args.workers * 4)) for i in range(args.workers * 4)]))
    print(len(glob.glob(f'{args.data}/characters/*.png')), 'pictures')


if __name__ == '__main__':
    main()
