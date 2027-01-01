"""Makes pictures of corners, edges, openings and objects in rooms made of clay, in real 3D.

    python room_scenes.py --data DATA --count 3000 --workers 8

Every ray goes through a room made of simple shapes with uneven surfaces. The light, the soft shadows and the dark corners
come from the shapes. The picture shows a small part of the room, as large as in the game.
"""
import argparse
import glob
import os
import random
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from scenes import CLAY_COLORS, height_maps, noise
from sculpt import LARGER, SIZE, blur, fine_part, skin

F = np.float32
BLOCK = 12000


def smooth_min(a, b, k):
    if k <= 0:
        return np.minimum(a, b)
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - h * h * k * F(0.25)


def box(a, b, c, size, rounding):
    """The distance to a box with rounded edges."""
    q = [np.abs(v) - F(s - rounding) for v, s in zip((a, b, c), size)]
    outside = np.sqrt(sum(np.maximum(v, 0) ** 2 for v in q))
    return outside + np.minimum(np.maximum(np.maximum(q[0], q[1]), q[2]), 0) - F(rounding)


class Room:
    def __init__(self, r):
        self.r = r
        self.half = np.array([r.uniform(2, 5), r.uniform(1.4, 2.6), r.uniform(2, 5)], F)
        self.inside = r.random() < 0.85  # Otherwise things in the dark, like the places outdoors
        self.openings, self.things, self.colors = [], [], [self.color()]
        self.targets = []  # What the camera may look at
        for _ in range(r.randint(1, 3)):
            self.opening()
        for _ in range(r.randint(1, 5) if self.inside else r.randint(4, 8)):
            self.thing()
        if self.inside:
            h = self.half
            for _ in range(22):  # Edges and corners of the room
                spot = np.array([r.choice([-1, 1]) * v for v in h], F)
                if r.random() < 0.7:
                    axis = r.randrange(3)
                    spot[axis] *= r.uniform(-0.9, 0.9)
                self.targets.append(spot)

    def color(self):
        r = self.r
        found = np.array(r.choice(CLAY_COLORS), F) * r.uniform(0.7, 1.2) + np.array([r.gauss(0, 12) for _ in range(3)], F)
        return np.clip(found, 4, 255)

    def place(self):
        """A spot on one of the walls: (axis, side, position along the two others)."""
        r = self.r
        axis = r.choice([0, 0, 2, 2, 2, 1])
        others = [i for i in range(3) if i != axis]
        return axis, r.choice([-1, 1]), others, [self.half[i] * r.uniform(-0.75, 0.75) for i in others]

    def spot(self, wall, a, b, depth):
        axis, side, others, _ = wall
        point = np.zeros(3, F)
        point[axis], point[others[0]], point[others[1]] = side * (self.half[axis] - depth), a, b
        return point

    def opening(self):
        """A window, a door or a niche, with a frame around it or not."""
        r, wall = self.r, self.place()
        a, b = wall[3]
        size = [r.uniform(0.15, 0.7), r.uniform(0.15, 0.9)]
        deep, lean = r.choice([r.uniform(0.05, 0.4), 3]), r.gauss(0, 0.08)
        self.openings.append((wall, size, deep, lean, r.uniform(0, 0.06), self.add_color() if r.random() < 0.7 else 0))
        if r.random() < 0.6:
            wide = r.uniform(0.05, 0.22)
            self.things.append(('frame', wall, (size[0] + wide, size[1] + wide, r.uniform(0.03, 0.15)), lean, r.uniform(0.01, 0.05),
                                self.add_color() if r.random() < 0.8 else 0, size))
        else:
            wide = 0
        for _ in range(4):
            x, y = r.choice([-1, 1]) * (size[0] + wide * r.choice([0, 1])), r.uniform(-1, 1) * size[1]
            if r.random() < 0.5:
                x, y = r.uniform(-1, 1) * size[0], r.choice([-1, 1]) * (size[1] + wide * r.choice([0, 1]))
            self.targets.append(self.spot(wall, a + x, b + y, 0))

    def thing(self):
        """A shelf, a step, a button, a roll or a ball on a wall."""
        r, wall = self.r, self.place()
        kind = r.choice(['box', 'box', 'box', 'button', 'roll', 'ball'])
        if kind == 'box':
            size = (r.uniform(0.08, 0.9), r.uniform(0.05, 0.5), r.uniform(0.05, 0.7))
        elif kind == 'roll':
            size = (r.uniform(0.03, 0.12), r.uniform(0.2, 1.5), 0)
        else:
            size = (r.uniform(0.05, 0.3), 0, r.uniform(0.03, 0.2))
        self.things.append((kind, wall, size, r.gauss(0, 0.25), r.uniform(0.005, 0.07), self.add_color() if r.random() < 0.75 else 0, None))
        x, y = (r.choice([-1, 1]) * s * r.uniform(0.5, 1) for s in ((size[0], size[1]) if size[1] else (size[0], size[0])))
        self.targets += [self.spot(wall, wall[3][0] + x, wall[3][1] + y, r.uniform(0, 1) * max(size[2], 0.05))] * 2

    def add_color(self):
        self.colors.append(self.color())
        return len(self.colors) - 1

    def local(self, p, wall, lean):
        axis, side, others, (x, y) = wall
        depth = F(self.half[axis]) - side * p[axis]
        a, b = p[others[0]] - F(x), p[others[1]] - F(y)
        c, s = F(np.cos(lean)), F(np.sin(lean))
        return a * c - b * s, a * s + b * c, depth

    def lumps(self, p):
        """Nothing is straight: large and small bumps in all directions."""
        total = 0
        for turn, shift, size in self.waves:
            q = [turn[i][0] * p[0] + turn[i][1] * p[1] + turn[i][2] * p[2] + shift[i] for i in range(3)]
            total = total + np.sin(q[0] + F(0.9) * np.sin(q[1])) * np.sin(q[1] * F(0.83) + np.sin(q[2])) * size
        return total

    def bend(self, pixel):
        """Prepares the bumps, pixel is the size of one in the room."""
        r = self.r
        self.waves = []
        for length, size in ((r.uniform(120, 400), r.uniform(2, 16)), (r.uniform(50, 120), r.uniform(0.3, 3.5)), (r.uniform(28, 50), r.choice([0, 0, r.uniform(0, 0.8)]))):
            turn = np.linalg.qr(np.random.RandomState(r.randint(0, 2 ** 31 - 1)).randn(3, 3))[0] * 2 * np.pi / (length * pixel)
            self.waves.append((turn.astype(F), np.array([r.uniform(0, 7) for _ in range(3)], F), F(size * pixel)))
        self.highest = sum(size for _, _, size in self.waves)
        self.rounding = r.choice([0, r.uniform(0, 10), r.uniform(5, 40)]) * pixel

    def distance(self, p, want_color=False):
        """How far every point is from the clay, and the number of the color there."""
        if p[0].size > BLOCK:  # Small blocks stay in the fast memory of the processor
            parts = [self.distance([v[i:i + BLOCK] for v in p], want_color) for i in range(0, p[0].size, BLOCK)]
            return tuple(map(np.concatenate, zip(*parts))) if want_color else np.concatenate(parts)
        if self.inside:
            gaps = [F(self.half[i]) - np.abs(p[i]) for i in range(3)]
            nearest = smooth_min(smooth_min(gaps[0], gaps[2], self.rounding), gaps[1], self.rounding)
            which = np.zeros(p[0].shape, np.int16) if want_color else None
            for wall, size, deep, lean, rounding, color in self.openings:
                a, b, depth = self.local(p, wall, lean)
                hole = -box(a, b, depth, (size[0], size[1], deep), rounding)
                if want_color:
                    which = np.where((hole > nearest) & (depth < -0.7 * deep), color, which)
                nearest = np.maximum(nearest, hole)
        else:
            nearest, which = np.full(p[0].shape, 1e3, F), np.zeros(p[0].shape, np.int16) if want_color else None
        for kind, wall, size, lean, rounding, color, hole in self.things:
            a, b, depth = self.local(p, wall, lean)
            if kind in ('box', 'frame'):
                found = box(a, b, depth, size, min(rounding, min(size) * 0.9))
                if hole:
                    found = np.maximum(found, -box(a, b, depth, (hole[0], hole[1], 9), 0))
            elif kind == 'button':
                q, v = np.hypot(a, b) - F(size[0]), np.abs(depth) - F(size[2])
                found = np.hypot(np.maximum(q, 0), np.maximum(v, 0)) + np.minimum(np.maximum(q, v), 0) - F(rounding * 0.3)
            elif kind == 'roll':
                found = np.sqrt(a * a + (b - np.clip(b, -size[1], size[1])) ** 2 + (depth - F(size[0] * 0.6)) ** 2) - F(size[0])
            else:
                found = np.sqrt(a * a + b * b + (depth - F(size[2])) ** 2) - F(size[0])
            if want_color:
                which = np.where(found < nearest, color, which)
            nearest = np.minimum(nearest, found)
        close = np.flatnonzero(nearest < self.highest * 5)  # The bumps don't matter from far away
        if len(close) > 0.7 * len(nearest):
            nearest = nearest + self.lumps(p)
        elif len(close):
            nearest[close] += self.lumps([v[close] for v in p])
        return (nearest, which) if want_color else nearest


def march(room, start, direction, pixel, furthest, steps):
    """Goes along every ray until it hits something. Returns how far, and what it hit."""
    count = direction[0].size
    far, hit, active = np.full(count, pixel * 20, F), np.zeros(count, bool), np.arange(count)
    for _ in range(steps):
        p = [start[i] + direction[i][active] * far[active] for i in range(3)]
        d = room.distance(p)
        near = d < pixel * F(0.4)
        hit[active[near]] = True
        far[active] += np.where(near, 0, d * F(0.75))
        active = active[~near & (far[active] < furthest)]
        if not len(active):
            break
    hit[active] = True  # Along an edge, close enough
    return far, hit & (far < furthest)


def render(maps, n, r):
    """Returns a picture of a part of a room as RGB, and the skin of the clay as it's seen there."""
    while True:
        room = Room(r)
        target = np.array(r.choice(room.targets), F)
        eye = np.array([v * r.uniform(-0.6, 0.6) for v in room.half], F)
        ahead = target - eye
        away = float(np.linalg.norm(ahead))
        if away < 1:
            continue
        ahead /= away
        view = np.radians(r.uniform(9, 32))
        pixel = 2 * away * np.tan(view / 2) / n
        room.bend(pixel)
        side = np.cross([0, 1, 0], ahead)
        side /= np.linalg.norm(side)
        up, roll = np.cross(ahead, side), r.gauss(0, 0.06)
        side, up = side * np.cos(roll) + up * np.sin(roll), up * np.cos(roll) - side * np.sin(roll)
        yy, xx = np.mgrid[0:n, 0:n].astype(F)
        xx, yy = ((xx - n * r.uniform(0.25, 0.75)) * pixel / away).ravel(), ((yy - n * r.uniform(0.25, 0.75)) * pixel / away).ravel()
        direction = [ahead[i] + side[i] * xx - up[i] * yy for i in range(3)]
        length = np.sqrt(sum(v * v for v in direction))
        direction = [(v / length).astype(F) for v in direction]
        # A quick look first, to leave out boring or blocked views
        few = np.arange(0, n * n, 157)
        far, hit = march(room, eye, [v[few] for v in direction], pixel * 3, 25, 50)
        if hit.mean() > 0.35 and np.percentile(far[hit], 5) > 0.35 * away:
            break
    far, hit = march(room, eye, direction, pixel, 25, 90)
    p = [eye[i] + direction[i] * far for i in range(3)]
    _, which = room.distance(p, True)
    e = F(pixel * 1.2)
    normal = [np.zeros(n * n, F) for _ in range(3)]
    for k in ((1, -1, -1), (-1, -1, 1), (-1, 1, -1), (1, 1, 1)):
        d = room.distance([p[i] + e * k[i] for i in range(3)])
        for i in range(3):
            normal[i] += k[i] * d
    length = np.sqrt(sum(v * v for v in normal)) + F(1e-9)
    normal = [v / length for v in normal]
    flat = list(normal)

    # The skin of the clay, from the side which the surface faces most
    texture = blur(skin(maps, 1024, r), 0.5) * r.uniform(0.35, 1.05)
    slopes = [cv2.Sobel(texture, cv2.CV_32F, *d, ksize=3) / 8 for d in ((1, 0), (0, 1))]
    deeper = np.clip((blur(texture, 5) - texture) / 4, 0, 1)
    main, cavity = np.argmax(np.abs(np.stack(normal)), 0), np.zeros(n * n, F)
    seen = np.zeros(n * n, F)
    size = pixel * r.uniform(0.75, 1.3)
    for axis in range(3):
        found = np.flatnonzero(main == axis)
        if not len(found):
            continue
        a, b = [i for i in range(3) if i != axis]
        u, v = p[a][found] / size + axis * 311 + which[found] * 173, p[b][found] / size + axis * 177 + which[found] * 97
        u, v = np.abs((u + 1e4 * 1023) % 2046 - 1023).astype(F), np.abs((v + 1e4 * 1023) % 2046 - 1023).astype(F)
        look = lambda image: np.concatenate([cv2.remap(image, x[None], y[None], cv2.INTER_LINEAR)[0] for x, y in zip(np.array_split(u, 40), np.array_split(v, 40)) if len(x)])  # noqa: E731
        normal[a][found] -= look(slopes[0])
        normal[b][found] -= look(slopes[1])
        cavity[found], seen[found] = look(deeper), look(texture) * size / pixel
    length = np.sqrt(sum(v * v for v in normal)) + F(1e-9)
    normal = [v / length for v in normal]

    # Corners get less light from around them
    hidden = np.zeros(n * n, F)
    for step, weight in ((4, 0.2), (12, 0.25), (35, 0.3), (100, 0.25)):
        d = room.distance([p[i] + flat[i] * F(step * pixel) for i in range(3)])
        hidden += np.clip(1 - d / (step * pixel), 0, 1) * weight
    hidden = np.clip(hidden + cavity * 0.4, 0, 1)
    light = r.uniform(0.08, 0.4) * (1 - hidden * r.uniform(0.6, 1)) * (0.8 + 0.2 * normal[1])
    light = np.repeat(light[:, None], 3, 1).astype(F)
    shine, glossy, hardness = np.zeros(n * n, F), r.choice([0, 0, 0, 0.04, 0.12]), r.uniform(8, 40)
    for i in range(r.choice([1, 1, 2])):
        for _ in range(20):  # Not from behind the surface
            lamp = np.array([v * r.uniform(-0.85, 0.85) for v in room.half], F)
            middle = np.array([v[hit].mean() for v in p])
            facing = np.array([v[hit].mean() for v in flat])
            if (lamp - middle) @ facing > 0.25 * np.linalg.norm(lamp - middle) * np.linalg.norm(facing):
                break
        way = [lamp[k] - p[k] for k in range(3)]
        away_from = np.sqrt(sum(v * v for v in way))
        way = [v / away_from for v in way]
        reach, at, soft = np.ones(n * n, F), F(pixel * 5), r.uniform(4, 40)
        for _ in range(22):
            d = room.distance([p[k] + flat[k] * F(pixel * 3) + way[k] * at for k in range(3)])
            reach = np.where(at < away_from * 0.95, np.minimum(reach, np.clip(soft * d / at + 0.15, 0, 1)), reach)
            at *= F(1.32)
        strength = r.uniform(0.7, 1.3) if i == 0 else r.uniform(0.08, 0.4)
        near = np.clip((away / away_from) ** r.choice([0, 1, 2]), 0, 3)
        if i == 0 and r.random() < 0.45:  # The light falls through something and leaves a part in the dark
            shape = noise(n, n / r.uniform(0.8, 2.5), r) * r.uniform(1.5, 12) + r.uniform(0, 1.5)
            near = near * (r.uniform(0.02, 0.3) + np.clip(blur(np.clip(shape, 0, 1), r.uniform(2, 25)), 0, 1)).ravel()
        tint = np.array([1 + r.gauss(0, 0.08) for _ in range(3)], F)
        light += (np.clip(sum(a * b for a, b in zip(normal, way)), 0, 1) * reach * strength * near)[:, None] * tint
        half = [way[k] - direction[k] for k in range(3)]
        length = np.sqrt(sum(v * v for v in half))
        shine += glossy * np.clip(sum(a * b for a, b in zip(normal, half)) / length, 0, 1) ** hardness * reach * strength
    image = (np.array(room.colors, F)[which] / 255) ** F(2.2) * light * (1 - cavity[:, None] * 0.4) + shine[:, None]
    image = 1 - np.exp(-image * hit[:, None] * r.uniform(0.9, 1.9))
    return (np.clip(image, 0, 1).reshape(n, n, 3) ** (1 / 2.2) * 255).round().astype(np.uint8), (seen * hit).reshape(n, n)


def save(job):
    data, seeds = job
    cv2.setNumThreads(1)
    maps = height_maps(data)
    for seed in seeds:
        path = f'{data}/rooms/{seed:05d}.png'
        if not os.path.exists(path):
            image, texture = render(maps, int(SIZE * LARGER), random.Random(seed + 1700000))
            image = cv2.resize(image, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
            cv2.imwrite(path, np.dstack([image[..., ::-1], fine_part(texture, SIZE)]), [cv2.IMWRITE_PNG_COMPRESSION, 1])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', required=True, help='folder which download.py filled')
    parser.add_argument('--count', type=int, default=3000)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    os.makedirs(f'{args.data}/rooms', exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(save, [(args.data, range(i, args.count, args.workers * 4)) for i in range(args.workers * 4)]))
    print(len(glob.glob(f'{args.data}/rooms/*.png')), 'pictures')


if __name__ == '__main__':
    main()
