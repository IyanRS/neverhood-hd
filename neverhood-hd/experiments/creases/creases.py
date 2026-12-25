"""Creases for clay that is too smooth: where the original is calm, nothing is left of the marks that the artists' hands
made, and enlarged it looks like plastic. The creases here are made up. They don't change shapes or colors, and they fade
out near edges and where the clay already has detail. A small model says how they catch the light in every place.
"""
import cv2
import numpy as np

SHEETS = 4  # Every object gets its creases from another sheet
SIZE = 2688  # A room with its border fits
STEEPNESS = 0.15
CALM = 0.1  # Higher leaves less smooth clay between the creases


def noise(random, size, shape=(SIZE, SIZE)):
    """Soft random hills, about as wide as size, with a spread of 1."""
    height, width = int(shape[0] / size) + 4, int(shape[1] / size) + 4
    hills = random.randn(height, width).astype(np.float32)
    hills = cv2.resize(hills, (int(width * size), int(height * size)), interpolation=cv2.INTER_CUBIC)
    hills = hills[int(size):int(size) + shape[0], int(size):int(size) + shape[1]]
    return hills / hills.std()


def steepness(height):
    return np.hypot(cv2.Sobel(height, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(height, cv2.CV_32F, 0, 1) / 8)


def layer(random, size, angle, busy, x, y):
    """A thin layer of clay with a torn edge, which is crisp in some places and pressed flat in others."""
    x = x + noise(random, size * 1.2) * size * 0.35 + noise(random, size * 0.3) * size * 0.07
    y = y + noise(random, size * 1.2) * size * 0.35 + noise(random, size * 0.3) * size * 0.07
    along, across = (x * np.cos(angle) + y * np.sin(angle)) / 1.9, y * np.cos(angle) - x * np.sin(angle)
    along, across = along - along.min(), across - across.min()
    large = noise(random, size, (int(across.max()) + 2, int(along.max()) + 2))
    hills = cv2.remap(large, along.astype(np.float32), across.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    distance = (hills - random.uniform(-0.7, 0.7)) / np.maximum(steepness(hills), 0.35 / size)
    edge = np.where(distance > 0, np.exp(-np.maximum(distance, 0) / (size * 0.35)), np.exp(-(distance / 0.9) ** 2))
    return edge * np.clip(noise(random, size * 0.55) * 0.8 + (busy - 0.6) * 1.2, 0, 1.3) * size ** 0.5 * 0.3


def flakes(random, count, size, messy, flow, busy, x, y):
    """Small flaps of clay, one on top of the other. They mostly follow the hand."""
    height = np.zeros((SIZE, SIZE), np.float32)
    for _ in range(count):
        cx, cy = random.randint(SIZE), random.randint(SIZE)
        if random.rand() > busy[cy, cx]:
            continue
        long = size * np.exp(random.randn() * 0.45)
        wide = long * random.uniform(0.25, 0.7)
        angle, bend = flow[cy, cx] + random.randn() * messy, random.randn() * 0.45 / long
        reach = int(long * 1.7 + wide * 2.5)
        part = np.s_[max(0, cy - reach):cy + reach, max(0, cx - reach):cx + reach]
        dx, dy = x[part] - cx, y[part] - cy
        along, across = dx * np.cos(angle) + dy * np.sin(angle), dy * np.cos(angle) - dx * np.sin(angle)
        wobble = random.uniform(0.06, 0.16) * wide * np.sin(along / long * random.uniform(3, 7) + random.uniform(0, 6))
        across = across - bend * along ** 2 - wobble
        # One side is a crisp step, the other one goes down slowly
        crisp = random.uniform(0.7, 1.3)
        flap = np.where(across > 0, np.exp(-(np.maximum(across, 0) / wide) ** 1.3), np.exp(-(across / crisp) ** 2))
        flap = flap * np.clip(1.25 - (np.abs(along) / long) ** 2.2, 0, 1)
        flap = flap * np.clip((reach - np.hypot(dx, dy)) / (reach * 0.25), 0, 1)
        thick = flap * random.uniform(0.5, 1.2) * size ** 0.55 * 0.32
        if random.rand() < 0.8:
            height[part] = height[part] * (1 - 0.5 * np.clip(flap * 2, 0, 1)) + thick
        else:
            height[part] -= thick * 0.6
    return height


def sheet(number):
    """Returns the height of a large piece of clay, without what's so wide that the original would show it."""
    random = np.random.RandomState(10 + number)
    y, x = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    flow = noise(random, 520) * 0.8 + 0.5
    busy = np.clip(CALM + 0.42 * noise(random, 230) + 0.2 * noise(random, 80), 0.04, 1)
    height = noise(random, 42) * 0.35
    for size, count in ((120, 2), (60, 3), (32, 3)):
        for _ in range(count):
            height += layer(random, size, random.uniform(-0.5, 0.5) + flow.mean(), busy, x, y)
    for size, messy, count in ((44, 0.5, 65), (24, 0.7, 490), (12, 0.9, 1310)):
        height += 0.7 * flakes(random, count, size, messy, flow, busy, x, y)
    height = cv2.GaussianBlur(height, (0, 0), 0.7)
    height -= cv2.GaussianBlur(height, (0, 0), 15)
    return height / steepness(height).std() * STEEPNESS


def fit(sheets, picture, original, solid=None, seed=0):
    """Returns the creases for an enlarged picture. Its original is needed to tell the objects apart. solid is the part
    that belongs to a piece which lies on the room."""
    height, width = picture.shape[:2]
    calm = cv2.bilateralFilter(cv2.GaussianBlur(original, (0, 0), 1.5), 9, 30, 6)
    colors = cv2.cvtColor(calm, cv2.COLOR_BGR2LAB).astype(np.float32) * np.float32([0.25, 1.5, 1.5])
    cv2.setRNGSeed(1)
    count = min(SHEETS, len(np.unique(colors.reshape(-1, 3), axis=0)))
    labels = cv2.kmeans(colors.reshape(-1, 3), count, None, (3, 20, 0.5), 3, cv2.KMEANS_PP_CENTERS)[1]
    labels = cv2.medianBlur(labels.reshape(original.shape[:2]).astype(np.uint8), 9)
    creases = np.zeros((height, width), np.float32)
    random = np.random.RandomState(seed)
    for number in range(count):
        top, left = random.randint(SIZE - height + 1), random.randint(SIZE - width + 1)
        area = (labels == number) if solid is None else (labels == number) & solid
        # The border of the picture is not an edge
        distance = cv2.distanceTransform(np.pad(area, 1, 'edge').astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
        distance = cv2.resize(distance, (width, height), interpolation=cv2.INTER_LINEAR)
        creases += sheets[(number + seed) % SHEETS][top:top + height, left:left + width] * np.clip(distance / 3.5, 0, 1)
    gray = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY).astype(np.float32)
    detail = np.sqrt(cv2.GaussianBlur((gray - cv2.GaussianBlur(gray, (0, 0), 8)) ** 2, (0, 0), 14))
    detail /= cv2.GaussianBlur(gray, (0, 0), 14) + 12
    return creases * np.clip(1.25 - detail / 0.09, 0.12, 1)


def light(picture, creases, lights, gain):
    """Adds the creases to a picture. lights are the three pictures of the model: what a slope to the right, a slope
    downwards and a height do to every color."""
    around = np.pad(creases, 1, 'edge')
    slopes = [(around[1:-1, 2:] - around[1:-1, :-2]) * 2.5, (around[2:, 1:-1] - around[:-2, 1:-1]) * 2.5, creases]
    change = sum((l.astype(np.float32) / 255 - 0.5) * s[..., None] for l, s in zip(lights, slopes))
    return picture + change * 255 / gain
