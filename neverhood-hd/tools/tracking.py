"""Finds where each pixel of a video frame went in the frames around it.

Neighboring frames are compared directly. Frames further apart start from the steps between them and only need a small
correction. Every result comes with a mask of the pixels which can be trusted.
"""
import cv2
import numpy as np

SAME_PLACE = 0.5      # pixels between a pixel and where the way there and back ends
SAME_LOOK = 9         # difference in brightness, of 255
CAMERA = 1.0          # pixels a point may be away from where the camera movement puts it


def gray(image, blur):
    return cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (0, 0), blur)


def sample(image, x, y):
    return cv2.remap(image, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


class Tracker:
    """Movement between the frames of one scene, without cuts"""

    def __init__(self, frames):
        self.frames = frames
        self.h, self.w = frames[0].shape[:2]
        self.yy, self.xx = np.mgrid[0:self.h, 0:self.w].astype(np.float32)
        self.plain = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.quick = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.quick.setVariationalRefinementIterations(3)
        self.quick.setGradientDescentIterations(16)
        self.sift = cv2.SIFT_create(700, contrastThreshold=0.012, edgeThreshold=20)
        self.contrast = cv2.createCLAHE(3, (4, 3))
        self.sharp = {}
        self.soft = {}
        self.points = {}
        self.steps = {}

    def forget(self, before):
        """Drops everything about the frames before this one"""
        for cache in self.sharp, self.soft, self.points:
            for k in [k for k in cache if k < before]:
                del cache[k]
        for k in [k for k in self.steps if min(k) < before]:
            del self.steps[k]

    def image(self, k):
        if k not in self.sharp:
            self.sharp[k] = gray(self.frames[k], 1)
            self.soft[k] = gray(self.frames[k], 1.5).astype(np.float32)
        return self.sharp[k]

    def features(self, k):
        if k not in self.points:
            points, descriptors = self.sift.detectAndCompute(self.contrast.apply(gray(self.frames[k], 0.7)), None)
            self.points[k] = np.float32([p.pt for p in points]).reshape(-1, 2), descriptors
        return self.points[k]

    def camera_from_points(self, a, b):
        """A homography between two frames from distinct points, or None"""
        (p, d), (q, e) = self.features(a), self.features(b)
        if d is None or e is None or len(p) < 12 or len(q) < 12:
            return None
        pairs = [m for m in cv2.BFMatcher().knnMatch(d, e, k=2) if len(m) == 2]
        good = [m[0] for m in pairs if m[0].distance < 0.8 * m[1].distance]
        if len(good) < 10:
            return None
        h, used = cv2.findHomography(p[[m.queryIdx for m in good]], q[[m.trainIdx for m in good]], cv2.RANSAC, 4.0, maxIters=1000)
        if h is None or used.sum() < 9 or not 0.15 < np.linalg.det(h[:2, :2]) < 6 or np.abs(h[2, :2]).max() > 0.004:
            return None
        return h

    def apply(self, h):
        h = h.astype(np.float32)
        z = h[2, 0] * self.xx + h[2, 1] * self.yy + h[2, 2]
        return (h[0, 0] * self.xx + h[0, 1] * self.yy + h[0, 2]) / z, (h[1, 0] * self.xx + h[1, 1] * self.yy + h[1, 2]) / z

    def correct(self, a, b, x, y):
        """Pulls frame b into place with the movement so far, and adds what's left"""
        image = self.image(a)
        inside = (x > -1) & (x < self.w) & (y > -1) & (y < self.h)
        other = np.where(inside, sample(self.image(b), x, y), image)
        flow = self.quick.calc(image, other, None)
        u, v = self.xx + flow[..., 0], self.yy + flow[..., 1]
        return sample(x, u, v), sample(y, u, v)

    def way_back(self, x, y, rx, ry):
        return np.maximum(np.abs(sample(rx, x, y) - self.xx), np.abs(sample(ry, x, y) - self.yy))

    def look(self, a, b, x, y):
        self.image(a), self.image(b)
        return np.abs(sample(self.soft[b], x, y) - self.soft[a])

    def trust(self, a, b, x, y, rx, ry):
        ok = (self.way_back(x, y, rx, ry) < SAME_PLACE) & (self.look(a, b, x, y) < SAME_LOOK)
        return ok & (x > 2) & (x < self.w - 3) & (y > 2) & (y < self.h - 3)

    def cost(self, a, b, x, y, rx, ry):
        outside = (x < 0) | (x > self.w - 1) | (y < 0) | (y > self.h - 1)
        cost = cv2.blur(np.minimum(self.look(a, b, x, y), 40), (7, 7)) / 6
        cost += cv2.blur(np.minimum(self.way_back(x, y, rx, ry), 4), (5, 5)) + 4 * outside
        return cv2.GaussianBlur(cost, (0, 0), 3)

    def step(self, a, b):
        """Movement from a to b and back: x, y, x back, y back"""
        if (b, a) in self.steps:
            x, y, rx, ry = self.steps[b, a]
            return rx, ry, x, y
        if (a, b) not in self.steps:
            self.steps[a, b] = self.neighbors(a, b) if abs(a - b) == 1 else self.chain(a, b)
        return self.steps[a, b]

    def choose(self, a, b, ways):
        """Takes the better one of two results for each pixel"""
        there = self.cost(a, b, *ways[1]) < self.cost(a, b, *ways[0])
        back = self.cost(b, a, *ways[1][2:], *ways[1][:2]) < self.cost(b, a, *ways[0][2:], *ways[0][:2])
        return tuple(np.where(back if i > 1 else there, ways[1][i], ways[0][i]) for i in range(4))

    def neighbors(self, a, b):
        there, back = self.plain.calc(self.image(a), self.image(b), None), self.plain.calc(self.image(b), self.image(a), None)
        way = self.xx + there[..., 0], self.yy + there[..., 1], self.xx + back[..., 0], self.yy + back[..., 1]
        if self.trust(a, b, *way).mean() > 0.93:
            return way
        # Fast movement, look where distinct points went
        h = self.camera_from_points(a, b)
        if h is None:
            return way
        return self.choose(a, b, [way, (*self.correct(a, b, *self.apply(h)), *self.correct(b, a, *self.apply(np.linalg.inv(h))))])

    def chain(self, a, b):
        middle = b - 1 if b > a else b + 1
        x1, y1, rx1, ry1 = self.step(a, middle)
        x2, y2, rx2, ry2 = self.step(middle, b)
        x, y = x1 + sample(x2 - self.xx, x1, y1), y1 + sample(y2 - self.yy, x1, y1)
        rx, ry = rx2 + sample(rx1 - self.xx, rx2, ry2), ry2 + sample(ry1 - self.yy, rx2, ry2)
        return (*self.correct(a, b, x, y), *self.correct(b, a, rx, ry))

    def camera_only(self, x, y, ok):
        """Drops what doesn't fit one camera movement through a still scene"""
        nothing = np.zeros_like(ok)
        i, j = np.nonzero(ok)
        if len(i) < 400:
            return nothing
        pick = np.random.RandomState(0).choice(len(i), min(800, len(i)), replace=False)
        i, j = i[pick], j[pick]
        p, q = np.stack([j, i], 1).astype(np.float32), np.stack([x[i, j], y[i, j]], 1)
        error = np.full(ok.shape, 9, np.float32)
        h, used = cv2.findHomography(p, q, cv2.RANSAC, 1.0, maxIters=500)
        if h is not None:
            u, v = self.apply(h)
            error = cv2.magnitude(u - x, v - y)
        if h is None or used.mean() < 0.93:
            try:
                f, used = cv2.findFundamentalMat(p, q, cv2.FM_RANSAC, 0.6, 0.99, 500)
            except cv2.error:
                f = None
            if f is not None and f.shape == (3, 3) and used.mean() > 0.6:
                f = f.astype(np.float32)
                l = [f[k, 0] * self.xx + f[k, 1] * self.yy + f[k, 2] for k in range(3)]
                m = [f[0, k] * x + f[1, k] * y + f[2, k] for k in range(2)]
                line = np.abs(x * l[0] + y * l[1] + l[2]) / np.sqrt(l[0] ** 2 + l[1] ** 2 + m[0] ** 2 + m[1] ** 2 + 1e-9)
                error = np.minimum(error, line)
        ok = ok & (error < CAMERA)
        return ok if ok.mean() >= 0.12 else nothing

    def track(self, a, b, still=True):
        """x, y: where each pixel of frame a is in frame b, and which of them can be trusted.
        still: only what belongs to a still scene seen by a moving camera"""
        x, y, rx, ry = self.step(a, b)
        ok = self.trust(a, b, x, y, rx, ry)
        return x, y, self.camera_only(x, y, ok) if still else ok
