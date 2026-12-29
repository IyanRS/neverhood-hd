"""Finds out by itself what belongs to which room of the game: the colors of its pictures, and what's behind them."""
import collections
import glob
import os
import re
import struct

import numpy as np
from scipy.ndimage import distance_transform_edt

import blb

BITMAP, PALETTE, ANIMATION = 2, 3, 4  # Types of files in the archives
ROOM_WIDTH, ROOM_HEIGHT = 640, 480
WORSE = 1.15  # How much more noise means that a scene doesn't show a picture with the palette it starts with
KLAYMEN_COLORS = 65  # The first ones of every palette, the last of them is for shadows
SHADOW = 64
PLACEHOLDERS = [(255, 0, 255), (0, 255, 0)]  # Some files have these instead of colors which come from the room


def hashes(text):
    return {int(h, 16) for h in re.findall(r'0x([0-9A-Fa-f]{5,8})\b', text)}


def read_scenes(engine):
    """Returns two sets of hashes for every scene in the engine's code: all of them, including the ones of the objects in it,
    and the palettes which it sets itself. Those are empty if the code chooses between several."""
    classes, constants, parents = collections.defaultdict(str), {}, {}
    for path in glob.glob(f'{engine}/**/*.cpp', recursive=True):
        with open(path, errors='replace') as f:
            source = f.read()
        for m in re.finditer(r'^(?:[\w:<>*& ]+ )?\*?(\w+)::~?\w+\([^;{]*?\{.*?^\}', source, re.M | re.S):
            classes[m[1]] += m[0]
        for m in re.finditer(r'^(?:static )?const [\w ]+?\*?\s*(k\w+)(?:\[[^\]]*\])*\s*=\s*(.*?);', source, re.M | re.S):
            constants[m[1]] = m[2]
    for path in glob.glob(f'{engine}/**/*.h', recursive=True):
        with open(path, errors='replace') as f:
            parents.update(re.findall(r'class (\w+)\s*:\s*public (\w+)', f.read()))
    # These know every room, or are used in every room
    general = r'Scene|Module|GameModule|NeverhoodEngine|Klaymen$|Screen|Sprite|Entity|AnimatedSprite$|StaticSprite$|.*Resource'
    own, uses, sets = {}, {}, {}
    for name, source in classes.items():
        words = set(re.findall(r'\w+', source))
        own[name] = hashes(source)
        palettes = re.findall(r'\bsetPalette\(([^)]*)\)|\badd(?:Base)?Palette\(([^;,]*), *0, *256', source)
        palettes = [a or b for a, b in palettes]
        sets[name] = hashes(' '.join(palettes)) if all(hashes(p) for p in palettes) else set()
        for constant in words & constants.keys():
            text = constants[constant]
            own[name] |= hashes(text).union(*(hashes(constants[c]) for c in set(re.findall(r'\w+', text)) & constants.keys()))
        uses[name] = {w for w in words | {parents.get(name)} if w in classes and w != name and not re.match(general, w)}
    scenes = {}
    for name in classes:
        if re.match(r'Scene\d|Diskplayer|\w*Scene$|Class\d|\w*Menu$', name):
            found, todo = {name}, [name]
            while todo:
                new = uses[todo.pop()] - found
                found |= new
                todo += new
            scenes[name] = set().union(*(own[f] for f in found)), sets[name]
    return scenes


def read_partial_palettes(engine):
    """Returns the hashes of the palettes of which only Klaymen's colors are used"""
    whole, partial = set(), set()
    for path in glob.glob(f'{engine}/**/*.cpp', recursive=True):
        with open(path, errors='replace') as f:
            source = f.read()
        whole |= hashes(' '.join(re.findall(r'\bsetPalette\(([^;]*)\);', source)))
        for text, count in re.findall(r'\badd(?:Base)?Palette\(([^;]*), *0, *(\d+), *0\);', source):
            (partial if int(count) <= KLAYMEN_COLORS else whole).update(hashes(text))
    return partial - whole


class Rooms:
    def __init__(self, game, engine):
        self.game, self.palettes, self.rooms = game, {}, {}
        self.names = collections.defaultdict(list)  # All the names of the same file
        for h in game.entries:
            self.names[game.load(h)[0] if game.entries[h][1][1] == blb.ALIAS else h].append(h)
        for h in self.names:
            kind = game.entries[h][1][0]
            if kind == PALETTE:
                self.palettes[h] = blb.palette(game.load(h)[1])
            elif kind == BITMAP:
                pixels, colors = blb.bitmap(game.load(h)[1])
                if pixels is not None and colors is not None and pixels.shape[0] >= ROOM_HEIGHT and pixels.shape[1] >= ROOM_WIDTH:
                    self.palettes[h], self.rooms[h] = colors, pixels
        for h in read_partial_palettes(engine) - self.rooms.keys():
            self.palettes.pop(h, None)
        self.order = sorted(self.palettes)
        self.all_colors = np.stack([self.palettes[h] for h in self.order]).astype(np.float32)
        self.scenes = [(s, own & self.palettes.keys()) for s, own in read_scenes(engine).values() if s & self.palettes.keys()]

    def of(self, kind):
        return [h for h in self.names if self.game.entries[h][1][0] == kind]

    def candidates(self, file_hashes):
        """Returns the palettes and rooms of the scenes which use one of these files"""
        return set().union(*(s & self.palettes.keys() for s, _ in self.scenes if s & set(file_hashes)))

    def shown_with(self, file_hashes):
        """Returns the palettes which the scenes with one of these files set themselves, if that's known for all of them"""
        found = [own for s, own in self.scenes if s & set(file_hashes)]
        return set().union(*found) if all(found) else set()

    def noise(self, frames, colors):
        """Returns how much neighbors differ, compared to any two pixels, for each of the palettes. It's high for wrong ones."""
        pairs = [np.empty((2, 0), np.uint8)]
        for pixels in frames:
            for a, b in ((pixels[:, :-1], pixels[:, 1:]), (pixels[:-1], pixels[1:])):
                pairs.append(np.stack([a, b])[:, (a > 0) & (b > 0)])
        a, b = np.concatenate(pairs, axis=1)
        random = np.random.RandomState(0)
        if len(a) > 6000:
            chosen = random.choice(len(a), 6000, False)
            a, b = a[chosen], b[chosen]
        if len(a) == 0:
            return np.zeros(len(colors))
        far = np.abs(colors[:, a] - colors[:, random.permutation(b)]).sum(2).mean(1)
        # Nothing can be seen if everything has the same color, such as with a black palette
        return np.abs(colors[:, a] - colors[:, b]).sum(2).mean(1) / (far + 4) + (far < 4)

    def find_palette(self, file_hashes, frames):
        """Returns the hash of the palette which these pictures are shown with, as far as that can be told"""
        known, shown_with = self.candidates(file_hashes) or self.order, self.shown_with(file_hashes)
        noise = dict(zip(self.order, self.noise(frames, self.all_colors)))
        return min(known, key=lambda h: (noise[h] * (1 if h in shown_with else WORSE), h))

    def find_place(self, file_hash, data, pixels, palette):
        """Returns the room behind a picture which knows its position, or None if it doesn't fit in anywhere."""
        if not struct.unpack_from('<H', data)[0] & 4:
            return None
        left, top = struct.unpack_from('<hh', data, 6)
        height, width = pixels.shape
        colors = self.palettes[palette].astype(np.float32)
        best, found = 1.5, None
        for h in self.candidates(self.names[file_hash]) or self.rooms:
            room = self.rooms.get(h)
            if room is None or left < 0 or top < 0 or top + height > room.shape[0] or left + width > room.shape[1]:
                continue
            if not np.array_equal(self.palettes[h][1:], self.palettes[palette][1:]):
                continue
            # A piece fits if its edge differs from the room about as much as the room's pixels from each other
            area = np.pad(room, 1, 'edge')[top:top + height + 2, left:left + width + 2]
            solid = np.pad(pixels > 0, 1)
            piece = np.where(solid, np.pad(pixels, 1), area)
            seam, usual = [], []
            for a, b in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1], np.s_[1:])):
                edge = solid[a] != solid[b]
                seam.append(np.abs(colors[piece[a][edge]] - colors[piece[b][edge]]).sum(1))
                usual.append(np.abs(colors[area[a][edge]] - colors[area[b][edge]]).sum(1))
            ratio = (np.concatenate(seam).mean() + 1) / (np.concatenate(usual).mean() + 8) if solid.any() else 9
            if ratio < best:
                best, found = ratio, h
        return found

    def animation_colors(self, file_hash, data, frames, name):
        """Returns the colors of an animation: the best ones of its scenes, or else the ones in the file."""
        # Several animations can share a file, but not their rooms
        names = [name] if self.candidates([name]) else [name, *self.names[file_hash]]
        # Klaymen has the same colors everywhere, the frames with other colors tell more
        frames = sorted(frames, key=lambda pixels: -np.count_nonzero(pixels > 64))[:6]
        shown_with, offset = self.shown_with(names), struct.unpack_from('<I', data, 8)[0]
        colors = [(self.palettes[h], 1 if h in shown_with else WORSE) for h in sorted(self.candidates(names))]
        if offset and not colors:
            colors = [(blb.palette(data, offset), 1)]
        used = np.unique(np.concatenate([pixels[pixels > 64] for pixels in frames]))
        colors = [c for c in colors if not any((c[0][used] == p).all(1).any() for p in PLACEHOLDERS)] or colors
        if not colors:
            return self.palettes[self.find_palette(names, frames)]
        noise = self.noise(frames, np.stack([c for c, _ in colors]).astype(np.float32))
        return colors[int((noise * [factor for _, factor in colors]).argmin())][0]


shared = None


def share(game_path, engine):
    global shared
    shared = Rooms(blb.Game(game_path), engine)


def glows(pixels, colors):
    """Whether it's a shape of light, such as the symbols on the dark screens. They get darker evenly towards the outline."""
    distance = distance_transform_edt(np.pad(pixels > 0, 1))[1:-1, 1:-1]
    light = colors[pixels].max(axis=2).astype(np.float32)
    rings = [light[(distance > i) & (distance <= i + 1)] for i in range(4)]
    if min(map(len, rings)) < 20 or rings[0].std() > 20 or np.percentile(light[pixels > 0], 95) < 200:
        return False
    first, second, third, fourth = (ring.mean() for ring in rings)
    return first < 50 and second > 1.3 * first and third > 1.15 * second and fourth > 1.15 * third


def look_at(file_hash):
    """Returns [(hashes, frame, pixels, colors, kind, context, position)] for a picture or an animation file."""
    r = shared
    data = r.game.load(file_hash)[1]
    names = r.names[file_hash]
    if r.game.entries[file_hash][1][0] == BITMAP:
        pixels, colors = blb.bitmap(data)
        if pixels is None or not pixels.any():
            return []
        rle = struct.unpack_from('<H', data)[0] & 1
        if colors is not None:
            return [(names, 0, pixels, colors, 'object' if rle else 'room', None, None)]
        palette = r.find_palette(names, [pixels])
        room = r.find_place(file_hash, data, pixels, palette)
        kind = 'glow' if glows(pixels, r.palettes[palette]) else 'piece' if room else 'object'
        return [(names, 0, pixels, r.palettes[palette], kind, room, struct.unpack_from('<hh', data, 6))]
    found = []
    inside = [struct.unpack_from('<I', data, 12 + 8 * i)[0] for i in range(struct.unpack_from('<H', data)[0])]
    for name in inside:
        frames = blb.animation(data, name)
        used = np.concatenate([f[f > 0] for f in frames]) if frames else np.empty(0)
        if len(used) == 0:
            continue
        colors = r.animation_colors(file_hash, data, frames, name)
        # In some he's only covered for a part of it, such as by a teleporter
        shares = [(f[f > 0] <= 64).mean() for f in frames if f.any()]
        kind = 'klaymen' if (used <= 64).mean() > 0.9 or np.mean(np.array(shares) > 0.9) > 0.4 else 'object'
        if kind == 'object' and any(glows(pixels, colors) for pixels in frames):
            kind = 'glow'
        offset, = struct.unpack_from('<I', data, 8)
        has_shadow = kind == 'object' and offset and tuple(blb.palette(data, offset)[SHADOW]) == PLACEHOLDERS[1]
        for frame, (pixels, position) in enumerate(zip(frames, blb.frame_positions(data, name))):
            found.append(([name], frame, pixels, colors, 'shadowed' if has_shadow and (pixels == SHADOW).any() else kind, None, position))
    return found
