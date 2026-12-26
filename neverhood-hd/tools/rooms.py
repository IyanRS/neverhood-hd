"""Finds out by itself what belongs to which room of the game: the colors of its pictures, and what's behind them."""
import collections
import glob
import os
import re
import struct

import numpy as np

import blb

BITMAP, PALETTE, ANIMATION = 2, 3, 4  # Types of files in the archives
ROOM_WIDTH, ROOM_HEIGHT = 640, 480


def hashes(text):
    return {int(h, 16) for h in re.findall(r'0x([0-9A-Fa-f]{5,8})\b', text)}


def read_scenes(engine):
    """Returns a set of hashes for every scene in the engine's code, including the ones of the objects in it."""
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
    own, uses = {}, {}
    for name, source in classes.items():
        words = set(re.findall(r'\w+', source))
        own[name] = hashes(source)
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
            scenes[name] = set().union(*(own[f] for f in found))
    return scenes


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
        self.order = sorted(self.palettes)
        self.all_colors = np.stack([self.palettes[h] for h in self.order]).astype(np.float32)
        self.scenes = [s for s in read_scenes(engine).values() if s & self.palettes.keys()]

    def of(self, kind):
        return [h for h in self.names if self.game.entries[h][1][0] == kind]

    def candidates(self, file_hashes):
        """Returns the palettes and rooms of the scenes which use one of these files"""
        return set().union(*(s & self.palettes.keys() for s in self.scenes if s & set(file_hashes)))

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
        return np.abs(colors[:, a] - colors[:, b]).sum(2).mean(1) / (far + 4)

    def find_palette(self, file_hashes, frames):
        """Returns the hash of the palette which these pictures are shown with, as far as that can be told"""
        known = self.candidates(file_hashes)
        noise = self.noise(frames, self.all_colors)
        return min(known or self.order, key=lambda h: (noise[self.order.index(h)], h))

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

    def animation_colors(self, file_hash, data, frames, names):
        """Returns the colors of an animation: the best ones of its scenes, or else the ones in the file."""
        known = sorted(self.candidates(names))
        offset, = struct.unpack_from('<I', data, 8)
        colors = [self.palettes[h] for h in known] + ([blb.palette(data, offset)] if offset else [])
        if not colors:
            return self.palettes[self.find_palette(names, frames)]
        noise = self.noise(frames, np.stack(colors).astype(np.float32))
        return colors[int(noise.argmin())]


shared = None


def share(game_path, engine):
    global shared
    shared = Rooms(blb.Game(game_path), engine)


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
        return [(names, 0, pixels, r.palettes[palette], 'piece' if room else 'object', room, struct.unpack_from('<hh', data, 6))]
    found = []
    inside = [struct.unpack_from('<I', data, 12 + 8 * i)[0] for i in range(struct.unpack_from('<H', data)[0])]
    for name in inside:
        frames = blb.animation(data, name)
        used = np.concatenate([f[f > 0] for f in frames]) if frames else np.empty(0)
        if len(used) == 0:
            continue
        colors = r.animation_colors(file_hash, data, frames[:6], [name, *names])
        kind = 'klaymen' if (used <= 64).mean() > 0.9 else 'object'
        for frame, (pixels, position) in enumerate(zip(frames, blb.frame_positions(data, name))):
            found.append(([name], frame, pixels, colors, kind, None, position))
    return found
