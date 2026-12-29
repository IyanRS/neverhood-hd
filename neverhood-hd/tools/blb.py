"""Reader for The Neverhood's BLB archives. Formats as documented by ScummVM's engine."""
import ctypes
import os
import struct
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ARCHIVES = ('i.blb', 's.blb', 'hd.blb', 't.blb', 'c.blb')
ALIAS = 0x65  # Entry which points to the data of another entry


def _load_dcl():
    lib = os.path.join(HERE, 'dcl.dll' if os.name == 'nt' else 'dcl.so')
    source = os.path.join(HERE, 'dcl.c')
    if not os.path.exists(lib) or os.path.getmtime(lib) < os.path.getmtime(source):
        flags = ['-static'] if os.name == 'nt' else ['-fPIC']
        subprocess.run(['gcc', '-O2', '-shared', *flags, '-o', lib, source], check=True)
    return ctypes.CDLL(lib)


class Game:
    def __init__(self, path):
        self.dcl = _load_dcl()
        self.entries = {}
        for name in ARCHIVES:
            f = open(os.path.join(path, name), 'rb')
            magic, _, _, _, count = struct.unpack('<IHHII', f.read(16))
            if magic != 0x2004940:
                sys.exit(f'{name} is not a Neverhood archive')
            hashes = struct.unpack(f'<{count}I', f.read(4 * count))
            for h in hashes:
                entry = struct.unpack('<BBHIIII', f.read(20))
                # Like the engine, prefer the newer file if it's in several archives
                if h not in self.entries or entry[3] > self.entries[h][1][3]:
                    self.entries[h] = (f, entry)

    def load(self, file_hash):
        """Returns (key, data). The key is the same for all aliases of the data."""
        while True:
            f, (_, compression, _, _, offset, disk_size, size) = self.entries[file_hash]
            if compression != ALIAS:
                break
            file_hash = disk_size
        f.seek(offset)
        data = f.read(disk_size)
        if compression == 3:
            out = ctypes.create_string_buffer(size)
            result = self.dcl.explode(data, len(data), out, size)
            if result != size:
                raise ValueError(f'{file_hash:08X}: decompression failed ({result})')
            data = out.raw
        return file_hash, data


def palette(data, offset=0):
    return np.frombuffer(data, np.uint8, 1024, offset).reshape(256, 4)[:, :3]


def unpack_rle(data, pos, width, height):
    out = np.zeros((height, width), np.uint8)
    y = 0
    while True:
        rows, chunks = struct.unpack_from('<HH', data, pos)
        pos += 4
        if rows == 0:
            return out
        if chunks == 0:
            y += rows
            continue
        for _ in range(rows):
            for _ in range(chunks):
                skip, count = struct.unpack_from('<HH', data, pos)
                pos += 4
                out[y, skip:skip + count] = np.frombuffer(data, np.uint8, count, pos)
                pos += count
            y += 1


def bitmap(data):
    """Returns (indexed pixels or None, palette or None)."""
    flags, = struct.unpack_from('<H', data)
    pos, width, height, colors = 2, 1, 1, None
    if flags & 2:
        width, height = struct.unpack_from('<HH', data, pos)
        pos += 4
    if flags & 4:
        pos += 4
    if flags & 8:
        colors = palette(data, pos)
        pos += 1024
    if not flags & 16:
        return None, colors
    if flags & 1:
        return unpack_rle(data, pos, width, height), colors
    pitch = (width + 3) & ~3
    return np.frombuffer(data, np.uint8, pitch * height, pos).reshape(height, pitch)[:, :width].copy(), colors


def animation(data, file_hash):
    """Returns the frames of one animation as indexed pixels, index 0 is transparent."""
    count, info, sprites, _ = struct.unpack_from('<HHII', data)
    for i in range(count):
        h, frame_count, start = struct.unpack_from('<IHH', data, 12 + 8 * i)
        if h == file_hash:
            break
    else:
        return []
    frames = []
    for i in range(frame_count):
        pos = info + start + 32 * i
        width, height = struct.unpack_from('<HH', data, pos + 10)
        offset, = struct.unpack_from('<I', data, pos + 28)
        frames.append(unpack_rle(data, sprites + offset, width, height))
    return frames


def frame_offsets(data, file_hash):
    """Returns the (x, y) drawing offsets of an animation's frames."""
    count, info = struct.unpack_from('<HH', data)
    for i in range(count):
        h, frame_count, start = struct.unpack_from('<IHH', data, 12 + 8 * i)
        if h == file_hash:
            return [struct.unpack_from('<hh', data, info + start + 32 * k + 6) for k in range(frame_count)]
    return []


def frame_positions(data, file_hash):
    """Returns where an animation's frames are drawn, including how far he has walked."""
    count, info = struct.unpack_from('<HH', data)
    for i in range(count):
        h, frame_count, start = struct.unpack_from('<IHH', data, 12 + 8 * i)
        if h == file_hash:
            break
    else:
        return []
    positions, walked = [], np.zeros(2, int)
    for k in range(frame_count):
        x, y, _, _, dx, dy = struct.unpack_from('<6h', data, info + start + 32 * k + 6)
        if k:
            walked += dx, dy
        positions.append((x + int(walked[0]), y + int(walked[1])))
    return positions
