"""Upscales the game's videos, with less flicker than frame by frame. Run bake.py first.

    python video.py --game "D:/Neverhood" --upscaler realesrgan-ncnn-vulkan.exe 04088A09 0008C000

Every frame is averaged with the frames around it first, where they show the same thing. Without names, all videos are
upscaled. Pictures of nothing but TV static are only enlarged. The results are VP9 videos without sound, in the folder videos of the HD art. The game finds them there.
"""
import argparse
import functools
import os
import shutil
import struct
import time
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction

import av
import cv2
import numpy as np

import blb
from bake import ROOT, SCALE, upscale
from tracking import Tracker, sample

VIDEO = 10          # resource type
REACH = 3           # frames before and after which are used
TOLERANCE = 14      # difference in color where a pixel counts about half, of 255
BATCH = 1500        # frames on the disk at once
PIECE = 40          # frames of a video which are prepared together
MARGIN = 8          # frames around a piece, to find cuts and frames to average
COMPLETE = 30       # frames from one complete picture to the next, the others only store what changed
DIALS = {'8284C100'}    # videos which are also turned backwards by the player, there every frame has to be complete


def read_video(path):
    video, frames = cv2.VideoCapture(path), []
    rate = video.get(cv2.CAP_PROP_FPS)
    while True:
        ok, frame = video.read()
        if not ok:
            return frames, rate
        frames.append(frame)


def is_static(frame):
    """Tells if the whole picture is TV static: neighbors have nothing in common, but the contrast is high"""
    light = frame.astype(np.float32).mean(2)
    light -= light.mean()
    spread = (light ** 2).mean()
    return bool(spread > 60 ** 2 and abs((light[:, 1:] * light[:, :-1]).mean()) < 0.2 * spread)


def find_cuts(frames):
    """Returns the frames which start a new scene"""
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    size = 80, frames[0].shape[0] // 4
    small = [cv2.resize(cv2.GaussianBlur(f, (0, 0), 1.5), size, interpolation=cv2.INTER_AREA) for f in frames]
    grays = [cv2.cvtColor(s, cv2.COLOR_BGR2GRAY) for s in small]
    yy, xx = np.mgrid[0:size[1], 0:size[0]].astype(np.float32)
    # How much of the picture can't be explained by moving the frame before
    new = [0.0]
    for i in range(1, len(small)):
        change = np.abs(small[i].astype(int) - small[i - 1]).max(2)
        if (change > 18).mean() < 0.12:
            new.append(0.0)
            continue
        f = flow.calc(grays[i], grays[i - 1], None)
        moved = np.abs(sample(small[i - 1], xx + f[..., 0], yy + f[..., 1]).astype(int) - small[i]).max(2)
        lit = np.maximum(small[i].max(2), small[i - 1].max(2)) > 24
        new.append(float((np.minimum(moved, change) > 20)[lit].mean()) if lit.mean() > 0.03 else float((change > 40).mean()))
    cuts = []
    for i in range(1, len(new)):
        around = new[max(1, i - 6):i] + new[i + 1:i + 7]
        usual = np.median(around) if around else 0
        if new[i] > 0.3 and new[i] > 2 * usual + 0.1 and new[i] == max(new[max(0, i - 1):i + 2]):
            cuts.append(i)
    return cuts


def soften(image, blur=1.2):
    return cv2.GaussianBlur(image.astype(np.float32), (9, 9), blur, borderType=cv2.BORDER_REPLICATE)


def average(frame, soft, others):
    """Averages the frame with others where the colors around the pixel are alike. soft: the softened frame,
    others: (frame, softened frame, x, y, trusted)"""
    total, weights = frame.astype(np.float32), np.ones(frame.shape[:2], np.float32)
    for other, other_soft, x, y, ok in others:
        if not ok.any():
            continue
        moved = cv2.remap(other, x, y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        difference = cv2.transform((sample(other_soft, x, y) - soft) ** 2, np.ones((1, 3), np.float32))
        weight = cv2.exp(difference / (-2 * TOLERANCE ** 2)) * soften(ok, 0.8)
        total += moved * cv2.merge([weight] * 3)
        weights += weight
    return cv2.convertScaleAbs(total / cv2.merge([weights] * 3))


def steady(frames, first, last):
    """Returns the frames from first to before last with less flicker"""
    result = []
    borders = [0, *find_cuts(frames), len(frames)]
    for start, end in zip(borders, borders[1:]):
        scene = frames[start:end]
        tracker = Tracker(scene)
        soft = [soften(frame) for frame in scene]
        for k in range(max(0, first - start), min(len(scene), last - start)):
            near = [j for j in range(max(0, k - REACH), min(len(scene), k + REACH + 1)) if j != k]
            result.append(average(scene[k], soft[k], [(scene[j], soft[j], *tracker.track(k, j, still=False)) for j in near]))
            tracker.forget(k + 1 - REACH)
    return result


def prepare(work, filtered, piece):
    """Writes some frames of a video as pictures for the upscaler"""
    name, start, end = piece
    cv2.setNumThreads(1)
    frames = read_video(f'{work}/{name}.smk')[0]
    first = max(0, start - MARGIN)
    frames = frames[first:end + MARGIN]
    wanted = [k for k in range(start - first, min(end - first, len(frames))) if not is_static(frames[k])]
    if filtered and len(frames) > 1 and wanted:
        others = [k for k, frame in enumerate(frames) if not is_static(frame)]
        averaged = steady([frames[k] for k in others], others.index(wanted[0]), others.index(wanted[-1]) + 1)
        for k, frame in zip(wanted, averaged):
            frames[k] = frame
    frames = frames[start - first:end - first]
    for k, frame in enumerate(frames, start):
        cv2.imwrite(f'{work}/in/{name}_{k:04d}.png', frame, [cv2.IMWRITE_PNG_COMPRESSION, 1])


def encode_jpeg(pictures, quality):
    """Returns the data of each picture, and whether it's complete. OpenCV writes such videos too, but ignores the quality."""
    for picture in pictures:
        yield cv2.imencode('.jpg', picture, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes(), True


def encode_vp9(pictures, quality, rate, size):
    """Same as encode_jpeg. quality: from 0, the best, to 63"""
    rate = Fraction(rate).limit_denominator(1000)
    encoder = av.CodecContext.create('libvpx-vp9', 'w')
    encoder.width, encoder.height = size
    encoder.pix_fmt = 'yuv444p'  # Edges between colors get blurry in the usual format
    encoder.time_base, encoder.framerate = 1 / rate, rate
    encoder.color_range, encoder.colorspace = 2, 6  # Same as JPEG
    encoder.gop_size = COMPLETE
    encoder.options = {'crf': str(quality), 'b': '0', 'deadline': 'realtime', 'cpu-used': '7', 'threads': '2',
                       'tile-columns': '2', 'row-mt': '1'}
    for i, picture in enumerate(pictures):
        planes = cv2.split(cv2.cvtColor(picture, cv2.COLOR_BGR2YCrCb))
        frame = av.VideoFrame.from_ndarray(np.stack([planes[0], planes[2], planes[1]]), format='yuv444p')
        frame.pts, frame.color_range, frame.colorspace = i, 2, 6
        for packet in encoder.encode(frame):
            yield bytes(packet), packet.is_keyframe
    for packet in encoder.encode(None):
        yield bytes(packet), packet.is_keyframe


def write_avi(path, frames, codec, count, rate, size):
    """Writes encoded frames as a video"""
    def chunk(tag, data):
        return tag + struct.pack('<I', len(data)) + data + b'\0' * (len(data) % 2)

    width, height = size
    header = struct.pack('<14I', round(1e6 / rate), 0, 0, 0x10, count, 0, 1, 0, width, height, 0, 0, 0, 0)
    stream = b'vids' + codec + struct.pack('<10I4H', 0, 0, 0, 1000, round(rate * 1000), 0, count, 0, 0xFFFFFFFF, 0, 0, 0, width, height)
    picture = struct.pack('<IiiHH4sIiiII', 40, width, height, 1, 24, codec, width * height * 3, 0, 0, 0, 0)
    lists = chunk(b'LIST', b'strl' + chunk(b'strh', stream) + chunk(b'strf', picture))
    head = b'AVI ' + chunk(b'LIST', b'hdrl' + chunk(b'avih', header) + lists)
    index, position = [], 4
    with open(path, 'wb') as f:
        f.write(b'RIFF\0\0\0\0' + head + b'LIST\0\0\0\0movi')
        for frame, is_complete in frames:
            index.append(struct.pack('<4s3I', b'00dc', 0x10 if is_complete else 0, position, len(frame)))
            data = chunk(b'00dc', frame)
            f.write(data)
            position += len(data)
        if len(index) != count:
            raise ValueError(f'{path} has {len(index)} frames instead of {count}')
        f.write(chunk(b'idx1', b''.join(index)))
        total = f.tell()
        f.seek(4)
        f.write(struct.pack('<I', total - 8))
        f.seek(8 + len(head) + 4)
        f.write(struct.pack('<I', position))


def pack(work, out, quality, jpeg, video):
    name, count, rate = video
    cv2.setNumThreads(1)

    def pictures():
        for k in range(count):
            path = f'{work}/up/{name}_{k:04d}.jpg'
            frame = cv2.imread(f'{work}/in/{name}_{k:04d}.png')
            if is_static(frame):  # There are no shapes in it, and the upscaler would make some up
                frame = frame.repeat(SCALE, 0).repeat(SCALE, 1)
            else:
                frame = cv2.imread(path)
            yield frame
            os.remove(path)
            os.remove(f'{work}/in/{name}_{k:04d}.png')

    size = cv2.imread(f'{work}/up/{name}_0000.jpg').shape[1::-1]
    if jpeg or name in DIALS:
        frames, codec = encode_jpeg(pictures(), 90), b'MJPG'
    else:
        frames, codec = encode_vp9(pictures(), quality, rate, size), b'VP90'
    write_avi(f'{work}/{name}.avi', frames, codec, count, rate, size)
    shutil.move(f'{work}/{name}.avi', f'{out}/{name}.avi')
    os.remove(f'{work}/{name}.smk')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--game', required=True, help='folder with the .blb files')
    parser.add_argument('--upscaler', required=True, help='path to realesrgan-ncnn-vulkan')
    parser.add_argument('--models', default=os.path.join(ROOT, 'models'), help='folder with the model')
    parser.add_argument('--model', default='neverhood-x4')
    parser.add_argument('--work', default=os.path.join(ROOT, 'work-video'), help='folder for temporary files')
    parser.add_argument('--out', default=os.path.join(ROOT, 'hd', 'videos'), help='finished videos in this folder are kept')
    parser.add_argument('--quality', type=int, default=12, help='of the VP9 videos, from 0, the best, to 63')
    parser.add_argument('--jpeg', action='store_true', help='write MJPEG videos, about twice as large')
    parser.add_argument('--no-filter', action='store_true', help='upscale frame by frame, to compare')
    parser.add_argument('--threads', type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument('names', nargs='*', help='hashes of the videos, default: all')
    args = parser.parse_args()
    args.upscaler, args.models, work, out = map(os.path.abspath, (args.upscaler, args.models, args.work, args.out))
    shutil.rmtree(f'{work}/in', ignore_errors=True)
    shutil.rmtree(f'{work}/up', ignore_errors=True)
    for folder in (f'{work}/in', f'{work}/up', out):
        os.makedirs(folder, exist_ok=True)

    game = blb.Game(args.game)
    hashes = [int(name, 16) for name in args.names] or [h for h, (_, entry) in game.entries.items() if entry[0] == VIDEO]
    todo = []
    for file_hash in dict.fromkeys(hashes):
        name = f'{file_hash:08X}'
        if os.path.exists(f'{out}/{name}.avi'):
            continue
        with open(f'{work}/{name}.smk', 'wb') as f:
            f.write(game.load(file_hash)[1])
        frames, rate = read_video(f'{work}/{name}.smk')
        if frames:
            todo.append((name, len(frames), rate))
    print(f'{len(todo)} videos, {sum(v[1] for v in todo)} frames')

    begin, spent, done = time.time(), dict.fromkeys(('filter', 'upscale', 'pack'), 0.0), 0
    with ProcessPoolExecutor(args.threads) as pool:
        while todo:
            count = 1
            while count < len(todo) and sum(v[1] for v in todo[:count + 1]) <= BATCH:
                count += 1
            videos, todo = todo[:count], todo[count:]
            t = [time.time()]
            pieces = [(name, i, min(i + PIECE, frames)) for name, frames, _ in videos for i in range(0, frames, PIECE)]
            list(pool.map(functools.partial(prepare, work, not args.no_filter), pieces))
            t.append(time.time())
            upscale(work, args, args.model, [f'{name}_{k:04d}' for name, frames, _ in videos for k in range(frames)], 'jpg')
            t.append(time.time())
            list(pool.map(functools.partial(pack, work, out, args.quality, args.jpeg), videos))
            t.append(time.time())
            for i, part in enumerate(spent):
                spent[part] += t[i + 1] - t[i]
            done += sum(v[1] for v in videos)
            print(f'{done} frames done, {len(todo)} videos left, {time.time() - begin:.0f} s', flush=True)
    print('Done: ' + out, '(' + ', '.join(f'{part} {seconds:.0f} s' for part, seconds in spent.items()) + ')')


if __name__ == '__main__':
    main()
