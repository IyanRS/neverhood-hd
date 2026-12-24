"""Downloads freely licensed claymation films, and cuts sharp tiles of clay out of them to train with.

    python films.py --data DATA

The films are listed in films.json, all are from Wikimedia Commons. It limits downloads to about ten films in ten
minutes, so this takes an hour. It can be stopped and continued. Needs ffmpeg in the PATH, and 1.5 GB of space.
"""
import argparse
import functools
import glob
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SIZE = 384
MOST_TILES = 110  # From each film, so none of them dominates


def download(film, path):
    while not (os.path.exists(path) and os.path.getsize(path) == film['size']):
        try:
            request = urllib.request.Request(film['url'], headers={'User-Agent': 'image-dataset-script/1.0'})
            data = urllib.request.urlopen(request, timeout=180).read()
            if len(data) != film['size']:
                raise OSError('incomplete download')
            with open(path, 'wb') as f:
                f.write(data)
            time.sleep(20)
        except urllib.error.HTTPError as error:
            if error.code != 429:
                raise
            wait = int(error.headers.get('Retry-After') or 60) + 5
            print(f'Wikimedia asks to wait for {wait} s', flush=True)
            time.sleep(wait)


def read_frames(path, film):
    """Reads some frames, reduced in size. That hides the video compression, the tiles must be sharp."""
    scale = 0.25 if film['height'] >= 2000 else 0.45
    width, height = (int(film[side] * scale) // 2 * 2 for side in ('width', 'height'))
    probe = ['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', path]
    duration = float(subprocess.run(probe, capture_output=True, text=True, check=True).stdout)
    rate = min(1, 70 / duration) if duration > 12 else 3
    command = ['ffmpeg', '-v', 'error', '-i', path, '-vf', f'fps={rate},scale={width}:{height}:flags=area',
               '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-']
    data = np.frombuffer(subprocess.run(command, capture_output=True, check=True).stdout, np.uint8)
    size = width * height * 3
    return data[:len(data) // size * size].reshape(-1, height, width, 3)


def cut_tiles(data, film):
    cv2.setNumThreads(1)
    name = film['name']
    if glob.glob(f'{data}/films/{name}_*.png'):
        return
    found, seen = [], []
    for frame in read_frames(f'{data}/videos/{name}.webm', film):
        height, width = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        detail = np.abs(gray - cv2.GaussianBlur(gray, (0, 0), 1.2))
        for y in sorted({0, (height - SIZE) // 2, height - SIZE}):
            for x in range(0, width - SIZE + 1, max(1, (width - SIZE) // max(1, round((width - SIZE) / 220)))):
                area = np.s_[y:y + SIZE, x:x + SIZE]
                part, sharp = gray[area], detail[area]
                # Skip what is empty, or looks like a title
                if part.std() < 16 or (part < 14).mean() > 0.35 or (part > 250).mean() > 0.35:
                    continue
                if (sharp > 24).mean() > 0.02 and part.std() > 75:
                    continue
                small = cv2.resize(part, (16, 16), interpolation=cv2.INTER_AREA)
                if any(np.abs(small - other).mean() < 7 for other in seen):
                    continue
                seen.append(small)
                score = np.percentile(sharp, 90)
                if 1.3 < score < 16:
                    found.append((score, frame[area].copy()))
    found.sort(key=lambda tile: -tile[0])
    for i, (_, tile) in enumerate(found[:MOST_TILES]):
        cv2.imwrite(f'{data}/films/{name}_{i:03d}.png', tile, [cv2.IMWRITE_PNG_COMPRESSION, 1])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', required=True)
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    with open(os.path.join(HERE, 'films.json'), encoding='utf-8') as f:
        films = json.load(f)
    for folder in ('videos', 'films'):
        os.makedirs(f'{args.data}/{folder}', exist_ok=True)
    for i, film in enumerate(films):
        print(f"{i + 1} of {len(films)}: {film['title']}", flush=True)
        download(film, f"{args.data}/videos/{film['name']}.webm")
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(functools.partial(cut_tiles, args.data), films))
    print(len(glob.glob(f'{args.data}/films/*.png')), 'tiles')


if __name__ == '__main__':
    main()
