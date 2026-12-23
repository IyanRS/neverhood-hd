"""Downloads free textures and photos to train with, about 300 MB. Files which already exist are kept.

    python download.py --data DATA

Textures come from Poly Haven and ambientCG (CC0), photos from Wikimedia Commons (public domain, CC0 and CC BY only).
Writes DATA/CREDITS.txt.
"""
import argparse
import io
import json
import os
import re
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

AGENT = {'User-Agent': 'image-dataset-script/1.0'}
CATEGORIES = ['Plasticine', 'Clay_animation', 'Terracotta_sculptures', 'Terracotta_figurines', 'Ceramic_figurines',
              'Clay_sculptures', 'Stop_motion_animation', 'Unfired_clay', 'Pottery_in_the_Metropolitan_Museum_of_Art']
GOOD = {'clay': 3, 'plaster': 2, 'mud': 2, 'rock': 1, 'sand': 1, 'stucco': 1}
BAD = ('brick', 'tile', 'wood', 'leaves', 'grass', 'road', 'aerial')


def fetch(url):
    for attempt in range(4):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=120).read()
        except OSError:
            if attempt == 3:
                raise
            time.sleep(3 * (attempt + 1))


def save(path, data):
    with open(path, 'wb') as f:
        f.write(data)


def poly_haven(data):
    folder = f'{data}/ph'
    os.makedirs(folder, exist_ok=True)
    scores = {}
    for name, info in json.loads(fetch('https://api.polyhaven.com/assets?type=textures')).items():
        words = ' '.join([name, *info.get('tags', []), *info.get('categories', [])]).lower()
        scores[name] = sum(value for word, value in GOOD.items() if word in words) - 3 * any(word in words for word in BAD)
    names = sorted((n for n in scores if scores[n] > 0), key=lambda n: (-scores[n], n))[:75]

    def get(name):
        files = json.loads(fetch(f'https://api.polyhaven.com/files/{name}'))
        for kind, short in (('Diffuse', 'diff'), ('Displacement', 'disp')):
            sizes = files.get(kind, {}).get('2k', {})
            file = sizes.get('jpg') or sizes.get('png')
            if file:
                path = f"{folder}/{name}_{short}.{file['url'].rsplit('.', 1)[1]}"
                if not os.path.exists(path):
                    save(path, fetch(file['url']))
        return f'Poly Haven, CC0: https://polyhaven.com/a/{name}'

    with ThreadPoolExecutor(6) as pool:
        return list(pool.map(get, names))


def ambient_cg(data):
    folder = f'{data}/acg'
    os.makedirs(folder, exist_ok=True)
    names = []
    for query in ('clay', 'plaster', 'rock'):
        found = json.loads(fetch(f'https://ambientcg.com/api/v2/full_json?type=Material&q={query}&limit=100'))['foundAssets']
        found = [a['assetId'] for a in found if re.match(r'(Clay|Plaster|PaintedPlaster|Rock|Ground)\d', a['assetId'])]
        names += [name for name in found[:14] if name not in names]

    def get(name):
        if not os.path.exists(f'{folder}/{name}_2K-JPG_Color.jpg'):
            with zipfile.ZipFile(io.BytesIO(fetch(f'https://ambientcg.com/get?file={name}_2K-JPG.zip'))) as archive:
                for file in archive.namelist():
                    if re.search(r'_(Color|Displacement)\.jpg$', file):
                        save(f'{folder}/{os.path.basename(file)}', archive.read(file))
        return f'ambientCG, CC0: https://ambientcg.com/a/{name}'

    with ThreadPoolExecutor(6) as pool:
        return list(pool.map(get, names))


def wikimedia(data):
    folder, credits = f'{data}/wm', []
    os.makedirs(folder, exist_ok=True)
    for category in CATEGORIES:
        url = ('https://commons.wikimedia.org/w/api.php?action=query&format=json&generator=categorymembers&gcmtype=file'
               f'&gcmtitle=Category:{category}&gcmlimit=300&prop=imageinfo&iiprop=url|size|mime|extmetadata&iiurlwidth=1920'
               '&iiextmetadatafilter=LicenseShortName|Artist')
        pages = json.loads(fetch(url)).get('query', {}).get('pages', {})
        count = 0
        for page_id, page in pages.items():
            info = page.get('imageinfo', [{}])[0]
            if info.get('mime') != 'image/jpeg' or info['width'] * info['height'] < 4e6 or count >= 45:
                continue
            meta = {key: re.sub('<[^>]+>', '', value['value']).strip() for key, value in info['extmetadata'].items()}
            license_name = meta.get('LicenseShortName', '')
            if not re.match(r'(CC0|Public domain|CC BY \d)', license_name):
                continue
            path = f'{folder}/{page_id}.jpg'
            if not os.path.exists(path):
                save(path, fetch(info.get('thumburl') or info['url']))
                time.sleep(0.5)  # Be polite
            author = ' '.join(meta.get('Artist', 'unknown').split())[:80]
            credits.append(f"Wikimedia Commons, {license_name}, {author}: {info['descriptionurl']}")
            count += 1
    return credits


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', required=True)
    args = parser.parse_args()
    credits = []
    for source in (poly_haven, ambient_cg, wikimedia):
        found = source(args.data)
        print(f'{source.__name__}: {len(found)}', flush=True)
        credits += found
    with open(f'{args.data}/CREDITS.txt', 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(sorted(set(credits))) + '\n')


if __name__ == '__main__':
    main()
