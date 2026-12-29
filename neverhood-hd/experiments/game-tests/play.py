#!/usr/bin/env python3
"""Plays the test scripts in this folder in the game, without a window, and checks how it went.

    python play.py --program build-test/scummvm --game /path/to/neverhood --art /path/to/hd --out results
    ... change something ...
    python play.py --program build-test/scummvm --game /path/to/neverhood --art /path/to/hd --out results2 --compare results

The program has to be built with the null backend (configure --backend=null). The time is simulated and the random
numbers always start the same, so two runs of the same game give the same pictures. --real-time plays at normal speed.
A script which begins with "0 start MODULE SCENE VIEW" doesn't play from the beginning. MODULE is a hash from
GameModule::createModule, VIEW the position in a place seen through Klaymen's eyes. Pairs of variables (gamevars.h) and values may follow.
The pictures show the game's art: keep them out of the repository.
"""
import argparse, os, struct, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.path.join(HERE, '..', '..', '..', 'dists', 'engine-data'))  # has neverhood.dat
SETTINGS = """[scummvm]
gui_theme=builtin

[neverhood]
gameid=neverhood
engineid=neverhood
platform=windows
language=en
path={game}
extrapath={data}
savepath={saves}
"""


def write_save(path, module, scene, view, *more):
    """Writes a saved game which only knows where Klaymen is. The numbers are from gamevars.h."""
    values = {0x91080831: module, 0x108A4870: scene, 0x82C80875: 0, 0x4200189E: view, **({0xD0A14D10: 1} if view == 99 else {}), **dict(zip(more[::2], more[1::2]))}
    data = struct.pack('<IB', 0, 0)
    data += struct.pack('>4sIBHHB8B', b'THMB', 22, 2, 0, 0, 2, 3, 2, 3, 8, 11, 5, 0, 0) + bytes(17)
    data += struct.pack('<IIIhh', len(values) + 1, 0, 0, 1, -1)
    for i, (key, value) in enumerate(values.items(), 2):
        data += struct.pack('<IIhh', key, value, -1, i if i <= len(values) else -1)
    open(path, 'wb').write(data)


def read_script(name, out):
    """Returns the script with its pictures going to the folder out, the names of the pictures, its length in ms, and
    where it starts."""
    lines, shots, end, place = [], [], 0, None
    for line in open(os.path.join(HERE, name + '.txt')):
        parts = line.strip().split(None, 2)
        if len(parts) < 2:
            continue
        end = max(end, int(parts[0]))
        if parts[1] == 'start':
            place = [int(n, 0) for n in parts[2].split()]
            continue
        if parts[1] == 'shot':
            shots.append(parts[2].replace('\\', '/').split('/')[-1])
            parts[2] = os.path.join(out, shots[-1])
        lines.append(' '.join(parts))
    return '\n'.join(lines) + '\n', shots, end, place


def start(name, a):
    work = os.path.join(a.out, name)
    saves = os.path.join(work, 'saves')
    os.makedirs(saves, exist_ok=True)
    for old in os.listdir(saves):
        os.remove(os.path.join(saves, old))
    script, shots, end, place = read_script(name, a.out)
    for shot in shots:
        if os.path.exists(os.path.join(a.out, shot)):
            os.remove(os.path.join(a.out, shot))
    settings = SETTINGS.format(game=a.game, data=DATA, saves=saves) + (f'hd_art={a.art}\n' if a.art else '')
    open(os.path.join(work, 'script.txt'), 'w').write(script)
    open(os.path.join(work, 'settings.ini'), 'w').write(settings)
    if place:
        write_save(os.path.join(saves, 'neverhood.000'), *place)
    env = dict(os.environ, NH_HIDDEN='1', NH_SCRIPT=os.path.join(work, 'script.txt'))
    env.pop('NH_FAST', None)
    if not a.real_time:
        env['NH_FAST'] = '1'
    process = subprocess.Popen([a.program, '-c', os.path.join(work, 'settings.ini'), '--random-seed=1', '-d0',
        *(['-x', '0'] if place else []), 'neverhood'], env=env, cwd=work, stdout=open(os.path.join(work, 'log.txt'), 'w'), stderr=subprocess.STDOUT)
    return process, shots, end


def picture(name):
    data = open(name, 'rb').read()
    size = np.frombuffer(data, '<i4', 2, 18)
    return np.frombuffer(data, np.uint8, offset=54).reshape(abs(size[1]), size[0], 4)[..., :3]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--program', required=True)
    parser.add_argument('--game', required=True, help='folder with the game files')
    parser.add_argument('--art', help='folder with the HD art, without it the original art is shown')
    parser.add_argument('--out', required=True, help='folder for the pictures and logs')
    parser.add_argument('--compare', help='folder of an earlier run to compare the pictures with')
    parser.add_argument('--real-time', action='store_true')
    parser.add_argument('tests', nargs='*', help='default: all')
    a = parser.parse_args()
    for key in 'program', 'game', 'art', 'out', 'compare':
        if getattr(a, key):
            setattr(a, key, os.path.abspath(getattr(a, key)))
    if a.compare == a.out:
        parser.error('--compare and --out are the same folder')
    tests = a.tests or sorted(f[:-4] for f in os.listdir(HERE) if f.endswith('.txt'))

    begin, failed = time.time(), False
    runs = [(name, *start(name, a)) for name in tests]
    for name, process, shots, end in runs:
        limit = end / 1000 + 60
        try:
            code = process.wait(max(1, limit - (time.time() - begin)))
            result = 'ok' if code == 0 else f'FAILED, exit code {code}'
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            result = f'FAILED, still running after {limit:.0f} s'
        missing = [s for s in shots if not os.path.exists(os.path.join(a.out, s))]
        if missing:
            result = result.replace('ok', 'FAILED') + ', no picture ' + ' '.join(missing)
        failed |= result != 'ok'
        log = open(os.path.join(a.out, name, 'log.txt'), errors='replace').read().splitlines()
        art = len({line for line in log if line.startswith('HdArt: No HD art')})
        print(f'{name}: {result} ({end / 1000:.0f} s of play, done after {time.time() - begin:.0f} s, {art} frames without HD art)')
        for line in sorted({line for line in log if 'WARNING' in line or 'rror' in line}):
            if 'Duplicate id' not in line and 'translations.dat' not in line and 'gui-icons.dat' not in line:
                print('  ', line[:160])
        for shot in shots:
            old = a.compare and os.path.join(a.compare, shot)
            if shot in missing or not old:
                continue
            if not os.path.exists(old):
                print(f'   {shot}: not in the earlier run')
                continue
            x, y = picture(os.path.join(a.out, shot)), picture(old)
            if x.shape != y.shape:
                print(f'   {shot}: other size, {x.shape[1]}x{x.shape[0]} instead of {y.shape[1]}x{y.shape[0]}')
            else:
                changed = (np.abs(x.astype(np.int16) - y).max(2) > 0).mean() * 100
                print(f'   {shot}: ' + (f'{changed:.2f}% of the pixels changed' if changed else 'same'))
    return failed


if __name__ == '__main__':
    sys.exit(main())
