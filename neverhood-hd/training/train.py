"""Trains the upscaling model. Continue from the last one, or start from Real-ESRGAN's realesr-general-x4v3.pth.

    python train.py --data DATA --start ../models/neverhood-x4.pth --out runs/new.pth --minutes 60

Afterwards use convert.py. Every minute it prints how close the model gets on scenes it isn't trained with: PSNR should
go up, the perceptual difference down. Look at the results too, the numbers don't notice everything.
"""
import argparse
import glob
import os
import random
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset, get_worker_info
from torchvision.models import VGG19_Weights, vgg19

from network import Discriminator, load_compact
from scenes import CLAY_COLORS, darker, degrade, degrade_cutout, smudges

SIZE = 256
TEST_SCENES = 64


def to_tensor(image):
    return torch.from_numpy(image.transpose(2, 0, 1).copy()).float() / 255


def cut_figure(path, r):
    """Returns two reduced versions of a figure, the full picture, and its mask."""
    image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    for _ in range(20):  # Find a part where there's something to see
        y, x = r.randint(0, image.shape[0] - SIZE), r.randint(0, image.shape[1] - SIZE)
        part = image[y:y + SIZE, x:x + SIZE]
        if part[..., 3].mean() > 50:
            break
    if r.random() < 0.5:
        part = part[:, ::-1]
    full, mask = part[..., 2::-1].copy(), part[..., 3].astype(np.float32) / 255
    if r.random() < 0.7:
        full = darker(full, r)
    small, again = (to_tensor(degrade_cutout(full, mask, r)) for _ in range(2))
    return small, again, to_tensor(full), torch.from_numpy(mask.copy())[None]


class Pairs(IterableDataset):
    """Endless pictures with two reduced versions, which have other dots and noise, and a mask of what counts.

    Mostly rendered scenes and figures, and film tiles if there are any, with some textures and photos.
    With only_clay there are no films, which are a bit soft, and no photos of other things."""

    def __init__(self, data, only_clay=False, out_of_focus=0.4, sculpted=0.0, characters=0.0, cutouts=0.4, rooms=0.0):
        self.scenes = sorted(glob.glob(f'{data}/scenes/*.png'))[TEST_SCENES:]
        self.figures = sorted(glob.glob(f'{data}/figures/*.png'))[TEST_SCENES:]
        self.characters, self.acting = sorted(glob.glob(f'{data}/characters/*.png'))[TEST_SCENES:], characters  # See characters.py
        self.textures = glob.glob(f'{data}/ph/*_diff.*') + glob.glob(f'{data}/acg/*_Color.jpg')
        self.photos = glob.glob(f'{data}/wm/*.jpg')
        self.films = glob.glob(f'{data}/films/*.png')  # Tiles from claymation films, see films.py
        self.out_of_focus, self.cutouts = out_of_focus, cutouts
        self.sculpted, self.share = sorted(glob.glob(f'{data}/sculpted/*.png'))[TEST_SCENES:], sculpted  # See sculpt.py
        self.rooms, self.corners = sorted(glob.glob(f'{data}/rooms/*.png'))[TEST_SCENES:], rooms  # See room_scenes.py
        if only_clay:
            self.textures, self.photos, self.films = glob.glob(f'{data}/acg/Clay*_Color.jpg'), [], []

    def load_photo(self, path):
        image = cv2.imread(path)
        if image is None:
            return None
        scale = max(random.choice([0.4, 0.55, 0.75]), SIZE * 1.3 / min(image.shape[:2]))
        return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)[..., ::-1].copy()

    def __iter__(self):
        cv2.setNumThreads(1)
        r = random.Random(time.time_ns() + get_worker_info().id * 7919)
        loaded = []  # Photos are large, so each one is used several times
        while True:
            if self.figures and r.random() < self.cutouts:
                acting = self.characters and r.random() < self.acting
                yield cut_figure(r.choice(self.characters if acting else self.figures), r)
                continue
            kind = r.random()
            photo = kind < 0.12 and bool(self.textures or self.photos)
            film = not photo and kind < 0.5 and bool(self.films)
            if photo:
                if not loaded or r.random() < 0.03:
                    paths = self.photos if self.photos and (r.random() < 0.33 or not self.textures) else self.textures
                    loaded = (loaded + [self.load_photo(r.choice(paths))])[-6:]
                image = r.choice(loaded)
                if image is None:
                    loaded = [i for i in loaded if i is not None]
                    continue
            else:
                paths = self.films if film else self.scenes
                if not film and self.rooms and r.random() < self.corners:
                    paths = self.rooms
                elif not film and self.sculpted and r.random() < self.share:
                    paths = self.sculpted
                image = cv2.imread(r.choice(paths))[..., ::-1]
            y, x = r.randint(0, image.shape[0] - SIZE), r.randint(0, image.shape[1] - SIZE)
            image = image[y:y + SIZE, x:x + SIZE]
            if r.random() < 0.5:
                image = image[:, ::-1]
            if r.random() < 0.3:
                image = image[::-1]
            image = np.rot90(image, r.choice([0, 0, 1, 3])).copy()
            if photo:
                if r.random() < 0.6:  # Color it like clay
                    gray = image.astype(np.float32).mean(2, keepdims=True)
                    color = np.array(r.choice(CLAY_COLORS), np.float32) * r.uniform(0.7, 1.2)
                    image = np.clip(gray / max(gray.mean(), 20) * color, 0, 255).astype(np.uint8)
                if r.random() < 0.4:  # Keep the shapes, but not the grit
                    image = cv2.bilateralFilter(image, 7, 28, 3)
            if film and r.random() < 0.5:  # Other light and colors
                balance = np.array([r.uniform(0.8, 1.2) for _ in range(3)]) * r.uniform(0.7, 1.15)
                image = np.clip(image * balance, 0, 255).astype(np.uint8)[..., r.sample(range(3), 3) if r.random() < 0.4 else [0, 1, 2]]
            if not photo and not film and r.random() < 0.6:
                image = smudges(image, r)
            state = r.getstate()
            small = degrade(image, r, self.out_of_focus)
            r.setstate(state)  # The same blur and palette size, but other noise and colors
            again = degrade(image, r, self.out_of_focus, np.random.randint(2 ** 31))
            yield to_tensor(small), to_tensor(again), to_tensor(image), torch.ones(1, SIZE, SIZE)


class Perceptual(torch.nn.Module):
    """Compares pictures by what an image recognition network sees in them."""

    WEIGHTS = {2: 0.1, 7: 0.1, 16: 0.5, 25: 1.0}

    def __init__(self):
        super().__init__()
        self.layers = vgg19(weights=VGG19_Weights.DEFAULT).features[:26].eval().requires_grad_(False)
        for layer in self.layers:
            if isinstance(layer, torch.nn.ReLU):
                layer.inplace = False
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def features(self, x):
        x, found = (x - self.mean) / self.std, []
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i in self.WEIGHTS:
                found.append(x)
        return found

    def forward(self, a, b):
        pairs = zip(self.WEIGHTS.values(), self.features(a), self.features(b))
        return sum(weight * F.l1_loss(x, y) for weight, x, y in pairs)

    def texture(self, a, b):
        """Returns the normal difference, and how much the kind and amount of texture differs in every small area. For the
        second one it doesn't matter where exactly a crease is."""
        exact, kind = 0, 0
        for (layer, weight), x, y in zip(self.WEIGHTS.items(), self.features(a), self.features(b)):
            exact = exact + weight * F.l1_loss(x, y)
            size = {2: 24, 7: 12, 16: 6, 25: 3}[layer]
            x, y = x.float(), y.float()
            means = [F.avg_pool2d(v, size, size // 2 or 1) for v in (x, y)]
            spreads = [(F.avg_pool2d(v * v, size, size // 2 or 1) - m * m).clamp(min=1e-4).sqrt() for v, m in zip((x, y), means)]
            kind = kind + weight * (F.l1_loss(*means) + F.l1_loss(*spreads))
        return exact, kind


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', required=True)
    parser.add_argument('--start', required=True, help='checkpoint to continue from')
    parser.add_argument('--out', required=True, help='checkpoint to write, once a minute')
    parser.add_argument('--minutes', type=float, default=20)
    parser.add_argument('--perceptual', type=float, default=0.3, help='higher is sharper, but invents more')
    parser.add_argument('--adversarial', type=float, default=0, help='0.1 adds texture, but may invent more and flicker')
    parser.add_argument('--steady', type=float, default=0, help='1 makes the same clay look the same with other dots and noise')
    parser.add_argument('--only-clay', action='store_true', help='without films and photos, for a judge which only knows clay')
    parser.add_argument('--out-of-focus', type=float, default=0.4, help='how many pictures are blurred a lot')
    parser.add_argument('--sculpted', type=float, default=0, help='how many of the scenes come from sculpt.py')
    parser.add_argument('--characters', type=float, default=0, help='how many of the cut-outs come from characters.py')
    parser.add_argument('--cutouts', type=float, default=0.4, help='how many pictures are figures which are cut out')
    parser.add_argument('--rooms', type=float, default=0, help='how many of the scenes come from room_scenes.py')
    parser.add_argument('--free', type=float, default=0, help='0.8 lets the model make up fine texture, 0 punishes it')
    parser.add_argument('--rate', type=float, default=2e-4, help='learning rate')
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--workers', type=int, default=9)
    args = parser.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.backends.cudnn.benchmark = True
    model, average = load_compact(args.start).cuda(), load_compact(args.start).cuda()
    perceptual = Perceptual().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), args.rate, betas=(0.9, 0.99), weight_decay=0)
    scaler = torch.amp.GradScaler()
    if args.adversarial:
        judge = Discriminator().cuda()
        if os.path.exists(args.start + '.judge'):
            judge.load_state_dict(torch.load(args.start + '.judge', weights_only=True))
        judge_optimizer = torch.optim.AdamW(judge.parameters(), 1e-4, betas=(0.9, 0.99))

    r, tests = random.Random(1), {'scenes': [], 'sculpted': [], 'rooms': [], 'cut-outs': [], 'characters': []}
    paths = [(kind, path) for kind in ('scenes', 'sculpted', 'rooms') for path in sorted(glob.glob(f'{args.data}/{kind}/*.png'))[:TEST_SCENES]]
    for kind, path in paths:
        image = cv2.imread(path)[:SIZE, :SIZE, ::-1].copy()
        tests[kind].append((*(to_tensor(degrade(image, r)) for _ in range(2)), to_tensor(image), torch.ones(1, SIZE, SIZE)))
    for kind, folder in (('cut-outs', 'figures'), ('characters', 'characters')):
        for path in sorted(glob.glob(f'{args.data}/{folder}/*.png'))[:TEST_SCENES]:
            tests[kind].append(cut_figure(path, r))
    tests = {name: [torch.stack(images) for images in zip(*test)] for name, test in tests.items() if test}

    @torch.no_grad()
    def score():
        text = []
        for name, test in tests.items():
            psnr, difference, unsteady = [], [], []
            for small, again, full, mask in zip(*(images.split(16) for images in test)):
                full, mask = full.cuda(), mask.cuda()
                with torch.amp.autocast('cuda'):
                    result = average(small.cuda()).float().clamp(0, 1) * mask + full * (1 - mask)
                    difference.append(perceptual(result, full).item())
                    other = average(again.cuda()).float().clamp(0, 1) * mask + full * (1 - mask)
                    unsteady.append((result - other).abs().mean().item() * 255)
                error = ((result - full) ** 2).sum((1, 2, 3)) / 3 / mask.sum((1, 2, 3)).clamp(min=1)
                psnr.append((-10 * torch.log10(error.clamp(min=1e-7))).mean().item())
            text.append(f'{name}: PSNR {np.mean(psnr):.2f}, perceptual {np.mean(difference):.3f}, unsteady {np.mean(unsteady):.2f}')
        return ' | '.join(text)

    def save():
        states = {args.out: {'params': average.state_dict()}}
        if args.adversarial:
            states[args.out + '.judge'] = judge.state_dict()  # To continue training later
        for path, state in states.items():  # The old file stays whole if the computer stops in the middle of this
            torch.save(state, path + '.new')
            os.replace(path + '.new', path)

    print('Start:', score(), flush=True)
    start = last = None
    loader = DataLoader(Pairs(args.data, args.only_clay, args.out_of_focus, args.sculpted, args.characters, args.cutouts, args.rooms), args.batch,
                        num_workers=args.workers, pin_memory=True, prefetch_factor=4)
    for step, (small, again, full, mask) in enumerate(loader):
        if start is None:  # The workers need a while to start, don't count that
            start = last = time.time()
        progress = (time.time() - start) / 60 / args.minutes
        if progress >= 1:
            break
        small, again, full, mask = (images.cuda(non_blocking=True) for images in (small, again, full, mask))
        for group in optimizer.param_groups:
            group['lr'] = args.rate * min(1, (step + 1) / 200) * (1 if progress < 0.6 else 0.5 if progress < 0.8 else 0.2)
        with torch.amp.autocast('cuda'):
            # What's outside of a cut-out doesn't matter
            result = model(small) * mask + full * (1 - mask)
            if args.free:
                # The original must stay the same at its own size, but finer texture only has to be of the same kind
                exact, kind = perceptual.texture(result, full)
                loss = (1 - args.free) * (F.l1_loss(result, full) + args.perceptual * exact)
                loss = loss + args.free * (F.l1_loss(F.avg_pool2d(result, 4), F.avg_pool2d(full, 4)) + 2 * args.perceptual * kind)
            else:
                loss = F.l1_loss(result, full) + args.perceptual * perceptual(result, full)
            if args.steady:
                loss = loss + args.steady * F.l1_loss(result, model(again) * mask + full * (1 - mask))
            if args.adversarial:
                judge.requires_grad_(False)
                loss = loss + args.adversarial * F.softplus(-judge(result, small)).mean()
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        if args.adversarial:
            judge.requires_grad_(True)
            with torch.amp.autocast('cuda'):
                judge_loss = F.softplus(-judge(full, small)).mean() + F.softplus(judge(result.detach(), small)).mean()
            judge_optimizer.zero_grad(set_to_none=True)
            scaler.scale(judge_loss).backward()
            scaler.step(judge_optimizer)
        scaler.update()
        with torch.no_grad():
            for a, b in zip(average.parameters(), model.parameters()):
                a.lerp_(b, 0.001 if step > 500 else 0.02)
        if time.time() - last > 60:
            last = time.time()
            print(f'{(last - start) / 60:.0f} min, step {step}: {score()}', flush=True)
            save()
    save()
    print(f'End, step {step}:', score(), flush=True)
    os._exit(0)  # The workers never finish by themselves


if __name__ == '__main__':
    main()
