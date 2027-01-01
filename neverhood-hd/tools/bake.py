"""Creates the HD art for the first room and Klaymen from your own copy of the game.

    python bake.py --game "D:/Neverhood" --upscaler realesrgan-ncnn-vulkan.exe

Finished images are cached in the work folder, so after changing how images are
prepared or packed only what changed is upscaled again.

--everything adds a rough version of the rest of the game. Which colors and which
room its pictures belong to is found automatically there, so expect mistakes.
"""
import argparse
import functools
import glob
import hashlib
import itertools
import os
import re
import shutil
import struct
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

import blb
import rooms
import tracking

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE = os.path.join(os.path.dirname(ROOT), 'engines', 'neverhood')
SCALE, PAD = 4, 8
JPEG_SIZE = 100000  # Pictures without transparency are stored as JPEG from this many original pixels on

ROOM = 0x4086520E
CURSOR = 0x6520A400
# The pieces of the first room, back to front: (hash, x, y, flipped). Sprites know their own position.
PIECES = [
    (0xC68C2299, 320, 240, False),  # Window
    (0x15288120, None, None, False),  # Pressed button
    (0x8C066150, None, None, False),  # Window frame
    (0x624C0498, 726, 440, False),  # Door
    (0x022C90D4, 547, 206, False),  # Hammer
    (0x809861A6, None, None, False),
    (0x04A98C36, 150, 433, True),  # Lever
    (0x89C03848, None, None, False),
    (0x2080A3A8, None, None, False),
]
TEXT, TEXT_TOP = 0x0CA04202, 250  # The copyright screen has tiny letters from this row on, the upscaler makes them unreadable
# Letters which are pressed into clay, the game writes with them. The page they are for, and an even part of it (left, top,
# right, bottom), because the upscaler has to see the clay around them.
LETTERS = {0x283CE401: (0x2800E011, 200, 40, 440, 400), 0xC6604282: (0x8870A546, 200, 40, 440, 400), 0x0800090C: (0x08100289, 0, 0, 640, 480)}
LETTER_FADE = 1.25  # How wide the clay around the letters fades out, in pixels
# Not used as the background of other pieces, because they disappear: the window opens, the button is only shown when pressed
TEMPORARY = [0xC68C2299, 0x15288120]
# He stands still in these, only his eyes move. The frames also differ by noise, and the upscaler makes small changes of his
# shape out of that. So everything but his eyes comes from the average of the group's first animation.
STILL = [[0x5420E254, 0x5900C41E], [0x582EC138, 0x5C24C018], [0x90D0D1D0]]
# Between frames which show the same, the light flickers a little. LIGHT makes that stronger, because it's hardly visible
# without the dots of the original, but not stronger than LIGHT_LIMIT. LIGHT_BLUR is how soft it is.
LIGHT, LIGHT_LIMIT, LIGHT_BLUR = 3, 0.9, 2.5
REACH = 12  # Frames before and after which are averaged where he stands still
STILL_WEIGHT = 8  # How much more the frames in which he only stands count there
MOVE_REACH = 3  # Frames before and after which are averaged where he moves
BACKGROUND = np.float32([86, 78, 70])  # Something unlike him, for following his movement
CORNER, CORNER_REACH = 0.12, 1.5  # How far off a smooth line a corner of his outline is, and how large, in pixels
CORNER_BLUR, CORNER_BOOST = 0.9, 3  # How round corners are, and how much of them is brought back
LIP_BLUR, LIP_BOOST = 0.7, 3  # The same for his lips
SHADOW = 64  # Klaymen uses the colors 1-63 in every room, 64 is his shadow
FRINGE_LIGHT = 64  # The fringe is brighter than this, shadows are darker
DARK = 55  # The brightness of the shadows on him, 0 to 255
FRINGE_COLORS = [28, 29, 30, 32, 33, 34, 35, 36, 38, 39, 40]
CUT_OFF = (0xAC20C012, 0x2426932E, 0x9820C913)  # Klaymen looks around a wall in these, which cuts off their left side
SPARKS = (0x828C0411,)  # The burning fuse of the TNT dummy
# The colors of the sparks: how bright the light is they stand for, how hot, and its color (BGR)
SPARK_COLORS = [
    ((6, 9, 10, 11, 12), 0.3, 0, (0, 0, 0)),  # Tan, the palette has nothing closer to faint light
    ((87,), 0.62, 0, (70, 235, 255)),  # Olive
    ((109,), 1, 0, (0, 151, 255)),  # Orange
    ((110,), 1, 0.45, (83, 255, 255)),  # Yellow
    ((13, 14, 15, 63, 255), 1, 1, (240, 250, 255)),  # White
]
SPARK_MIDDLE = (225, 250, 255)
SPARK_EDGE = 3  # How far the light of the sparks reaches over the edge, in pixels of the finished picture
FADING = (0x6238B191,)  # Falling keys, which fade out by losing pixels
DOTTED = (0xD088AC30,)  # The curtain of the room with the TNT, its highlight ends in single dots
FONTS = (0x2328121A, 0x201C2474, 0x728523ED, 0x94188D4D)  # The letters in the menus for saved games
# The background of these menus, and what's drawn on it: the letters, the list and the text field. They have the colors of the background.
SAVE_MENUS = {
    0x30084E25: (0x2328121A, 0x1115A223, 0x3510A868),
    0x98620234: (0x201C2474, 0x04040409, 0x10924C03),
    0x4080E01C: (0x728523ED, 0xA5584211, 0x250A3060),
    0x043692C4: (0x94188D4D,),
}
# The upscaler takes some of the dots of the original for fine curls and cracks in the clay. These are the worst places: (x, y)
# by room. They were found by eye, every rule for it also softened real marks. A retrained model needs new ones.
CURLS = {
    0x000C6444: [(144, 118), (499, 80)], 0x00704006: [(73, 357), (223, 308), (250, 339)], 0x01303227: [(485, 471)],
    0x01600204: [(239, 153)], 0x03600606: [(639, 143)], 0x046CF08E: [(0, 136)],
    0x08021E04: [(382, 160), (523, 10), (35, 92), (2, 74)], 0x08100210: [(242, 103), (245, 135)], 0x0A806204: [(331, 479)],
    0x10003436: [(302, 207)], 0x12000036: [(85, 117)], 0x12002076: [(568, 96)], 0x120020B6: [(562, 349)],
    0x12002135: [(216, 57), (6, 221)], 0x12002235: [(590, 287), (523, 313)], 0x12002436: [(0, 423)],
    0x12003036: [(441, 93), (159, 46), (129, 5), (246, 105)], 0x12006036: [(544, 168)], 0x1200A035: [(599, 363)],
    0x12012035: [(255, 370)], 0x18800B0C: [(513, 331), (244, 305)], 0x18808900: [(466, 154)],
    0x1880890C: [(566, 352), (580, 329)], 0x18808A0C: [(568, 96)], 0x18808F00: [(528, 141)], 0x18808F18: [(380, 466)],
    0x1880AB0C: [(631, 222)], 0x1880CB0C: [(444, 59)], 0x25848E24: [(341, 399), (499, 367), (484, 336)],
    0x2D438A00: [(265, 66)], 0x36204507: [(0, 134)], 0x81523218: [(309, 301)], 0x81C60635: [(225, 41)],
    0x9408121E: [(312, 468)], 0xE0102A45: [(129, 136)],
}
CURLS_SIZE = (26, 20)  # How far they reach from there
RIPPLES = 0x8420221D  # The dots became ripples in the sky of this picture,
RIPPLES_AREA = (240, 240)  # up to here
STRIPES = 0x12002436  # and stripes in the dark part of this one,
STRIPE_COLORS = [(19, 15, 8), (0, 9, 0)]  # which only has these colors
SHUFFLES = 8
LETTER_SIZE = (11, 17)
SHADOW_PLACEHOLDER = (0, 255, 0)  # In many files the shadow is pure green, the game replaces it with the color of the room
FAR_AWAY = 450  # Klaymen has fewer pixels than this where he walks in the distance
SHADOW_BROWN = 1  # How much of the green is taken out of the shadows on him, 0 to 1
STEM_BROWNS = np.float32([[5, 5, 12], [11, 19, 35], [22, 24, 55], [35, 40, 80], [62, 67, 107], [90, 99, 140]])  # BGR


def klaymen_animations():
    """Collects the animations from the engine's Klaymen code."""
    with open(os.path.join(ENGINE, 'klaymen.cpp')) as f:
        source = f.read()
    with open(os.path.join(ENGINE, 'modules', 'module1000_sprites.cpp')) as f:
        room = f.read()
    source += room[room.index('KmScene1001::KmScene1001'):room.index('KmScene1002::KmScene1002')]
    return sorted({int(h, 16) for h in re.findall(r'(?:startAnimation(?:ByHash)?\(|_nextAnimFileHash = )(0x[0-9A-Fa-f]+)', source)})


def add_border(image):
    """Continues a picture past its edges. It's mirrored: repeated pixels are lines, which the upscaler continues into the picture."""
    return np.ascontiguousarray(np.pad(image, [(PAD, PAD), (PAD, PAD)] + [(0, 0)] * (image.ndim - 2), 'reflect'))


def fill_outside(image, solid):
    """Continues the colors smoothly outside of the mask, so the upscaler sees neither a halo nor streaks."""
    nearest = distance_transform_edt(~solid, return_indices=True)[1]
    image = image[nearest[0], nearest[1]].astype(np.float32)
    smooth = cv2.GaussianBlur(image, (0, 0), 2)
    return np.where(solid[..., None], image, smooth).round().astype(np.uint8)


def find_lines(solid):
    """Returns the mask of lines which are only one or two pixels wide, such as a string he holds."""
    solid = np.pad(solid, 2).astype(np.uint8)
    square = np.ones((3, 3), np.uint8)
    thin = solid & ~cv2.dilate(cv2.morphologyEx(solid, cv2.MORPH_OPEN, square), square)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(thin)
    length = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    lines = (length >= 10) & (stats[:, cv2.CC_STAT_AREA] <= 2 * length) & (np.arange(len(stats)) > 0)
    for i in np.flatnonzero((length >= 10) & ~lines):  # It may turn back, such as a loose rope
        if i > 0 and stats[i, cv2.CC_STAT_AREA] <= 2 * walk_along(labels == i):
            lines[i] = True
    if np.count_nonzero(thin) > 0.8 * np.count_nonzero(solid):  # There's nothing else, so these are parts of a rope, or crumbs
        lines[1:] = True
    return lines[labels][2:-2, 2:-2]


def walk_along(line):
    """Returns how many steps it takes from one end of a line to the other"""
    line = np.pad(line, 1)
    start = tuple(np.argwhere(line)[0])
    for _ in range(2):  # The point which is the furthest from any other is an end
        left, now, steps = line.copy(), [start], 0
        left[start] = False
        while now:
            start, found = now[0], []
            for y, x in now:
                for near in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1), (y - 1, x - 1), (y - 1, x + 1), (y + 1, x - 1), (y + 1, x + 1)):
                    if left[near]:
                        left[near] = False
                        found.append(near)
            now, steps = found, steps + 1
    return steps


def is_far_away(solid):
    """Returns whether Klaymen is tiny because he walks in the distance. A rope he holds has few pixels too."""
    count = np.count_nonzero(solid)
    return count < FAR_AWAY and np.count_nonzero(find_lines(solid)) < 0.3 * count


def has_gaps(mask):
    """Returns whether the narrow gaps in a mask are real. In the distance and in crumbs they're only noise."""
    return not is_far_away(mask) and np.count_nonzero(cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))) > 0.7 * np.count_nonzero(mask)


def body(pixels, keep_corners=False):
    """Returns Klaymen's mask without his shadow and without fringe pixels which stick out of his outline."""
    solid = np.pad((pixels > 0) & (pixels != SHADOW), 1)
    if is_far_away(solid):  # His stem and legs are as thin as the fringe
        return solid[1:-1, 1:-1]
    neighbors = cv2.filter2D(solid.astype(np.uint8), -1, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT) - solid
    loose = np.pad(np.isin(pixels, FRINGE_COLORS), 1) & (neighbors <= 4)
    if keep_corners:  # A corner of something solid isn't loose, such as at the flat top of his head
        for y, x in ((0, 0), (0, 2), (2, 0), (2, 2)):
            block = cv2.erode(solid.astype(np.uint8), np.ones((3, 3), np.uint8), anchor=(x, y), borderValue=0)
            loose &= block == 0
    if loose.any():
        loose &= ~find_lines(solid)
    return (solid & ~loose)[1:-1, 1:-1]


def find_shadows(pixels, solid):
    """Returns the mask of the shadows on him, such as his hand's on his leg. They have the colors of the green fringe,
    because the green screen shone on him there, but the fringe is only a thin strip."""
    olive = (np.isin(pixels, FRINGE_COLORS) & solid).astype(np.uint8)
    thick = cv2.morphologyEx(olive, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(thick)
    large = (stats[:, cv2.CC_STAT_AREA] >= 30) & (np.arange(len(stats)) > 0)
    found = (cv2.dilate(large[labels].astype(np.uint8), np.ones((3, 3), np.uint8)) & olive) > 0
    # What he holds, such as the red paper, had no green screen behind it, so his shadow on it is never fringe
    cover = find_cover(pixels)
    if cover.any():
        count, labels, stats, _ = cv2.connectedComponentsWithStats(olive, connectivity=4)
        for i in np.flatnonzero(stats[:, cv2.CC_STAT_AREA] >= 8):
            part = labels == i
            near = (cv2.dilate(part.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~part & solid
            if i > 0 and near.any() and cover[near].mean() > 0.5:
                found |= part
    return found


def find_folds(pixels, solid, depth):
    """Returns the mask of the dark lines between two parts of him which touch, such as his foot and his hand. They have the
    colors of the fringe too, but his skin is on both sides of them."""
    olive = np.isin(pixels, FRINGE_COLORS) & solid
    between = cv2.morphologyEx((solid & ~olive).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
    _, labels, stats, _ = cv2.connectedComponentsWithStats((olive & between & (depth > 1)).astype(np.uint8))
    return ((stats[:, cv2.CC_STAT_AREA] >= 4) & (np.arange(len(stats)) > 0))[labels]


def darken_edge(image, solid, lit):
    """Where he's dark, such as in a shadow or his brown fingers, the pixels at his outline are mixed with the bright green
    screen. Gives them the color from further inside. A long row of lit pixels is the light on the edge of an arm, that stays."""
    depth, light = distance_transform_edt(solid), brightness(image)
    before = image = image.astype(np.float32)
    image, inside = image.copy(), solid & (depth >= 1.5)
    around = functools.partial(cv2.boxFilter, ddepth=-1, ksize=(3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
    for _ in range(2):  # Again for the ones which are next to pixels that were too bright themselves
        dark = inside & (light < DARK)
        weight, every = around(dark.astype(np.float32)), around(inside.astype(np.float32))
        average = around(image * dark[..., None]) / np.maximum(weight, 1)[..., None]
        edge = solid & ~inside & (weight >= 1) & (weight > 0.6 * every) & (light > brightness(average) + 12)
        image[edge] = average[edge]
        light, inside = brightness(image), inside | edge
    changed = np.abs(image - before).max(axis=2) > 6
    _, labels, stats, _ = cv2.connectedComponentsWithStats((lit & changed).astype(np.uint8))
    stays = np.clip((stats[:, cv2.CC_STAT_AREA] - 4) / 4, 0, 1).astype(np.float32)
    stays[0] = 0
    stays = stays[labels]
    for _ in range(2):  # Over the gaps in it too
        stays = np.maximum(stays, cv2.dilate(stays, np.ones((3, 3), np.uint8)) * changed)
    # A few dark pixels between two lit ones would be a notch
    edge_light = solid & (depth < 1.5) & (brightness(image + (before - image) * stays[..., None]) > 60)
    count, labels, stats, _ = cv2.connectedComponentsWithStats((changed & (stays < 0.5)).astype(np.uint8))
    for i in np.flatnonzero(stats[:, cv2.CC_STAT_AREA] <= 4):
        x, y, width, height = stats[i, :4]
        box = slice(max(y - 1, 0), y + height + 1), slice(max(x - 1, 0), x + width + 1)
        part = labels[box] == i
        near = cv2.dilate(part.astype(np.uint8), np.ones((3, 3), np.uint8)) & edge_light[box]
        if cv2.connectedComponents(near.astype(np.uint8))[0] > 2:
            stays[box][part] = 1
    return image + (before - image) * stays[..., None]


def find_cover(pixels):
    """Returns the mask of what isn't him, such as a teleporter's plant or a flame. Its green is real, unlike the thin fringe's."""
    other = pixels > SHADOW
    core = cv2.morphologyEx(np.pad(other, 2).astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))[2:-2, 2:-2]
    if np.count_nonzero(core) > 0.5 * np.count_nonzero(other):  # With all of its thin parts
        return other
    return (cv2.dilate(core, np.ones((3, 3), np.uint8)) > 0) & other


def usual_fringe(pixels, own, colors):
    """Some files have their own colors for the green fringe. Replaces them with the usual ones, which are cleaned up later."""
    red, green, blue = own.astype(int).T
    olive = (red <= 140) & (green <= red + 8) & (green > 0.83 * red) & (blue < 0.45 * red) & (np.arange(256) > SHADOW)
    light = np.float32([0.299, 0.587, 0.114])
    usual = np.arange(256, dtype=np.uint8)
    for i in np.flatnonzero(olive):
        usual[i] = min(FRINGE_COLORS, key=lambda k: abs(float((colors[k].astype(np.float32) - own[i]) @ light)))
    return np.where(find_cover(pixels), pixels, usual[pixels])


def clean_outline(image, pixels, solid):
    """Removes the olive fringe which the original green screen left around Klaymen."""
    depth = distance_transform_edt(solid)
    # The fringe always has the same few colors. Inside of him they are real, so only follow them in from the outline.
    shadows = find_shadows(pixels, solid)
    olive = np.isin(pixels, FRINGE_COLORS) & ~shadows
    fringe = olive & (depth < 1.5)
    for limit in (2.3, 3.3):
        fringe |= olive & (depth < limit) & (cv2.dilate(fringe.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    # Replace it with the average of the nearest real colors. Dark parts such as his fingers have none, keep those.
    image = image.astype(np.float32)
    real = (solid & ~fringe).astype(np.float32)
    result, done = image.copy(), ~fringe
    for sigma in (0.9, 1.6):
        weight = cv2.GaussianBlur(real, (0, 0), sigma)
        average = cv2.GaussianBlur(image * real[..., None], (0, 0), sigma) / np.maximum(weight, 1e-6)[..., None]
        area = ~done & (weight > 0.08)
        result[area] = average[area]
        done |= area
    # Small shadows are darker than the fringe, such as a strip on his foot or an eye at the edge of his face. How much of
    # them stays depends on how dark they are, so they fade out.
    small = np.clip((FRINGE_LIGHT - brightness(image)) / 24, 0, 1) * fringe
    small = np.maximum(small, 0.75 * (find_folds(pixels, solid, depth) & fringe))
    around = cv2.GaussianBlur(small, (0, 0), 0.7) / np.maximum(cv2.GaussianBlur(fringe.astype(np.float32), (0, 0), 0.7), 0.05)
    small = np.minimum(small, 1.3 * around)
    # With the color between a shadow and his skin, or there would be a bright line
    small = np.maximum(small, cv2.dilate(small, np.ones((3, 3), np.uint8)) * np.clip((85 - brightness(image)) / 20, 0, 1)) * fringe
    result += (image - result) * small[..., None]
    # Take the remaining green out of the shading next to the outline
    bright = (pixels > SHADOW) & (brightness(image) > 150)  # Such as a thin flame, the fringe is dark
    strength = np.clip((4.5 - depth) / 2.5, 0, 1) * (solid & ~find_cover(pixels) & ~bright)
    strength = np.maximum(np.maximum(strength * ~shadows, SHADOW_BROWN * shadows), small)
    limit = np.minimum(result[..., 1], 0.54 * result[..., 2] + 0.5 * result[..., 0])
    result[..., 1] += (limit - result[..., 1]) * strength
    lit = (brightness(image) > 75) & ~np.isin(pixels, FRINGE_COLORS)
    return darken_edge(result, solid, lit).round().astype(np.uint8)


def brightness(image):
    return image.astype(np.float32) @ np.float32([0.114, 0.587, 0.299])


def find_stem(pixels, colors):
    """Returns the mask of the stem on Klaymen's head, or None if it can't be told apart in this frame."""
    solid, image = body(pixels), colors[pixels][..., ::-1].astype(np.float32)
    if not solid.any():
        return None
    light, top = brightness(image), np.flatnonzero(solid.any(1))[0]
    if is_far_away(solid):  # It's only a few dark pixels there
        dark = solid & (light < 92)
        for rows in (pixels.shape[0], 3):  # Only the first ones if the fringe on the side of his head touches it
            dark[top + rows:] = False
            _, labels, stats, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8), connectivity=8)
            found = [i for i, (x, y, w, h, area) in enumerate(stats) if i and y <= top + 1 and area <= 16 and w <= 8 and h <= 8]
            if found:
                return labels == max(found, key=lambda i: stats[i][4])
        return None
    if pixels.shape[0] < 60:
        return None
    _, labels, stats, _ = cv2.connectedComponentsWithStats((solid & (light < 92)).astype(np.uint8), connectivity=4)
    found = [i for i, (x, y, w, h, area) in enumerate(stats)
             if i and y <= top + 3 and 18 <= area <= 140 and w <= 26 and h <= 22]
    if not found:
        return None
    stem = labels == max(found, key=lambda i: stats[i][4])
    # Pixels which are surrounded by it belong to it, single ones which stick into the head don't
    around = functools.partial(cv2.filter2D, ddepth=-1, kernel=np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT)
    for _ in range(2):
        count = around(stem.astype(np.uint8))
        stem = solid & ((stem & (count >= 4)) | (~stem & (count * 2 > around(solid.astype(np.uint8))) & (light < 150)))
    if stem.sum() < 15:
        return None
    # So do light spots which aren't connected to the head
    count, labels, stats, _ = cv2.connectedComponentsWithStats((solid & ~stem).astype(np.uint8), connectivity=4)
    if count < 2:
        return None
    near = cv2.dilate(stem.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    head = 1 + stats[1:, 4].argmax()
    for i in range(1, count):
        if i != head and stats[i][4] <= 12 and near[labels == i].any():
            stem = stem | (labels == i)
    # It's brown and stands on something of the color of his skin
    below = near & (labels == head)
    if not below.any() or image[below][:, 2].mean() < image[below][:, 0].mean() + 15:
        return None
    return stem


def brown_stem(image, pixels, stem):
    """Most of the stem is as thin as the green fringe. Replaces the green with brown of the same brightness."""
    light, known = np.maximum(brightness(image), 16), brightness(STEM_BROWNS)
    brown = np.dstack([np.interp(light, known, STEM_BROWNS[:, i]) for i in range(3)])
    return np.where((stem & np.isin(pixels, FRINGE_COLORS))[..., None], brown, image).round().astype(np.uint8)


def remove_dots(image, solid):
    """Removes the dots which are left of the fringe around narrow gaps, such as between his legs. The upscaler made
    marks out of them. Darker or brighter dots are real, such as his eyes, and so is what's next to them
    or on his lips."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    gaps = cv2.morphologyEx(solid.astype(np.uint8), cv2.MORPH_CLOSE, kernel) & ~solid.astype(np.uint8) & 1
    _, labels, stats, _ = cv2.connectedComponentsWithStats(gaps)
    long = (np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) >= 5) & (np.arange(len(stats)) > 0)
    near = cv2.dilate(long[labels].astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    if not near.any():
        return image
    without = cv2.medianBlur(image, 3)
    contrast = np.abs(brightness(image) - brightness(without))
    red = image[..., 2].astype(int) - image[..., 1] > 70
    real = cv2.dilate((((contrast > 30) | red) & solid).astype(np.uint8), np.ones((5, 5), np.uint8))
    strength = np.clip(contrast / 7 - 1, 0, 1) * (1 - real)
    strength *= cv2.GaussianBlur(near.astype(np.float32), (0, 0), 1)
    return (image + (without.astype(np.float32) - image) * strength[..., None]).round().astype(np.uint8)


def clean(pixels, colors, klaymen):
    """Returns the picture for the upscaler, with a border and without what's only there because of the green screen."""
    if not klaymen and min(pixels.shape) > PAD and np.mean([(side > 0).mean() for side in (pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1])]) > 0.5:
        return fill_outside(add_border(colors[pixels][..., ::-1]), add_border(pixels > 0))  # It fills its box, like a room
    image = np.ascontiguousarray(np.pad(colors[pixels][..., ::-1], ((PAD, PAD), (PAD, PAD), (0, 0)), 'edge'))
    stem = find_stem(pixels, colors) if klaymen else None
    pixels = np.pad(pixels, PAD)
    solid = body(pixels) if klaymen else pixels > 0
    if not solid.any():
        return image
    if stem is not None:  # Separately, so their colors don't mix where they meet
        stem = np.pad(stem, PAD)
        rest = clean_outline(image, pixels, solid & ~stem)
        image = np.where(stem[..., None], brown_stem(image, pixels, stem), rest)
    elif klaymen:
        image = clean_outline(image, pixels, solid)
    image = fill_outside(image, solid)
    return remove_dots(image, solid) if klaymen else image


def find_movement(image, average, solid):
    """Returns a soft mask of what really moved. Single dots along the outline also change a lot, but they're noise."""
    weight = cv2.GaussianBlur(solid.astype(np.float32), (0, 0), 1.2)
    change = cv2.GaussianBlur((image.astype(np.float32) - average) * solid[..., None], (0, 0), 1.2)
    change = np.abs(change).max(axis=2) / np.maximum(weight, 0.3) * solid
    _, labels = cv2.connectedComponents((change > 16).astype(np.uint8))
    moved = np.isin(labels, np.setdiff1d(labels[change > 35], 0)).astype(np.uint8)
    return cv2.GaussianBlur(cv2.dilate(moved, np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), 0.8)


def hold_still(item, colors):
    """Returns the average picture of an animation in which he stands still, this frame, and a mask of what moved in it."""
    still = [clean(pixels, colors, True) for pixels in item['still']]
    average = np.mean(still, axis=0, dtype=np.float32)
    image, moved = average, np.zeros(average.shape[:2], np.float32)
    if not any(np.array_equal(item['pixels'], pixels) for pixels in item['still']):
        image = clean(item['pixels'], colors, True)
        moved = find_movement(image, average, body(np.pad(item['pixels'], PAD)) & body(np.pad(item['still'][0], PAD)))
        image = average + (image - average) * moved[..., None]
    return average.round().astype(np.uint8), image.round().astype(np.uint8), moved


def strengthen_light(change, area):
    """Makes the flicker stronger. Not when all of him gets darker, that would look like a different picture."""
    if area.sum() < 50:
        return np.zeros_like(change)
    overall = change[area].mean()
    strength = np.clip(LIGHT_LIMIT / max((change - overall)[area].std(), 1e-3), 1, LIGHT)
    return overall + strength * (change - overall)


def soften_light(change, solid):
    weight = cv2.GaussianBlur(solid.astype(np.float32), (0, 0), LIGHT_BLUR)
    return cv2.GaussianBlur((change * solid).astype(np.float32), (0, 0), LIGHT_BLUR) / np.maximum(weight, 0.05)


def light_change(item, colors, moved):
    """Returns how much brighter this frame is than the average one, without the details. The lamps flickered a little."""
    frames = [item['pixels'], *item['still']]
    solid = np.logical_and.reduce([body(pixels) for pixels in frames]) & (moved < 0.01)
    light = [brightness(colors[pixels][..., ::-1]) for pixels in frames]
    return strengthen_light(soften_light(light[0] - np.mean(light[1:], axis=0), solid), solid)


def add_light(image, change):
    """Makes it brighter or darker in the same color"""
    return image * (1 + (change / np.maximum(cv2.GaussianBlur(brightness(image), (0, 0), 4), 24))[..., None])


def is_cut_off(file_hash, pixels):
    """Returns whether the wall cuts off something of him in this frame. Fringe at the left side isn't, that's his outline."""
    side = pixels[:, 0]
    return file_hash in CUT_OFF and int(np.count_nonzero((side > 0) & ~np.isin(side, FRINGE_COLORS))) >= 4


def continue_left(pixels):
    """What the wall cuts off goes on behind it, or it would get an outline there"""
    return np.pad(pixels, ((0, 0), (PAD, 0)), 'edge')


def prepare(work, item):
    """Writes the upscaler's inputs and returns their names, which depend on the content. The second one is what stands still."""
    kind, colors = item['kind'], item['colors']
    if kind == 'font':
        images = []  # Drawn without the upscaler
    elif item['context'] is not None:
        images = [item['context']]
    elif kind in ('room', 'text'):
        images = [add_border(colors[item['pixels']][..., ::-1])]
    elif item['cut']:
        images = [clean(continue_left(item['pixels']), colors, True)[:, PAD:]]
    elif item['still']:
        average, image, _ = hold_still(item, colors)
        images = [image, average]
    else:
        images = [clean(without_shadow(item['pixels']) if kind == 'shadowed' else item['pixels'], colors, kind == 'klaymen')]
    names = []
    for image in images:
        names.append(hashlib.md5(image.tobytes() + repr((image.shape, item['model'])).encode()).hexdigest()[:16])
        path = f'{work}/in/{names[-1]}.png'
        if not os.path.exists(path):
            cv2.imwrite(path, image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    return names


def enlarge_mask(mask, blur, mode='constant', corners=0.0):
    mask = cv2.GaussianBlur(np.pad(mask, PAD, mode).astype(np.float32), (0, 0), blur)
    if corners:  # The blur rounds off corners, this brings back a part of them
        mask += corners * (mask - cv2.GaussianBlur(mask, (0, 0), blur))
    mask = cv2.resize(mask, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
    border = SCALE * PAD
    return np.clip((mask - 0.5) * 3.5 + 0.5, 0, 1)[border:-border, border:-border]


def small_parts(mask):
    """Finds parts, and gaps, which are less than about 11 pixels wide. Returns them enlarged, with soft edges."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    small = np.zeros(mask.shape, np.float32)
    for part in (mask, ~mask):
        solid = np.pad(part, 2 * PAD, 'edge').astype(np.uint8)
        found = solid & ~cv2.dilate(cv2.morphologyEx(solid, cv2.MORPH_OPEN, kernel), np.ones((5, 5), np.uint8))
        found = cv2.dilate(found, np.ones((3, 3), np.uint8))[2 * PAD:-2 * PAD, 2 * PAD:-2 * PAD]
        small = np.maximum(small, found.astype(np.float32))
    return np.clip(enlarge(small, 1.0) * 2, 0, 1)


def distance_inside(mask):
    """Returns how far each pixel of the mask is from its outline, like distance_transform_edt but much faster"""
    return cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def pull_tight(mask, reach):
    """Pulls an outline tight like a string, but it can't move further than about reach pixels. Returns the enlarged mask."""
    solid = mask.repeat(SCALE, 0).repeat(SCALE, 1)
    depth = np.maximum(distance_inside(solid), distance_inside(~solid))
    steps = solid.astype(np.float32)
    fixed, line = depth > reach * SCALE, steps.copy()
    for _ in range(20):
        line = np.clip((cv2.GaussianBlur(line, (0, 0), SCALE) - 0.5) * 3 + 0.5, 0, 1)
        line[fixed] = steps[fixed]
    return line


def thin_parts(mask, width):
    """Finds parts, and gaps, which are thinner than this. Returns them with some space around them, enlarged, with soft edges."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width))
    thin = np.zeros([n + 2 * PAD for n in mask.shape], np.uint8)
    for part in (np.pad(mask, PAD), ~np.pad(mask, PAD)):
        solid = part.astype(np.uint8)
        thin |= solid & ~cv2.dilate(cv2.morphologyEx(solid, cv2.MORPH_OPEN, kernel), np.ones((3, 3), np.uint8))
    thin = cv2.dilate(thin, np.ones((5, 5), np.uint8))[PAD:-PAD, PAD:-PAD]
    return np.clip(enlarge(thin.astype(np.float32), 1.0, 'constant') * 2, 0, 1)


def round_outline(mask):
    """Rounds off the pixel steps of an outline, but keeps parts which are too thin for that."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    solid = np.pad(mask, PAD).astype(np.uint8)
    thin = solid & ~cv2.dilate(cv2.morphologyEx(solid, cv2.MORPH_OPEN, kernel), np.ones((3, 3), np.uint8))
    thin = cv2.dilate(thin, np.ones((3, 3), np.uint8))[PAD:-PAD, PAD:-PAD] & mask
    smooth = np.maximum(enlarge_mask(mask, 1.25, corners=1.5), enlarge_mask(mask, 0.7) * enlarge_mask(thin, 1.0))
    # Don't fill notches, such as between the stem and his head
    return np.minimum(smooth, np.clip(enlarge(mask.astype(np.float32), 0.6, 'constant') * 3.5 - 0.95, 0, 1))


def edge_distance(mask):
    """Returns how far away the outline is, positive inside of it"""
    inside = mask > 0.5
    return cv2.GaussianBlur(distance_inside(inside) - distance_inside(~inside), (0, 0), 2)


def draw_bent_line(canvas, line, rest):
    """Draws a line which turns back or has a loop, by connecting its pixels and smoothing the way between them."""
    points = np.argwhere(line | (rest & (cv2.dilate(line.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)))
    number = {tuple(p): i for i, p in enumerate(points)}
    pairs = []
    for (y, x), i in number.items():
        pairs += [(i, number[near]) for near in ((y, x + 1), (y + 1, x)) if near in number]
        # Diagonally only if there's no way around the corner
        pairs += [(i, number[y + 1, x + d]) for d in (-1, 1) if (y + 1, x + d) in number and (y, x + d) not in number and (y + 1, x) not in number]
    pairs = pairs or [(0, 0)]  # A single pixel becomes a dot
    a, b = np.array(pairs).T
    neighbors = np.bincount(np.concatenate([a, b]), minlength=len(points))
    fixed = (neighbors < 2) | ~line[points[:, 0], points[:, 1]]
    path = points.astype(np.float64)
    for step in range(400):  # The second half of each pair of steps keeps loops from shrinking
        average = np.zeros_like(path)
        np.add.at(average, a, path[b])
        np.add.at(average, b, path[a])
        path += np.where(fixed, 0, 0.6 if step % 2 == 0 else -0.62)[:, None] * (average / np.maximum(neighbors, 1)[:, None] - path)
    width = np.count_nonzero(line) / (1.1 * walk_along(line))  # Some of the steps are diagonal
    ends = ((path[:, ::-1] + 0.5) * SCALE * 4 - 0.5) * 16
    own = line[points[:, 0], points[:, 1]]
    for i, j in pairs:
        if not own[i] and not own[j]:
            continue
        cv2.line(canvas, ends[i].round().astype(int).tolist(), ends[j].round().astype(int).tolist(), 255, round(np.clip(width, 1.1, 1.6) * SCALE * 4), cv2.LINE_AA, 4)


def draw_lines(mask):
    """Returns the thin lines enlarged. Rounding off their outline would break them, so they're drawn anew along their
    middle, with an even width."""
    lines = find_lines(mask)
    canvas = np.zeros([n * SCALE * 4 for n in mask.shape], np.uint8)
    rest = cv2.dilate((mask & ~lines).astype(np.uint8), np.ones((3, 3), np.uint8))
    count, labels = cv2.connectedComponents(lines.astype(np.uint8))
    for i in range(1, count):
        points = np.argwhere(labels == i)
        axis = int(np.ptp(points[:, 1]) > np.ptp(points[:, 0]))  # The direction in which it's longer
        steps = np.unique(points[:, axis])
        across = [points[points[:, axis] == n, 1 - axis] for n in steps]
        if len(steps) < 10 or any(np.ptp(a) >= len(a) + 1 or len(a) > 4 for a in across):
            draw_bent_line(canvas, labels == i, mask & ~lines)
            continue
        middle = np.array([a.mean() for a in across])
        # Mirrored around its ends, so that smoothing doesn't bend them
        n = min(12, len(middle) - 1)
        padded = np.concatenate([2 * middle[0] - middle[n:0:-1], middle, 2 * middle[-1] - middle[-2:-n - 2:-1]])
        weights = np.exp(-(np.arange(-n, n + 1) / 4) ** 2 / 2)
        middle = np.convolve(padded, weights / weights.sum(), 'valid')
        path = np.stack([steps, middle], 1).astype(np.float64)
        width = len(points) / np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
        for end, inner in ((0, min(4, len(path) - 1)), (-1, max(-5, -len(path)))):
            y, x = path[end].round().astype(int)[::1 if axis == 0 else -1].clip(0, np.array(mask.shape) - 1)
            direction = path[end] - path[inner]
            # Reaches into what it hangs on
            path[end] += direction / np.linalg.norm(direction) * (2.5 if rest[y, x] else 0.2)
            last = np.zeros(mask.shape, np.uint8)
            last[tuple(points[points[:, axis] == steps[end]].T)] = 1
            target = np.argwhere(cv2.dilate(last, np.ones((3, 3), np.uint8)) & mask & ~lines)
            if len(target) and not rest[y, x]:  # Smoothing it moved its end away from there
                target = target.mean(axis=0)[::1 if axis == 0 else -1]
                path = np.concatenate([path, [target]] if end else [[target], path])
        if axis == 0:
            path = path[:, ::-1]
        path = ((path + 0.5) * SCALE * 4 - 0.5) * 16
        cv2.polylines(canvas, [path.round().astype(np.int32)], False, 255, round(np.clip(width, 1.1, 1.6) * SCALE * 4),
                      cv2.LINE_AA, 4)
    return cv2.resize(canvas, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def draw_lost(mask, smooth, limit=0.3, size=3, around=None):
    """Rounding off an outline can erase parts which are only one or two pixels wide, such as a short piece of a tail or his
    legs in the distance. Returns those drawn anew, enlarged. With around, only the ones which are mostly inside of that mask."""
    square = np.ones((3, 3), np.uint8)
    thin = np.pad(mask, 2).astype(np.uint8)
    thin = (thin & ~cv2.dilate(cv2.morphologyEx(thin, cv2.MORPH_OPEN, square), square))[2:-2, 2:-2] > 0
    left = cv2.resize(np.float32(smooth > 0.5), None, fx=1 / SCALE, fy=1 / SCALE, interpolation=cv2.INTER_AREA)
    lost = thin & (left < limit)
    if around is None:
        lost &= ~find_lines(mask)  # Those are complete already
    else:  # All of a gap where some of it is lost, or it would become a row of beads
        _, labels = cv2.connectedComponents(thin.astype(np.uint8))
        lost = np.isin(labels, np.unique(labels[lost])) & thin
    count, labels, stats, _ = cv2.connectedComponentsWithStats(lost.astype(np.uint8))
    canvas = np.zeros([n * SCALE * 4 for n in mask.shape], np.uint8)
    for i in range(1, count):
        part = labels == i
        near = (cv2.dilate(part.astype(np.uint8), square) > 0) & mask & ~part
        # Single pixels which stick out are only steps or crumbs
        if around is not None and around[(cv2.dilate(part.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & ~part].mean() < 0.45:
            continue
        # A gap may also be closed on all sides, such as between his legs
        if stats[i, cv2.CC_STAT_AREA] >= size and (near.any() or (around is not None and stats[i, cv2.CC_STAT_AREA] >= 4)):
            draw_bent_line(canvas, part, near)
    return cv2.resize(canvas, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def smooth_outline(mask, lips=None, gaps=False):
    """Turns the pixel steps of Klaymen's outline into smooth lines.

    Rounding them off isn't enough where an edge is almost level or upright, long steps become waves there. Such edges are
    pulled tight, by at most about half a pixel. Fingers and other small parts are only rounded off,
    and corners less than that, such as at the flat top of his head. With gaps, narrow ones such as between his fingers stay open."""
    lines, whole = draw_lines(mask), mask
    mask = mask & ~find_lines(mask)
    thin = np.pad(thin_parts(mask, 7), SCALE * PAD)
    rounded, line = np.pad(round_outline(mask), SCALE * PAD), pull_tight(np.pad(mask, PAD), 0.6)
    line = (cv2.GaussianBlur(line, (0, 0), 2) > 0.5).astype(np.float32)
    edge = line != cv2.erode(line, np.ones((3, 3), np.uint8))
    if edge.any():
        # Half of the area around a straight edge is inside
        bent = np.clip((np.abs(cv2.GaussianBlur(line, (0, 0), 2.5 * SCALE) - 0.5) - 0.05) / 0.05, 0, 1)
        around = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3 * SCALE + 1, 3 * SCALE + 1))
        bent = cv2.dilate((bent * edge).astype(np.float32), around)
        nearest = distance_transform_edt(~edge, return_indices=True)[1]
        bent = np.maximum(cv2.GaussianBlur(bent[nearest[0], nearest[1]], (0, 0), SCALE), thin)
        # Pulled tight, a corner is cut off. The steps of an edge are on both sides of the line, but a corner is on one side.
        straight, stepped = edge_distance(line), edge_distance(rounded)
        near = np.float32(np.abs(straight) < SCALE)
        one_side = cv2.GaussianBlur((stepped - straight).clip(-SCALE, SCALE) * near, (0, 0), CORNER_REACH * SCALE)
        one_side = np.abs(one_side) / np.maximum(cv2.GaussianBlur(near, (0, 0), CORNER_REACH * SCALE), 0.02) / SCALE
        corner = cv2.GaussianBlur(np.clip((one_side - CORNER) / CORNER, 0, 1), (0, 0), SCALE)
        bent = np.maximum(bent, corner)
        pointed = edge_distance(np.pad(enlarge_mask(mask, CORNER_BLUR, corners=CORNER_BOOST), SCALE * PAD))
        stepped += (pointed - stepped) * np.clip(corner * 1.5, 0, 1)
        # Mixing the masks would leave something half transparent between the two lines
        distance = straight * (1 - bent) + stepped * bent
        rounded = np.clip(distance * 0.4 + 0.5, 0, 1) * (1 - thin) + rounded * thin
    border = SCALE * PAD
    rounded = rounded[border:-border, border:-border]
    if lips is not None and lips.any():
        # The corners of his mouth are pointy, and only a few pixels wide
        near = np.clip(enlarge(cv2.dilate(lips.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32), 0.7, 'constant') * 1.5, 0, 1)
        rounded += (enlarge_mask(mask, LIP_BLUR, corners=LIP_BOOST) - rounded) * near
    smooth = np.maximum(rounded, lines)
    smooth = np.maximum(smooth, draw_lost(whole, smooth))
    if gaps and has_gaps(whole):
        border, near = 2 * SCALE, np.pad(whole, 2, 'edge')
        lost = draw_lost(~near, np.pad(1 - smooth, border, 'edge'), 0.7, 2, near)
        smooth = np.minimum(smooth, 1 - lost[border:-border, border:-border])
    return smooth


def join_gaps(mask):
    """A narrow gap, such as between his hand and his leg, is often interrupted by a pixel or two which are a mix of both sides.
    Returns Klaymen's mask with the gaps going on there."""
    if not has_gaps(mask):
        return mask
    empty = np.pad(~mask, 2, 'edge').astype(np.uint8)
    narrow = (empty & ~cv2.dilate(cv2.morphologyEx(empty, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), np.ones((3, 3), np.uint8)))[2:-2, 2:-2]
    count, labels, stats, _ = cv2.connectedComponentsWithStats(narrow)
    points = [np.argwhere(labels == i) for i in range(1, count)]
    joined = np.zeros(mask.shape, np.uint8)
    for i, a in enumerate(points):
        for b in points[i + 1:]:
            if max(len(a), len(b)) < 2:
                continue
            distance = np.linalg.norm(a[:, None] - b[None], axis=2)
            if distance.min() < 3.3:
                first, last = np.unravel_index(distance.argmin(), distance.shape)
                cv2.line(joined, a[first][::-1].tolist(), b[last][::-1].tolist(), 1)
    joined = (joined > 0) & mask
    return mask & ~joined if np.count_nonzero(joined) <= 8 else mask  # More than that is only noise


def continue_cut(mask):
    """Adds a border around a mask. Where its box cuts something off, that goes on in the border, or the cut would be rounded off."""
    solid = np.pad(mask, PAD)
    for turn in range(4):
        side = np.rot90(solid, turn)  # A view, so this changes the mask
        first, inner = side[PAD], side[min(PAD + 3, side.shape[0] - PAD - 1)]
        edges = np.flatnonzero(np.diff(np.pad(first, 1).astype(np.int8)))
        for left, right in edges.reshape(-1, 2):
            # Something round gets wider further inside, what's cut off doesn't
            if inner[max(left - 2, 0):right + 2].sum() <= right - left + 1:
                side[:PAD, left:right] = True
        # Single missing pixels in the last row aren't gaps which go on
        gaps = np.flatnonzero(np.diff((~side[0]).astype(np.int8)))
        for left, right in zip(gaps[1::2] + 1, gaps[2::2] + 1):
            if right - left <= 3 and side[PAD + 1, left:right].all():
                side[:PAD, left:right] = True
    return solid


def outline(mask):
    """Turns the pixel steps of an object into smooth lines, like Klaymen's"""
    border = SCALE * PAD
    return smooth_outline(continue_cut(mask))[border:-border, border:-border]


def enlarge(image, blur=0.0, mode='edge'):
    image = np.pad(image, [(PAD, PAD), (PAD, PAD)] + [(0, 0)] * (image.ndim - 2), mode).astype(np.float32)
    if blur:
        image = cv2.GaussianBlur(image, (0, 0), blur)
    image = cv2.resize(image, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
    border = SCALE * PAD
    return image[border:-border, border:-border]


def restore_light(image, original, solid):
    """The model shades him like a round lump, too dark along the outline. That made the flat top of his head a dome.

    Compares the light with the original's, at a scale where the dots of the dithering don't matter. Only the brightness:
    his palette has few dark colors, so his skin turns green in the shadow, and the model repairs that."""
    small = cv2.resize(image, None, fx=1 / SCALE, fy=1 / SCALE, interpolation=cv2.INTER_AREA)
    weight = np.pad(solid, PAD).astype(np.float32)
    error = (original - small).mean(axis=2, keepdims=True)
    error = np.pad(error, ((PAD, PAD), (PAD, PAD), (0, 0))) * weight[..., None]
    error = cv2.GaussianBlur(error, (0, 0), 1)[..., None] / np.maximum(cv2.GaussianBlur(weight, (0, 0), 1), 0.02)[..., None]
    border = SCALE * PAD
    error = cv2.resize(error, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)[border:-border, border:-border]
    return np.clip(image + error[..., None], 0, 255)


def fade_light(image, pixels, colors):
    """Light has no outline, it fades out, and the upscaler makes its lines look like clay. So half of it is the original
    without its dots, and more where it's dim. Returns the new picture and its mask."""
    solid = (pixels > 0).astype(np.float32)

    def original(blur):
        light = enlarge(colors[pixels][..., ::-1] * solid[..., None], blur, 'constant')
        return np.clip(light / np.maximum(enlarge(solid, blur, 'constant'), 0.1)[..., None], 0, 255)

    bright = np.clip((cv2.GaussianBlur(image.max(axis=2), (0, 0), SCALE / 2) - 70) / 110, 0, 1)
    fade = np.clip(distance_transform_edt(np.pad(outline(pixels > 0) > 0.5, 1))[1:-1, 1:-1] / (2 * SCALE), 0, 1).astype(np.float32)
    bright, fade = (n * n * (3 - 2 * n) for n in (bright, fade))
    lines = np.maximum(original(1.0), image * bright[..., None])
    soft = original(0.8)
    soft += 0.8 * (soft - cv2.GaussianBlur(soft, (0, 0), SCALE))
    return (lines + soft) / 2, fade


def draw_sparks(pixels):
    """Sparks are light in a few pixels, which the upscaler joins into a lump of clay. Draws them as light: the dull colors are
    half see-through, the colors run into each other, and the middle is the brightest. Returns the picture and its mask."""
    def spread(values, blur):
        return cv2.GaussianBlur(values.astype(np.float32).repeat(SCALE, 0).repeat(SCALE, 1), (0, 0), blur * SCALE)

    def fade(values):
        values = np.clip(values, 0, 1)
        return values * values * (3 - 2 * values)

    pixels = np.pad(pixels, PAD)
    light, heat, color = np.zeros(pixels.shape, np.float32), np.zeros(pixels.shape, np.float32), np.zeros((*pixels.shape, 3), np.float32)
    for numbers, *values in SPARK_COLORS:
        found = np.isin(pixels, numbers)
        light[found], heat[found], color[found] = values
    # The faintest ones have the color of the light next to them
    nearest = distance_transform_edt(light < 0.5, return_indices=True)[1]
    weight = light ** 1.5
    image = spread(color[nearest[0], nearest[1]] * weight[..., None], 0.6) / np.maximum(spread(weight, 0.6), 1e-3)[..., None]
    middle = 0.85 * fade((spread(heat, 0.9) - 0.38) / 0.35)[..., None]
    image = image * (1 - middle) + np.float32(SPARK_MIDDLE) * middle
    # Large areas get a smooth outline, single sparks stay round
    alpha = np.maximum(fade((spread(light, 0.6) - 0.24) / 0.48), fade(1.35 * spread(light, 0.45)))
    # Light reaches further than the pixels. So everything moves in a little, or the picture's edge would cut it off
    border = SCALE * PAD - SPARK_EDGE
    size = (SCALE * (pixels.shape[1] - 2 * PAD), SCALE * (pixels.shape[0] - 2 * PAD))
    image, alpha = (cv2.resize(a[border:-border, border:-border], size) for a in (image, alpha))
    return image, alpha


def blend_dots(image, alpha, pixels, colors):
    """The upscaler joins single dots into lumps. Makes the picture more see-through where there are fewer dots.
    Returns the new picture and its mask."""
    def spread(values, blur):
        return cv2.GaussianBlur(values.astype(np.float32).repeat(SCALE, 0).repeat(SCALE, 1), (0, 0), blur * SCALE)[border:-border, border:-border]

    def fade(values):
        values = np.clip(values, 0, 1)
        return values * values * (3 - 2 * values)

    border = SCALE * PAD
    pixels = np.pad(pixels, PAD)
    solid = (pixels > 0).astype(np.float32)
    # Dots start and end all the time in both directions, an outline only does it once
    changes = [np.zeros_like(solid), np.zeros_like(solid)]
    changes[0][1:] = np.abs(solid[1:] - solid[:-1])
    changes[1][:, 1:] = np.abs(solid[:, 1:] - solid[:, :-1])
    dots = np.minimum(*(cv2.blur(change, (7, 7)) for change in changes)) > 0.17
    count, labels, stats, _ = cv2.connectedComponentsWithStats(dots.astype(np.uint8))
    large = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] > 120]
    if not large:
        return image, alpha
    area = fade(1.3 * spread(cv2.dilate(np.isin(labels, large).astype(np.uint8), np.ones((9, 3))), 1.2))
    share = spread(solid, 1.6)
    color = spread(colors[pixels][..., ::-1] * solid[..., None], 1.6) / np.maximum(share, 0.01)[..., None]
    normal, soft = alpha * (1 - area), fade((share - 0.06) / 0.88) * area
    return (image * normal[..., None] + color * soft[..., None]) / np.maximum(normal + soft, 0.01)[..., None], normal + soft


def draw_font(pixels, colors):
    """The letters are only a few pixels wide, which the upscaler turns into uneven clay. Draws each with smooth lines in one color."""
    width, height = LETTER_SIZE
    image = np.zeros((pixels.shape[0] * SCALE, pixels.shape[1] * SCALE, 3), np.float32)
    border = 2 * SCALE
    for y, x in itertools.product(range(0, pixels.shape[0], height), range(0, pixels.shape[1], width)):
        letter = colors[pixels[y:y + height, x:x + width]][..., ::-1].astype(np.float32)
        light = letter.max(axis=2)
        inside = light * np.pad(np.ones((light.shape[0], light.shape[1] - 2)), ((0, 0), (1, 1)))  # The next letter may reach into it
        if inside.max() < 24:
            continue
        color = letter[np.unravel_index(inside.argmax(), light.shape)]
        light = np.pad(np.minimum(light / inside.max(), 1), 2)
        # A hole can be a single pixel, which isn't completely dark
        around = np.minimum.reduce([np.roll(light, step, axis) for step in (-1, 1) for axis in (0, 1)])
        light -= 1.5 * np.maximum(around - light, 0)
        light = 2 * light - cv2.GaussianBlur(light, (0, 0), 0.9)
        light = cv2.GaussianBlur(cv2.resize(light, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC), (0, 0), 1.8)
        light = np.clip((light - 0.28) / 0.4, 0, 1)[border:-border, border:-border, None]
        image[y * SCALE:(y + height) * SCALE, x * SCALE:(x + width) * SCALE] = light * light * (3 - 2 * light) * color
    return image


def draw_sign(image, pixels, colors):
    """The triangles around the cannon's screen are light, with a dark outline of only a few pixels, which became dashes.
    Draws it anew with an even width. Returns the new picture and its mask."""
    border = 2 * SCALE
    light = np.pad(brightness(colors[pixels]) * (pixels > 0), 2)
    _, labels, stats, _ = cv2.connectedComponentsWithStats((light > 110).astype(np.uint8))
    frame = labels == 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
    _, outside = cv2.connectedComponents((~frame).astype(np.uint8), connectivity=4)
    triangle = outside != outside[0, 0]
    whole = cv2.dilate(triangle.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))) > 0
    ring = light[whole & ~triangle & (light > 0)]
    dark = np.percentile(ring, 25) if len(ring) else 0
    inner, outer = (outline(mask)[border:-border, border:-border] for mask in (triangle, whole))
    # Next to the outline the light color is mixed with the dark one, continue it from further inside
    inside = distance_transform_edt(np.pad(inner > 0.5, 1, 'edge'))[1:-1, 1:-1]
    nearest = distance_transform_edt(inside <= 1.5 * SCALE, return_indices=True)[1]
    near = np.clip(2.5 - inside / SCALE, 0, 1)[..., None]
    image = image * (1 - near) + cv2.GaussianBlur(image[nearest[0], nearest[1]], (0, 0), 2) * near
    image = image * inner[..., None] + dark * (1 - inner[..., None])
    # Many have nothing in the middle
    return image, np.where(inside > 2 * SCALE, outline(pixels > 0), outer)


def soft_shadow(pixels):
    """Rebuilds a soft shadow. The original has the real shadows from the set, reduced to a few pixels of one color."""
    border = 2 * PAD
    pixels = np.pad(pixels, border)
    shadow = pixels == SHADOW
    if not shadow.any():
        return np.zeros([SCALE * (n - 2 * border) for n in pixels.shape], np.float32)
    solid = (pixels > 0) & ~shadow
    # Continue the shadow behind his feet, so it doesn't fade out in front of them
    closed = cv2.morphologyEx(shadow.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 41), np.uint8)) > 0
    shape = (shadow | (closed & solid)).astype(np.float32)
    # Shadows get softer and lighter further away from what casts them
    distance = np.clip(distance_transform_edt(~solid) / 40, 0, 1).astype(np.float32)
    near = np.clip(1.5 * cv2.GaussianBlur(shape, (0, 0), 1.4, sigmaY=0.75), 0, 1)
    far = np.clip(1.7 * cv2.GaussianBlur(shape, (0, 0), 4.0, sigmaY=1.15), 0, 1)
    alpha = (near * (1 - distance) + far * distance) * (0.85 - 0.25 * distance)
    # The frames are cropped tightly around the shadow, fade it out instead of cutting it off
    width = pixels.shape[1] - 2 * border
    x = np.arange(pixels.shape[1]) - border
    alpha *= np.clip((np.minimum(x, width - 1 - x) + 0.5) / 4, 0, 1)
    alpha = cv2.resize(alpha, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
    border *= SCALE
    return np.clip(alpha, 0, 1)[border:-border, border:-border]


def without_shadow(pixels):
    return np.where(pixels == SHADOW, 0, pixels)


def add_shadow(image, solid, pixels, colors):
    """Puts a picture with this mask in front of its soft shadow. Returns the new picture and its mask."""
    shadow = soft_shadow(pixels) * (1 - solid)
    alpha = solid + shadow
    color = colors[SHADOW][::-1].astype(np.float32)
    return (image * solid[..., None] + color * shadow[..., None]) / np.maximum(alpha, 1e-3)[..., None], alpha


def pack(work, out, item):
    pixels, kind = item['still'][0] if item['still'] else item['pixels'], item['kind']
    colors = item['colors']
    border = SCALE * PAD
    if item['inputs']:
        image = cv2.imread(f"{work}/up/{item['inputs'][0]}.png")[border:-border, border:-border].astype(np.float32)
    height, width = pixels.shape
    if kind == 'font':
        image = draw_font(pixels, colors)
        alpha = np.ones(image.shape[:2], np.float32)
    elif kind in ('room', 'text'):
        alpha = np.ones(image.shape[:2], np.float32)
        if kind == 'text':
            smooth = cv2.resize(colors[pixels][..., ::-1], None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
            image[TEXT_TOP * SCALE:] = smooth[TEXT_TOP * SCALE:]
        if item['room']:
            calm = cv2.imread(calm_path(work, item))[border:-border, border:-border].astype(np.float32)
            weight = find_curls(image, calm, colors[pixels][..., ::-1], item['room'])[..., None]
            image = image * (1 - weight) + calm * weight
    elif kind in ('piece', 'object', 'shadowed', 'dotted'):
        # Pieces may be cut off by their bounding box, don't fade them out there
        solid = (without_shadow(pixels) if kind == 'shadowed' else pixels) > 0
        small = small_parts(solid)
        alpha = outline(solid)
        # Next to the outline the colors are mixed with what's behind the piece, continue the ones from further inside
        solid = np.pad(solid.repeat(SCALE, 0).repeat(SCALE, 1) & (alpha > 0.5), 1, 'edge')
        inside = distance_transform_edt(solid)[1:-1, 1:-1] > SCALE * 0.75
        if inside.any():
            nearest = distance_transform_edt(~inside, return_indices=True)[1]
            smooth = cv2.GaussianBlur(image[nearest[0], nearest[1]], (0, 0), 2)
            image = np.where(inside[..., None], image, smooth * (1 - small[..., None]) + image * small[..., None])
        if kind == 'shadowed':
            image, alpha = add_shadow(image, alpha, pixels, colors)
        elif kind == 'dotted':
            image, alpha = blend_dots(image, alpha, pixels, colors)
    elif kind == 'glow':
        image, alpha = fade_light(image, pixels, colors)
    elif kind == 'sparks':
        image, alpha = draw_sparks(pixels)
    elif kind == 'sign':
        image, alpha = draw_sign(image, pixels, colors)
    elif kind == 'cursor':
        alpha = enlarge_mask(pixels > 0, 0.7)
    elif kind == 'letters':
        # The clay around a letter is never quite the color of the page, so it fades out within the last pixels
        inside = distance_transform_edt(np.pad((pixels > 0).repeat(SCALE, 0).repeat(SCALE, 1), 1, 'edge'))[1:-1, 1:-1]
        alpha = cv2.GaussianBlur(np.clip(inside / (SCALE * LETTER_FADE), 0, 1).astype(np.float32), (0, 0), 2)
    else:
        def finished(name):
            upscaled = cv2.imread(f'{work}/up/{name}.png')[border:-border, border:-border].astype(np.float32)
            return restore_light(upscaled, cv2.imread(f'{work}/in/{name}.png')[PAD:-PAD, PAD:-PAD].astype(np.float32), body(pixels))

        image = finished(item['inputs'][0])
        if item['still']:
            moved = hold_still(item, colors)[2][PAD:-PAD, PAD:-PAD]
            still = finished(item['inputs'][1])
            image = still + (image - still) * np.clip(enlarge(moved), 0, 1)[..., None]
            image = np.clip(add_light(image, enlarge(light_change(item, colors, moved))), 0, 255)
        if item['cut']:
            pixels, image = continue_left(pixels), np.pad(image, ((0, 0), (border, 0), (0, 0)), 'edge')
        a = smooth_outline(join_gaps(body(pixels, keep_corners=True)), find_lips(pixels, colors), gaps=True)
        image, alpha = add_shadow(image, a, pixels, colors)
        if item['cut']:
            image, alpha = image[:, border:], alpha[:, border:]
    bgra = np.dstack([image, alpha * 255]).clip(0, 255).round().astype(np.uint8)
    bgra[bgra[..., 3] == 0] = 0
    folder = f'{work}/klaymen' if kind == 'klaymen' else out
    write_art(f"{folder}/{item['name']}", bgra)


def lines_of(image):
    light = brightness(image)
    return light - cv2.GaussianBlur(light, (0, 0), 5)


def shuffle(image, seed):
    """Lets half of the pixels swap places with a neighbor. That keeps the colors, but the dots are different ones."""
    across, start = seed & 1, seed >> 1 & 1
    image = image.transpose(1, 0, 2) if across else image
    end = start + (image.shape[1] - start) // 2 * 2
    left, right = image[:, start:end:2], image[:, start + 1:end:2]
    swap = np.random.RandomState(seed).rand(*left.shape[:2], 1) < 0.5
    result = image.copy()
    result[:, start:end:2], result[:, start + 1:end:2] = np.where(swap, right, left), np.where(swap, left, right)
    return np.ascontiguousarray(result.transpose(1, 0, 2) if across else result)


def shuffled(image, room):
    """Several versions of a room with other dots. What the upscaler makes out of the dots is different in each of them, what's
    really there is the same."""
    result = []
    for seed in range(SHUFFLES):
        version = shuffle(image, seed)
        if room in (RIPPLES, STRIPES):  # Regular patterns need more of it
            version = shuffle(shuffle(version, seed + 1), seed + SHUFFLES + 2)
        result.append(version)
    return result


def find_curls(image, calm, original, room):
    """Where a room gets replaced with the average of the shuffled versions, 0 to 1. Creases and outlines are kept."""
    height, width = image.shape[:2]
    y, x = np.mgrid[0:height, 0:width].astype(np.float32) / SCALE
    area = np.zeros((height, width), np.float32)
    for left, top in CURLS.get(room, ()):
        area = np.maximum(area, np.clip((1 - np.hypot((x - left) / CURLS_SIZE[0], (y - top) / CURLS_SIZE[1])) * 4, 0, 1))
    light = cv2.resize(cv2.GaussianBlur(brightness(original), (0, 0), 5), (width, height))
    own, real = lines_of(image), lines_of(calm)
    change = cv2.GaussianBlur(np.clip(np.abs(own - real) - 1.2, 0, None), (0, 0), 5) / (light + 25) * 100
    change = cv2.GaussianBlur(cv2.dilate(np.clip((change - 0.9) / 1.1, 0, 1), ellipse(9)), (0, 0), 4)
    keep = np.clip(cv2.GaussianBlur(np.abs(real), (0, 0), 2.5) / (0.05 * light + 2) - 1, 0, 1)
    weight = area * change * (1 - keep)
    weight[weight < 0.02] = 0
    if room == RIPPLES:
        weight = np.maximum(weight, find_ripples(image, original))
    elif room == STRIPES:
        weight = np.maximum(weight, find_stripes(original))
    return weight


def find_ripples(image, original):
    """They change a lot from row to row, but hardly from column to column. Stars are kept."""
    fine = lines_of(image)
    down, across = (cv2.GaussianBlur(np.abs(np.roll(fine, 3, axis) - np.roll(fine, -3, axis)), (0, 0), 7) for axis in (0, 1))
    ripples = np.clip((down - 0.45) / 0.35, 0, 1) * np.clip((down / (across + 0.15) - 1.7) / 0.6, 0, 1)
    ripples[RIPPLES_AREA[1] * SCALE:] = 0
    ripples[:, RIPPLES_AREA[0] * SCALE:] = 0
    ripples = cv2.GaussianBlur(cv2.dilate(ripples, np.ones((21, 21))), (0, 0), 7)
    light = brightness(original)
    around = cv2.medianBlur(light.round().astype(np.uint8), 5).astype(np.float32)
    stars = cv2.dilate(((light - around > 22) & (light - around > 0.6 * around)).astype(np.float32), np.ones((3, 3)))
    stars = cv2.resize(stars, None, fx=SCALE, fy=SCALE) > 0.3
    return ripples * (1 - cv2.GaussianBlur(stars.astype(np.float32), (0, 0), 2.5))


def find_stripes(original):
    dark = np.any([(original[..., ::-1] == color).all(axis=2) for color in STRIPE_COLORS], axis=0)
    dark = (cv2.blur(dark.astype(np.float32), (7, 7)) > 0.97).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(dark)
    dark = (stats[:, cv2.CC_STAT_AREA] > 300)[labels] & (labels > 0)
    return cv2.GaussianBlur(cv2.resize(dark.astype(np.float32), None, fx=SCALE, fy=SCALE), (0, 0), 4)


def write_art(path, bgra):
    """Writes a picture and adds the ending of its format to the path.

    JPEG makes rooms five times smaller than PNG, without a visible difference. Everything else is stored exactly: JPEG has no
    transparency, and small pictures without it are often frames of an animation, which could flicker."""
    height, width = bgra.shape[:2]
    if width * height >= JPEG_SIZE * SCALE ** 2 and (bgra[..., 3] == 255).all():
        ending, options = '.jpg', [cv2.IMWRITE_JPEG_QUALITY, 95, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
        bgra = bgra[..., :3]
    else:
        # Almost as small as with the slower settings
        ending, options = '.png', [cv2.IMWRITE_PNG_COMPRESSION, 1, cv2.IMWRITE_PNG_STRATEGY, cv2.IMWRITE_PNG_STRATEGY_RLE]
    data = cv2.imencode(ending, bgra, options)[1]
    # Never leaves half a picture behind when it's stopped
    with open(path + '.part', 'wb') as f:
        f.write(data)
    os.replace(path + '.part', path + ending)
    other = path + ('.jpg' if ending == '.png' else '.png')
    if os.path.exists(other):
        os.remove(other)


def read_art(path):
    """path: without the ending"""
    path += '.png' if os.path.exists(path + '.png') else '.jpg'
    picture = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
    return picture if picture.shape[2] == 4 else cv2.cvtColor(picture, cv2.COLOR_BGR2BGRA)


class Steady:
    """Finds the parts of an animation which don't change, and averages them. The upscaler draws them differently every time.

    Only what looks the same in all frames in between is averaged. So nothing is frozen, and slow movements stay smooth."""

    def __init__(self, colors, frames):
        """frames: (pixels, x, y, name, weight)"""
        self.frames, self.cache = frames, {}
        self.left, self.top = min(f[1] for f in frames) - PAD, min(f[2] for f in frames) - PAD
        size = (max(f[2] + f[0].shape[0] for f in frames) + PAD - self.top, max(f[1] + f[0].shape[1] for f in frames) + PAD - self.left)
        self.solid, self.light, self.images, self.masks, self.shadows = [], [], [], [], []
        for pixels, x, y, *_ in frames:
            whole = np.zeros(size, np.uint8)
            whole[y - self.top:y - self.top + pixels.shape[0], x - self.left:x - self.left + pixels.shape[1]] = pixels
            image = colors[whole][..., ::-1].astype(np.float32)
            self.images.append(image)
            self.solid.append(body(whole))
            self.light.append(brightness(image))
            self.masks.append(cv2.GaussianBlur(self.solid[-1].astype(np.float32), (0, 0), 2.5))
            self.shadows.append(cv2.GaussianBlur((whole == SHADOW).astype(np.float32), (0, 0), 2))

    def same(self, a, b):
        """Returns where two frames show the same, 0 to 1. The limits are above what the dots of the dithering change."""
        key = min(a, b), max(a, b)
        if key not in self.cache:
            both = (self.solid[a] & self.solid[b]).astype(np.float32)
            weight = cv2.GaussianBlur(both, (0, 0), 2.5)
            color = np.abs(cv2.GaussianBlur((self.images[a] - self.images[b]) * both[..., None], (0, 0), 2.5)).max(axis=2)
            color = color / np.maximum(weight, 0.25) * (weight > 0.05)
            change = np.maximum((color - 3.5) / 3, (np.abs(self.masks[a] - self.masks[b]) - 0.055) / 0.045)
            change = np.clip(np.maximum(change, (np.abs(self.shadows[a] - self.shadows[b]) - 0.1) / 0.1), 0, 1)
            change = cv2.dilate(change, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
            if len(self.cache) > REACH ** 2 * 4:
                del self.cache[next(iter(self.cache))]
            self.cache[key] = 1 - np.clip(cv2.GaussianBlur(change, (0, 0), 1.5), 0, 1)
        return self.cache[key]

    def still_part(self, a, b):
        solid = self.solid[a] | self.solid[b]
        return float(self.same(a, b)[solid].mean()) if solid.any() else 0.0

    def similar(self, frame, loop):
        """Returns the frames to average with this one, and how much each counts at every pixel"""
        count = len(self.frames)
        found = [(frame, np.ones(self.solid[0].shape, np.float32))]
        for step in (-1, 1):
            still = found[0][1]
            for distance in range(1, min(REACH, (count - 1) // 2 if loop else count) + 1):
                other = frame + step * distance
                if loop:
                    other %= count
                elif not 0 <= other < count:
                    break
                still = np.minimum(still, self.same(frame, other))
                weight = np.clip((still - 0.3) / 0.7, 0, 1)
                if not weight[self.solid[frame] | self.solid[other]].any():
                    break
                found.append((other, weight))
        return [(other, weight * self.frames[other][4]) for other, weight in found]

    def light_change(self, frame, similar):
        total, light = np.zeros_like(self.light[0]), np.zeros_like(self.light[0])
        for other, weight in similar:
            weight = weight * self.solid[other]
            light += self.light[other] * weight
            total += weight
        still = np.clip((total - self.frames[frame][4]) / 2, 0, 1) * self.solid[frame]
        change = soften_light(self.light[frame] - light / np.maximum(total, 1e-3), still)
        edge = np.clip(cv2.GaussianBlur(still.astype(np.float32), (0, 0), LIGHT_BLUR) * 1.5, 0, 1)
        return strengthen_light(change, still > 0.5) * edge

    def average(self, frame, loop, read):
        """Returns the finished picture of a frame. read: returns the upscaled picture for a name"""
        pixels, x, y, name, _ = self.frames[frame]
        similar = self.similar(frame, loop)
        if len(similar) == 1:
            return read(name)
        height, width = pixels.shape

        def part(values):  # The part of this frame, enlarged
            top, left = y - self.top, x - self.left
            border = SCALE * PAD
            values = values[top - PAD:top + height + PAD, left - PAD:left + width + PAD]
            return cv2.resize(values, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_LINEAR)[border:-border, border:-border]

        total, weights = np.zeros((height * SCALE, width * SCALE, 4), np.float32), np.zeros((height * SCALE, width * SCALE), np.float32)
        for other, weight in similar:
            weight = part(weight)
            weights += weight
            other_pixels, other_x, other_y, other_name, _ = self.frames[other]
            dx, dy = other_x - x, other_y - y
            x0, x1 = max(0, dx) * SCALE, min(width, dx + other_pixels.shape[1]) * SCALE
            y0, y1 = max(0, dy) * SCALE, min(height, dy + other_pixels.shape[0]) * SCALE
            if x0 >= x1 or y0 >= y1:
                continue
            image = read(other_name)[y0 - dy * SCALE:y1 - dy * SCALE, x0 - dx * SCALE:x1 - dx * SCALE].astype(np.float32)
            image[..., :3] *= image[..., 3:] / 255
            total[y0:y1, x0:x1] += image * weight[y0:y1, x0:x1, None]
        total /= weights[..., None]
        image = total[..., :3] / np.maximum(total[..., 3:] / 255, 1e-3)
        image = add_light(image, part(self.light_change(frame, similar)))
        bgra = np.dstack([image, total[..., 3]]).clip(0, 255).round().astype(np.uint8)
        bgra[bgra[..., 3] == 0] = 0
        return bgra


def between(values, low, high):
    return np.clip((values - low) / (high - low), 0, 1)


def ellipse(size):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def largest(change):
    """Returns the largest change of the three colors. Much faster than NumPy's max."""
    blue, green, red = cv2.split(cv2.absdiff(change, 0.0))
    return cv2.max(cv2.max(blue, green), red)


def find_lips(pixels, colors):
    """Returns the mask of his lips, which are a brighter red than his shirt"""
    image = colors[pixels].astype(int)
    red = (pixels > 0) & (image[..., 0] - image[..., 1] > 85)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(red.astype(np.uint8))
    return (stats[:, cv2.CC_STAT_AREA] >= 12)[labels] & red


def find_eyes(image):
    """Finds small dark spots with light skin around them, with some space around them. For pictures of half the size."""
    light = cv2.GaussianBlur(brightness(image), (0, 0), 0.7)
    around = cv2.morphologyEx(light, cv2.MORPH_CLOSE, ellipse(17))
    red = cv2.dilate((image[..., 2] - image[..., 1] > 70).astype(np.uint8), np.ones((3, 3), np.uint8))
    spots = ((around - light > 30) & (around > 95) & (red == 0)).astype(np.uint8)
    return cv2.dilate(cv2.morphologyEx(spots, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), ellipse(15)).astype(np.float32)


class Moving:
    """Follows the parts of an animation which move, and averages their fine detail. The upscaler draws it differently every time.

    Light, shading and outline stay those of each picture. Fast movements can't be followed, those stay as they are.
    The movement is measured at half the size of the finished pictures."""

    def __init__(self, colors, frames, pictures):
        """frames: (pixels, x, y, ...), pictures: the finished pictures"""
        self.palette, self.frames, self.pictures = colors, frames, pictures
        self.left, self.top = min(f[1] for f in frames) - PAD, min(f[2] for f in frames) - PAD
        size = (max(f[2] + f[0].shape[0] for f in frames) + PAD - self.top, max(f[1] + f[0].shape[1] for f in frames) + PAD - self.left)
        self.y, self.x = np.mgrid[0:size[0] * 2, 0:size[1] * 2].astype(np.float32)
        self.colors, self.traces, images = {}, {}, []
        for (pixels, x, y, *_), picture in zip(frames, pictures):
            x, y = x - self.left, y - self.top
            alpha = picture[..., 3:].astype(np.float32) / 255
            image = cv2.resize(picture[..., :3] * alpha + BACKGROUND * (1 - alpha), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            images.append(np.full((*self.x.shape, 3), BACKGROUND.astype(np.uint8)))
            images[-1][y * 2:y * 2 + image.shape[0], x * 2:x * 2 + image.shape[1]] = image.round()
        self.tracker = tracking.Tracker(images)

    def original(self, frame):
        """Returns the original's colors and where he is, a bit blurred"""
        if frame not in self.colors:
            pixels, x, y, *_ = self.frames[frame]
            x, y = x - self.left, y - self.top
            whole = np.zeros((self.x.shape[0] // 2, self.x.shape[1] // 2), np.uint8)
            whole[y:y + pixels.shape[0], x:x + pixels.shape[1]] = pixels
            solid = body(whole).astype(np.float32)
            weight = cv2.GaussianBlur(solid, (0, 0), 1.2)
            color = self.palette[whole][..., ::-1].astype(np.float32) * solid[..., None]
            color = cv2.GaussianBlur(color, (0, 0), 1.2) / np.maximum(weight, 0.1)[..., None]
            self.colors[frame] = cv2.resize(np.dstack([color, weight]), None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
        return self.colors[frame]

    def pull(self, frame, x, y, image, method):
        """Returns another frame's picture with everything moved to where it is in this one. x, y: in the finished size"""
        left, top = (self.frames[frame][1] - self.left) * SCALE, (self.frames[frame][2] - self.top) * SCALE
        return cv2.remap(image, x - left, y - top, method, borderMode=cv2.BORDER_CONSTANT)

    def trace(self, a, b):
        """Returns where every pixel of frame a is in frame b, and how far that can be trusted, 0 to 1"""
        if (a, b) not in self.traces:
            x, y, back_x, back_y = (n.astype(np.float32) for n in self.tracker.step(a, b))
            there, here = cv2.remap(self.original(b), x, y, cv2.INTER_LINEAR), self.original(a)
            both = np.minimum(here[..., 3], there[..., 3])
            change = (here[..., :3] - there[..., :3]) * both[..., None]
            light = cv2.GaussianBlur(change, (0, 0), 6) / np.maximum(cv2.GaussianBlur(both, (0, 0), 6), 0.05)[..., None]
            detail = largest(change - light * both[..., None])
            solid = self.pull(b, x * 2 + 0.5, y * 2 + 0.5, (self.pictures[b][..., 3] > 250).astype(np.float32), cv2.INTER_LINEAR)
            wrong = np.maximum.reduce([
                between(cv2.GaussianBlur(detail, (0, 0), 1), 7.7, 14), between(largest(light), 21, 35),
                between(self.tracker.way_back(x, y, back_x, back_y), 0.5, 1),
                between(np.abs(here[..., 3] - there[..., 3]), 0.15, 0.3), 1 - between(solid, 0.9, 1)]).astype(np.float32)
            wrong = cv2.GaussianBlur(cv2.dilate(wrong, np.ones((3, 3), np.uint8)), (0, 0), 1.2)
            self.traces[a, b] = x, y, np.clip(1 - wrong * 1.1, 0, 1)
        return self.traces[a, b]

    def average(self, frame):
        """Returns the finished picture of a frame"""
        pixels, x, y, *_ = self.frames[frame]
        picture = self.pictures[frame]
        own = picture[..., :3].astype(np.float32)
        height, width = picture.shape[:2]
        top, left = (y - self.top) * 2, (x - self.left) * 2

        def part(values):  # The part of this frame
            return values[top:top + height // 2, left:left + width // 2]

        def enlarged(values):
            values = values[top - 2:top + height // 2 + 2, left - 2:left + width // 2 + 2]
            return cv2.resize(values, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)[4:-4, 4:-4]

        def half(values):
            return cv2.resize(values, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)

        def double(values):
            return cv2.resize(values, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)

        total, weights, eyes = np.zeros_like(own), np.ones(own.shape[:2], np.float32), None
        for step in (-1, 1):
            trust = part(np.ones_like(self.x)) * half((picture[..., 3] > 0).astype(np.float32))
            for other in range(frame + step, frame + step * (MOVE_REACH + 1), step):
                if not 0 <= other < len(self.frames):
                    break
                to_x, to_y, trusted = self.trace(frame, other)
                trust = np.minimum(trust, part(trusted))
                if trust.max() < 0.05:
                    break
                pulled = self.pull(other, enlarged(to_x) * 2 + 0.5, enlarged(to_y) * 2 + 0.5, self.pictures[other][..., :3], cv2.INTER_CUBIC)
                change = pulled.astype(np.float32) - own
                light = cv2.GaussianBlur(half(change) * trust[..., None], (0, 0), 4)
                change -= double(light / np.maximum(cv2.GaussianBlur(trust, (0, 0), 4), 0.02)[..., None])
                # Eyes which close aren't a movement, and nothing may be mixed with what was behind it
                if eyes is None:
                    eyes = find_eyes(half(own))
                strong = cv2.GaussianBlur(half(largest(change)) * np.minimum(1, trust * 2), (0, 0), 1)
                near_eyes = np.maximum(eyes, find_eyes(half(np.clip(own + change, 0, 255))))
                different = np.maximum(cv2.dilate(between(strong, 11, 17.6) * near_eyes, ellipse(17)),
                                       cv2.dilate(between(strong, 22, 35.2), ellipse(9)))
                weight = double(trust * (1 - np.clip(cv2.GaussianBlur(different, (0, 0), 1.5) * 1.2, 0, 1)))
                total += change * weight[..., None]
                weights += weight
        self.tracker.forget(frame - MOVE_REACH)
        for key in [key for key in self.traces if min(key) < frame - MOVE_REACH]:
            del self.traces[key]
        self.colors.pop(frame - MOVE_REACH, None)
        if eyes is None:
            return picture
        image = np.clip(own + total / weights[..., None], 0, 255).round().astype(np.uint8)
        image[picture[..., 3] == 0] = 0
        return np.dstack([image, picture[..., 3]])


def follow_movement(colors, frames, pictures, length=24):
    """Averages an animation along its movement, in stretches which overlap. He walks far in some, that would need a lot of memory."""
    result = []
    for start in range(0, len(frames), length):
        first, last = max(0, start - MOVE_REACH), start + length + MOVE_REACH
        moving = Moving(colors, frames[first:last], pictures[first:last])
        result += [moving.average(i - first) for i in range(start, min(start + length, len(frames)))]
    return result


def finish_animation(work, out, colors, standing, animation):
    """Writes the finished pictures of one of Klaymen's animations and returns their names.

    standing: the animations in which he stands still. Most others start or end like one of them, so that nothing jumps."""
    cv2.setNumThreads(1)
    read = functools.lru_cache(maxsize=2 * REACH + 20)(lambda name: read_art(f'{work}/klaymen/{name}'))

    def similar_standing(frame):
        best, found = 0.3, []
        for frames in standing:
            part = Steady(colors, [frame, frames[0]]).still_part(0, 1)
            if part > best:
                best, found = part, frames
        return found

    if any(animation[0][3] == frames[0][3] for frames in standing) or len(animation) < 2:
        pictures = [read(frame[3]) for frame in animation]
    else:
        before, after = similar_standing(animation[0]), similar_standing(animation[-1])
        steady = Steady(colors, before + animation + after)
        parts = [steady.still_part(i - 1, i) for i in range(1, len(animation))]
        loop = not before and not after and steady.still_part(len(animation) - 1, 0) >= np.median(parts)
        pictures = [steady.average(len(before) + i, loop, read) for i in range(len(animation))]
        pictures = follow_movement(colors, animation, pictures)
    names = []
    for picture in pictures:
        names.append(hashlib.md5(picture.tobytes() + repr(picture.shape).encode()).hexdigest()[:16])
        write_art(f'{out}/{names[-1]}', picture)
    return names


def fade_out(out, frames, names):
    """Things which fade out by losing pixels become loose sticks. Draws them complete like in the earlier frames instead,
    as see-through as the share of the pixels which are left. Returns the new names of the pictures."""
    def parts(pixels):
        count, labels = cv2.connectedComponents(cv2.dilate((pixels > 0).astype(np.uint8), np.ones((9, 9), np.uint8)))
        for i in range(1, count):
            part = np.where(labels == i, pixels, 0)
            x, y, width, height = cv2.boundingRect((part > 0).astype(np.uint8))
            yield x, y, part[y:y + height, x:x + width]

    def find(part, whole):
        """Returns where in the whole thing this could be what's left of it"""
        rows, columns = np.nonzero(part)
        for y in range(whole.shape[0] - part.shape[0] + 1):
            for x in range(whole.shape[1] - part.shape[1] + 1):
                if (whole[rows + y, columns + x] == part[rows, columns]).all():
                    return x, y

    margin = 3  # The outline can be further outside than the pixels
    complete, result = [], []
    for pixels, name in zip(frames, names):
        found = []
        for x, y, part in parts(pixels):
            count = np.count_nonzero(part)
            for whole, whole_count, art in complete:
                place = find(part, whole) if whole_count > count else None
                if place:
                    found.append((x - place[0], y - place[1], art, count / whole_count))
                    break
            else:
                art = np.pad(read_art(f'{out}/{name}'), ((margin * SCALE,) * 2, (margin * SCALE,) * 2, (0, 0)))
                art = art[y * SCALE:(y + part.shape[0] + 2 * margin) * SCALE, x * SCALE:(x + part.shape[1] + 2 * margin) * SCALE]
                complete.append((part, count, art))
                found.append((x, y, art, 1))
        if any(share < 1 for *_, share in found):
            height, width = pixels.shape
            border = SCALE * (margin + 40)
            picture = np.zeros((height * SCALE + 2 * border, width * SCALE + 2 * border, 4), np.float32)
            for x, y, art, share in found:
                top, left = border + (y - margin) * SCALE, border + (x - margin) * SCALE
                place = picture[top:top + art.shape[0], left:left + art.shape[1]]
                art = art * np.float32([1, 1, 1, share])
                np.copyto(place, art, where=art[..., 3:] > place[..., 3:])
            # They can be larger than the picture now, which would cut them off
            edge = np.ones(picture.shape[:2], np.float32)
            for turned, mask in ((picture, edge), (picture[::-1], edge[::-1]), (picture.swapaxes(0, 1), edge.T), (picture.swapaxes(0, 1)[::-1], edge.T[::-1])):
                if turned[:border, :, 3].any():
                    mask[border:border + 2 * SCALE] *= (np.arange(2 * SCALE, dtype=np.float32)[:, None] + 0.5) / (2 * SCALE)
            picture[..., 3] *= edge
            picture = picture[border:-border, border:-border].round().astype(np.uint8)
            picture[picture[..., 3] == 0] = 0
            name = hashlib.md5(picture.tobytes() + repr(picture.shape).encode()).hexdigest()[:16]
            write_art(f'{out}/{name}', picture)
        result.append(name)
    return result


def room_pieces(game, colors):
    """Yields (hash, frame, pixels, context). The context is the piece in its place in the room, with a border."""
    behind = blb.bitmap(game.load(ROOM)[1])[0]
    for file_hash, x, y, flipped in PIECES:
        data = game.load(file_hash)[1]
        if x is None:
            frames = [(*struct.unpack_from('<hh', data, 6), blb.bitmap(data)[0])]
        else:
            frames = []
            for (dx, dy), pixels in zip(blb.frame_offsets(data, file_hash), blb.animation(data, file_hash)):
                left = x - dx - pixels.shape[1] + 1 if flipped else x + dx
                frames.append((left, y + dy, pixels[:, ::-1] if flipped else pixels))
        first = None
        for frame, (left, top, pixels) in enumerate(frames):
            room = np.pad(behind, 256, 'edge')
            height, width = pixels.shape
            area = room[top + 256:top + 256 + height, left + 256:left + 256 + width]
            area[pixels > 0] = pixels[pixels > 0]
            if first is None:
                first = room[256:-256, 256:-256].copy()
            # Now what's around the room is mirrored with the piece in it
            room = np.pad(room[256:-256, 256:-256], 256, 'reflect')
            area = room[top + 256:top + 256 + height, left + 256:left + 256 + width]
            area[pixels > 0] = pixels[pixels > 0]
            context = room[top + 256 - PAD:top + 256 + height + PAD, left + 256 - PAD:left + 256 + width + PAD]
            if flipped:
                context, pixels = context[:, ::-1], pixels[:, ::-1]
            yield file_hash, frame, pixels.copy(), np.ascontiguousarray(colors[context][..., ::-1])
        if file_hash not in TEMPORARY:
            behind = first


def place_piece(room, pixels, left, top, colors):
    """Returns the piece in its place in the room, with a border"""
    height, width = pixels.shape
    room = room.copy()
    room[top:top + height, left:left + width][pixels > 0] = pixels[pixels > 0]
    area = add_border(room)[top:top + height + 2 * PAD, left:left + width + 2 * PAD]
    return np.ascontiguousarray(colors[area][..., ::-1])


def place_letters(page, pixels, colors, left, top, right, bottom):
    """Returns the letters on the even part of their page, which is mirrored until it's large enough"""
    height, width = pixels.shape
    part = page[top:bottom, left:right]
    part = np.pad(part, ((0, max(0, height - part.shape[0])), (0, max(0, width - part.shape[1]))), 'symmetric')
    return place_piece(part[:height, :width], pixels, 0, 0, colors)


@functools.lru_cache(None)
def cursors():
    """Collects the mouse cursors from the engine's code"""
    found = set()
    for path in glob.glob(f'{ENGINE}/**/*.cpp', recursive=True):
        with open(path, errors='replace') as f:
            found |= {int(h, 16) for h in re.findall(r'insert\w*Mouse\((0x[0-9A-Fa-f]+)', f.read())}
    return found


@functools.lru_cache(None)
def signs():
    """Collects the triangles around the cannon's screen from the engine's code"""
    with open(f'{ENGINE}/modules/module3000_sprites.cpp', errors='replace') as f:
        code = f.read()
    lists = re.findall(r'SymbolArrowFileHashes\d\[\] = \{(.*?)\}', code, re.DOTALL)
    lists += re.findall(r'AsScene3009\w+Indicator::AsScene3009\w+Indicator.*?createSurface1\((.*?),', code, re.DOTALL)
    return {int(h, 16) for h in re.findall(r'0x[0-9A-Fa-f]+', ' '.join(lists))}


def upscale(work, args, model, keys, kind='png'):
    todo = [k for k in keys if not os.path.exists(f'{work}/up/{k}.{kind}')]
    batch, result = f'{work}/batch', f'{work}/batch-out'
    # In batches, the upscaler slows down badly when it runs out of video memory
    for i in range(0, len(todo), 400):
        for folder in (batch, result):
            shutil.rmtree(folder, ignore_errors=True)
            os.makedirs(folder)
        for k in todo[i:i + 400]:
            shutil.copy(f'{work}/in/{k}.png', batch)
        subprocess.run([args.upscaler, '-i', batch, '-o', result, '-n', model, '-m', args.models,
                        '-s', str(SCALE), '-t', '1024', '-j', '1:1:4', '-f', kind], check=True, stderr=subprocess.DEVNULL)
        if len(os.listdir(result)) < len(todo[i:i + 400]):
            sys.exit('The upscaler failed, does this computer have a graphics card with Vulkan?')
        for path in glob.glob(f'{result}/*.{kind}'):
            shutil.move(path, f'{work}/up/{os.path.basename(path)}')
        print(f'Upscaled {min(i + 400, len(todo))} of {len(todo)}', flush=True)
    for folder in (batch, result):
        shutil.rmtree(folder, ignore_errors=True)


def shuffled_names(item):
    return [f"{item['inputs'][0]}-{seed}" for seed in range(SHUFFLES)]


def write_shuffled(work, item):
    image = cv2.imread(f"{work}/in/{item['inputs'][0]}.png")
    for name, version in zip(shuffled_names(item), shuffled(image, item['room'])):
        cv2.imwrite(f'{work}/in/{name}.png', version, [cv2.IMWRITE_PNG_COMPRESSION, 1])


def average_shuffled(work, item):
    """Only the average is kept, the versions are large"""
    names = shuffled_names(item)
    average = sum(cv2.imread(f'{work}/up/{name}.png').astype(np.float32) for name in names) / SHUFFLES
    cv2.imwrite(calm_path(work, item), average.round().astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 1])
    for name in names:
        os.remove(f'{work}/in/{name}.png')
        os.remove(f'{work}/up/{name}.png')


def calm_path(work, item):
    return f"{work}/up/{item['inputs'][0]}-calm.png"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--game', required=True, help='folder with the .blb files')
    parser.add_argument('--upscaler', required=True, help='path to realesrgan-ncnn-vulkan')
    parser.add_argument('--models', default=os.path.join(ROOT, 'models'), help='folder with the model')
    parser.add_argument('--model', default='neverhood-x4')
    parser.add_argument('--work', default=os.path.join(ROOT, 'work'))
    parser.add_argument('--out', default=os.path.join(ROOT, 'hd'))
    parser.add_argument('--everything', action='store_true', help='also create a rough version of the rest of the game')
    args = parser.parse_args()
    args.upscaler, args.models, work, out = map(os.path.abspath, (args.upscaler, args.models, args.work, args.out))
    for folder in (f'{work}/in', f'{work}/up', f'{work}/klaymen', out):
        os.makedirs(folder, exist_ok=True)

    game = blb.Game(args.game)
    colors = blb.bitmap(game.load(ROOM)[1])[1].copy()
    # Characters have no dithering, so they can have their own model
    characters = args.model + '-characters'
    if not os.path.exists(os.path.join(args.models, characters + '.bin')):
        characters = args.model
    contents = {}
    for model in {args.model, characters}:
        with open(os.path.join(args.models, model + '.bin'), 'rb') as f:
            contents[model] = hashlib.md5(f.read()).hexdigest()  # Part of the cache key, a retrained model may have the same name
    items, index, palettes = {}, [], [colors.tobytes()]

    def add_line(file_hash, frame, name, own=colors):
        """The number of the palette is only needed if it isn't the first room's"""
        if own.tobytes() not in palettes:
            palettes.append(own.tobytes())
        number = palettes.index(own.tobytes())
        index.append(f'{file_hash:08X} {frame} {name}' + (f' {number}' if number else ''))

    def add(file_hash, frame, pixels, kind, context=None, still=(), own=colors, room=None):
        content = pixels.tobytes() + repr((pixels.shape, kind)).encode()
        if context is not None:
            content += context.tobytes()
        content += b''.join(p.tobytes() for p in still)
        cut = kind == 'klaymen' and is_cut_off(file_hash, pixels)
        content += b'cut' * cut
        if own.tobytes() != palettes[0]:
            content += own.tobytes()
        name = hashlib.md5(content).hexdigest()[:16]
        model = characters if kind == 'klaymen' else args.model
        items.setdefault(name, dict(name=name, pixels=pixels, colors=own, kind=kind, context=context, still=still, cut=cut, room=room, upscaler=model, model=contents[model]))
        if kind != 'klaymen':
            add_line(file_hash, frame, name, own)
        return name

    add(ROOM, 0, blb.bitmap(game.load(ROOM)[1])[0], 'room')
    add(CURSOR, 0, blb.bitmap(game.load(CURSOR)[1])[0], 'cursor')
    for file_hash, frame, pixels, context in room_pieces(game, colors):
        add(file_hash, frame, pixels, 'piece', context)
    still, animations = {}, {}
    for group in STILL:
        frames = blb.animation(game.load(group[0])[1], group[0])
        still.update(dict.fromkeys(group, frames))
    for file_hash in klaymen_animations():
        if file_hash in game.entries and file_hash not in [p[0] for p in PIECES]:
            data = game.load(file_hash)[1]
            frames = zip(blb.animation(data, file_hash), blb.frame_positions(data, file_hash))
            animations[file_hash] = [(pixels, x, y, add(file_hash, frame, pixels, 'klaymen', still=still.get(file_hash, ())), 1)
                                     for frame, (pixels, (x, y)) in enumerate(frames)]
    standing = [[(*frame[:4], STILL_WEIGHT) for frame in animations[group[0]]] for group in STILL if group[0] in animations]

    own_colors = {}
    if args.everything:
        done = {int(line.split()[0], 16) for line in index} | animations.keys()
        with ProcessPoolExecutor(5, initializer=rooms.share, initargs=(args.game, ENGINE)) as pool:
            files = [h for h, (_, entry) in game.entries.items() if entry[0] in (rooms.BITMAP, rooms.ANIMATION) and entry[1] != blb.ALIAS]
            for names, frame, pixels, own, kind, room, position in itertools.chain(*pool.map(rooms.look_at, files, chunksize=8)):
                names = [h for h in names if h not in done]
                if not names:
                    continue
                menus = {name: menu for menu, parts in SAVE_MENUS.items() for name in parts if name in names}
                if menus:  # Two of the menus share some of these
                    for name in names:
                        menu = blb.bitmap(game.load(menus[name])[1])[1] if name in menus else own
                        add(name, frame, pixels, 'font' if name in FONTS else kind, own=menu)
                    continue
                context = None
                if set(names) & cursors():
                    kind = 'cursor'
                elif set(names) & signs():
                    kind = 'sign'
                elif set(names) & set(SPARKS):
                    kind = 'sparks'
                elif set(names) & set(DOTTED):
                    kind = 'dotted'
                elif names[0] in LETTERS:
                    kind, (page, *part) = 'letters', LETTERS[names[0]]
                    context = place_letters(blb.bitmap(game.load(page)[1])[0], pixels, own, *part)
                elif TEXT in names:
                    kind = 'text'
                elif room:
                    context = place_piece(blb.bitmap(game.load(room)[1])[0], pixels, *position, own)
                if kind == 'klaymen':  # His colors are the same in every room, the last one is for highlights
                    own = np.concatenate([own[:1], colors[1:SHADOW + 1], own[SHADOW + 1:-1], colors[-1:]])
                    pixels = usual_fringe(pixels, own, colors)
                elif kind == 'shadowed' and tuple(own[SHADOW]) == SHADOW_PLACEHOLDER:
                    own = own.copy()
                    own[SHADOW] = colors[SHADOW]
                curls = next((h for h in names if h in CURLS or h == RIPPLES), None) if kind == 'room' else None
                name = add(names[0], frame, pixels, kind, context, own=own, room=curls)
                if kind == 'klaymen':
                    animations.setdefault(names[0], []).append((pixels, *position, name, 1))
                    own_colors[names[0]] = own
                else:
                    for other in names[1:]:
                        add_line(other, frame, name, own)

    print(f'{len(index) + sum(map(len, animations.values()))} frames, {len(items)} unique images')
    images = list(items.values())
    with ProcessPoolExecutor(6) as pool:
        for item, names in zip(images, pool.map(functools.partial(prepare, work), images, chunksize=16)):
            item['inputs'] = names
        for model in contents:
            upscale(work, args, model, sorted({name for item in images if item['upscaler'] == model for name in item['inputs']}))
        todo = [item for item in images if item['room'] and not os.path.exists(calm_path(work, item))]
        for i in range(0, len(todo), 6):  # A few at a time, they need a lot of space
            part = todo[i:i + 6]
            list(pool.map(functools.partial(write_shuffled, work), part))
            upscale(work, args, args.model, [name for item in part for name in shuffled_names(item)])
            list(pool.map(functools.partial(average_shuffled, work), part))
        list(pool.map(functools.partial(pack, work, out), images, chunksize=8))
        # The longest ones first, so that none of them is left over at the end
        order = sorted((h for h in animations if animations[h]), key=lambda h: -len(animations[h]))
        used = [own_colors.get(h, colors) for h in order]
        groups = [[] if h in own_colors else standing for h in order]
        finish = functools.partial(finish_animation, work, out)
        for file_hash, own, names in zip(order, used, pool.map(finish, used, groups, [animations[h] for h in order])):
            if file_hash in FADING:
                names = fade_out(out, [frame[0] for frame in animations[file_hash]], names)
            for frame, name in enumerate(names):
                add_line(file_hash, frame, name, own)
    keep = {line.split()[2] for line in index}
    for path in glob.glob(f'{out}/*.*'):
        name, ending = os.path.splitext(os.path.basename(path))
        # Pictures were stored as .hdz before
        if ending in ('.hdz', '.part') or ending in ('.png', '.jpg') and name not in keep:
            os.remove(path)
    with open(f'{out}/index.txt', 'w', newline='\n') as f:
        f.write('\n'.join(index) + '\n')
    with open(f'{out}/palette.bin', 'wb') as f:
        f.write(b''.join(palettes))
    print(f'Done: {out}')


if __name__ == '__main__':
    main()
