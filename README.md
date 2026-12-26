# Neverhood HD

An unofficial fan experiment: *The Neverhood* (1996) with high resolution art, built on ScummVM's Neverhood engine.

This is a fork of [ScummVM](https://www.scummvm.org/). For ScummVM itself, see
[its own README](https://github.com/scummvm/scummvm#readme).

**Status: early prototype.** The whole game can be shown in HD: rooms, characters, videos and pages with text. The first room
and Klaymen's main animations got the most care, the rest is a rough version.

**You need your own copy of the game.** This repository contains no game files, no art made from them and no
screenshots. The HD art is generated on your computer, from your copy. Please don't share the generated art.

## How it works

The engine keeps drawing its original 640x480, 256 color picture. When HD art is available, a second 2560x1920
true color picture is drawn from the same render queue:

- Each sprite is looked up by its resource hash and frame number. Anything without HD art falls back to the original.
- Fades and palette changes are applied as the difference between the current palette and the one the art was made with.
- Videos keep playing in the background in their original form, for the pace and the sound. The HD pictures come from an
  MJPEG file with the same frames, and are drawn on top.
- When the game writes text on a page, HD letters are copied onto the HD page in the same places.
- The game logic is unchanged.

The main code is in [`engines/neverhood/hdart.cpp`](engines/neverhood/hdart.cpp),
[`engines/neverhood/hdvideo.cpp`](engines/neverhood/hdvideo.cpp) and
[`engines/neverhood/screen.cpp`](engines/neverhood/screen.cpp). To build without SDL there is also a small Windows
window and sound backend, in `backends/graphics/null/win32-graphics.h` and `backends/mixer/null/win32-mixer.h`.

## Building (Windows)

You need Git Bash and a [MinGW-w64](https://www.mingw-w64.org/) GCC in the `PATH`. Clone into a short path. HD videos also
need [libjpeg-turbo](https://libjpeg-turbo.org/) where the compiler finds it. Without it the game shows the original videos.

```bash
./neverhood-hd/build.sh
```

## Creating the HD art

You need Python 3.9 or later, GCC, a Vulkan capable graphics card, and
[Real-ESRGAN ncnn](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.5.0). The upscaling model is included.

```bash
pip install -r neverhood-hd/tools/requirements.txt
python neverhood-hd/tools/bake.py --game "D:/Neverhood" --upscaler realesrgan-ncnn-vulkan.exe
```

`--game` is the folder with the `.blb` files. This creates the first room and Klaymen's main animations, about 1,850 images, and
takes about 6 minutes on an RTX 3060 Ti.

For the rough version of the rest of the game, add `--everything`. This creates about 7,300 images and takes about 12 minutes.
Which colors belong to a picture, and which room is behind it, is found out from the engine's code and the pictures themselves.

The videos are separate, and optional:

```bash
python neverhood-hd/tools/video.py --game "D:/Neverhood" --upscaler realesrgan-ncnn-vulkan.exe
```

All 538 videos take 40 to 60 minutes on an RTX 3060 Ti, and about 6 GB. You can stop at any time, finished videos are
kept. Videos which aren't upscaled yet are shown in their original form. To upscale only some of them, add their hashes.

The model, `neverhood-x4`, is a small one which was trained to undo the reduction to 256 colors. See
[training](neverhood-hd/training/README.md) to improve it.

The tool also repairs a few things:

- **Room pieces**, such as the window and the door, are upscaled together with the room around them, so they fit in
  without visible seams. Their positions are listed at the top of `neverhood-hd/tools/bake.py`.
- **Klaymen's outline** has an olive fringe in the original art, probably from filming in front of a green screen. It
  always uses the same few palette colors, which are replaced with the real colors next to them.
- **Parts of him which stand still** only differ by noise, which the upscaler turned into flicker. Where neighboring pictures
  show the same, they're averaged, and the soft change of light between them is added back. Slow movements such as his
  breathing aren't averaged away. When he blinks, only his eyes and the light change.
- **Parts of him which move** are followed from picture to picture, and their fine detail is averaged too. Fast movements
  can't be followed and stay as they are.
- **Letters** which are pressed into clay are upscaled with clay behind them, and fade out into the page.
- **TV static** in the videos is only enlarged. There are no shapes in it, and the upscaler would make some up.
- **His shadow** is painted into every frame as flat pixels of a single color. It's rebuilt with soft edges, sharper and
  darker near his feet.

## Playing

```bat
neverhood-hd\play.cmd "D:\Neverhood"
```

| Key | Action |
|---|---|
| Space | Skip the logos and parts of cutscenes |
| F8 | Switch between HD and original art |
| Alt+Enter | Fullscreen |

## Known problems

- Some surfaces are still a little soft, and there's a fine dotted grain on the first room's blue window frame
- Klaymen can shimmer slightly in fast movements
- Characters other than Klaymen aren't averaged between pictures, so they may shimmer
- Outside of the first room there may be seams around doors, buttons and moving objects, and some walls have stronger creases
  than the original
- Only the English version has been tested. The HD art has to be made from the same version that is played

## Support my work

This project is free and always will be. If you'd like to help me keep working on projects like this one, you can
[buy me a coffee on Ko-fi](https://ko-fi.com/iyanrs). Thank you!

Donations go to me, not to the ScummVM project or the makers of *The Neverhood*, and they don't unlock anything.

## About this fork

- This is not affiliated with or endorsed by the ScummVM project. Please don't report problems with it to them.
- The code was written largely by an AI assistant (Claude). ScummVM's [AI guidelines](AI-GUIDELINES.md) don't
  allow submitting code like this to them, so please don't.
- Like ScummVM, the code is licensed under the GPLv3 or later, see [COPYING](COPYING). `neverhood-hd/tools/dcl.c` is adapted from
  zlib's `blast.c` and keeps the zlib license.
- The model is based on Real-ESRGAN and has its BSD license, see [models/LICENSE.txt](neverhood-hd/models/LICENSE.txt).
- *The Neverhood* and its characters belong to their respective owners.
