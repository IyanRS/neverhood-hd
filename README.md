# Neverhood HD

An unofficial fan experiment: *The Neverhood* (1996) with high resolution art, built on ScummVM's Neverhood engine.

This is a fork of [ScummVM](https://www.scummvm.org/). For ScummVM itself, see
[its own README](https://github.com/scummvm/scummvm#readme).

**Status: the whole game is in HD.** That includes the rooms, Klaymen and the other characters, the objects, the videos and
the pages with text. Automatic play tests cover many places, but nobody has played it from start to end yet, so
expect some mistakes. Press F8 at any time to compare with the original art.

**You need your own copy of the game.** This repository contains no game files, no art made from them and no
screenshots. The HD art is generated on your computer, from your copy. Please don't share the generated art.

## How it works

The engine keeps drawing its original 640x480, 256 color picture. When HD art is available, a second 2560x1920
true color picture is drawn from the same render queue:

- Each sprite is looked up by its resource hash and frame number. Anything without HD art falls back to the original.
- Fades and palette changes are applied as the difference between the current palette and the one the art was made with.
- Videos keep playing in the background in their original form, for the pace and the sound. The HD pictures come from a
  VP9 file with the same frames, and are drawn on top.
- When the game writes text on a page, HD letters are copied onto the HD page in the same places.
- The game logic is unchanged.

The main code is in [`engines/neverhood/hdart.cpp`](engines/neverhood/hdart.cpp),
[`engines/neverhood/hdvideo.cpp`](engines/neverhood/hdvideo.cpp) and
[`engines/neverhood/screen.cpp`](engines/neverhood/screen.cpp). To build without SDL there is also a small Windows
window and sound backend, in `backends/graphics/null/win32-graphics.h` and `backends/mixer/null/win32-mixer.h`.

## Building

### Linux

You need GCC, Make, and the development files of SDL2, libpng, libjpeg-turbo, libvorbis and libvpx. In the folder of this
repository:

```bash
./configure --disable-all-engines --enable-engine=neverhood --disable-detection-full --enable-release
make -j$(nproc)
```

### Windows

You need Git Bash and a [MinGW-w64](https://www.mingw-w64.org/) GCC in the `PATH`. Clone into a short path. The HD art
needs zlib, [libpng](http://www.libpng.org/pub/png/libpng.html) and [libjpeg-turbo](https://libjpeg-turbo.org/) where the
compiler finds them, and the HD videos also [libvpx](https://www.webmproject.org/code/) and libvorbis. Without them the game
shows the original art or videos.

```bash
./neverhood-hd/build.sh
```

## Creating the HD art

You need Python 3.9 or later, GCC, a Vulkan capable graphics card, and
[Real-ESRGAN ncnn](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.5.0) for your system. The upscaling model is
included.

```bash
pip install -r neverhood-hd/tools/requirements.txt
python neverhood-hd/tools/bake.py --everything --game "path/to/The Neverhood" --upscaler "path/to/realesrgan-ncnn-vulkan"
```

`--game` is the folder with the `.blb` files. This creates about 7,400 images and takes about 15 minutes on an RTX 3060 Ti. The
finished art needs 1.1 GB (JPEG for the rooms, PNG for everything else), and the folder `neverhood-hd/work` another 4 GB. You
can delete that one afterwards, it only makes later runs faster. Without `--everything`, only the first room and Klaymen's main
animations are created.

The videos are separate, and optional:

```bash
python neverhood-hd/tools/video.py --game "path/to/The Neverhood" --upscaler "path/to/realesrgan-ncnn-vulkan"
```

All 538 videos take 45 to 65 minutes on an RTX 3060 Ti, and about 3 GB. You can stop at any time, finished videos are
kept. Videos which aren't upscaled yet are shown in their original form. To upscale only some of them, add their hashes.

If you made HD art with an earlier version, run `bake.py` again after an update.

The model, `neverhood-x4`, is a small one which was trained to undo the reduction to 256 colors. See
[training](neverhood-hd/training/README.md) to improve it.

The tool also repairs a few things:

- **Colors:** the game's files don't say which colors a picture is shown with. The tool finds that out from the engine's code
  and the picture itself.
- **Room pieces**, such as windows and doors, are upscaled together with the room around them, so they fit in without visible
  seams.
- **Outlines** are cut out in steps in the original, and are redrawn smoothly. Thin ropes and Klaymen's stem stay whole, and
  the narrow gaps between his fingers stay open.
- **The olive fringe** around Klaymen is probably left from filming in front of a green screen. It always uses the same few
  colors, which are replaced with the real colors next to them.
- **His shadow** is painted into every frame as flat pixels of a single color. It's rebuilt with soft edges, sharper and
  darker near his feet.
- **Flicker:** parts of him which stand still only differ by noise, which the upscaler turned into flicker. Where neighboring
  pictures show the same, they're averaged, and the soft change of light between them is added back. Parts which move are
  followed from picture to picture, except in fast movements.
- **Letters** which are pressed into clay are upscaled with clay behind them, and fade out into the page.
- **Light and noise:** glowing symbols fade out softly. Sparks and TV static aren't made of clay, so they're only
  enlarged. The upscaler would make up shapes in them.

## Playing

On Linux, add `--window` in front of the folder to play in a window:

```bash
./neverhood-hd/play.sh "path/to/The Neverhood"
```

On Windows:

```bat
neverhood-hd\play.cmd "D:\Neverhood"
```

The folder is remembered, so you only need it the first time.

| Key | Action |
|---|---|
| Space | Skip the logos and parts of cutscenes |
| F8 | Switch between HD and original art |
| Alt+Enter | Fullscreen |

## Known problems

- The videos are softer than the rest and can flicker, most of all the cutscenes with a lot of movement
- Klaymen can shimmer slightly in fast movements, and so can the other characters, which aren't averaged between pictures
- Outside of the first room there may be seams around doors, buttons and moving objects, and some walls have stronger creases
  than the original
- Very small or far away figures stay blurry, the original only has a few pixels there
- Only the English version has been tested. The HD art has to be made from the same version that is played

Found something else? Please [open an issue](https://github.com/IyanRS/neverhood-hd/issues) and say where in the game it happens and
whether it also happens with the original art (F8). A screenshot helps, but please don't attach any game files.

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
