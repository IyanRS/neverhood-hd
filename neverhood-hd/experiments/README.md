# Experiments

Work in progress, kept on the `experiments` branch. Nothing here is needed to play. As on the main branch, there are no game
files, no upscaled art and no screenshots here, and none may be added.

- `models/`: checkpoints that aren't published on the `hd` branch, with the judge networks (`.judge`) to continue training.
- `video/`: a model that combines neighboring frames of the videos, and how the cutscenes are finished with it.
- `creases/`: invented clay creases for calm walls. **Rejected**, see below.
- `tests/`: small scripts to measure and compare models. Quick and dense, not meant to be pretty.
- `game-tests/`: plays the game without a window from scripts and compares the pictures, see `game-tests/play.py`.
- `logs/`: training logs. `setup/`: first downloads, training shortcuts and previews.
- `../training/`: `characters.py`, `room_scenes.py` and new options in `scenes.py`, `sculpt.py` and `train.py`.

## Models

All continue from Real-ESRGAN's `realesr-general-x4v3` through the published model, which is called c4 here. None was trained
with the game's art.

| File | What it is | Verdict |
|---|---|---|
| `d5.pth` | Only for characters, trained with `characters.py`. 33.14 dB instead of c4's 32.53 on the test characters | Best for Klaymen, a small gain |
| `d6.pth` | Only for rooms | As good as c4 or slightly cleaner, hard to see |
| `d3.pth` | Characters, before their joints were fixed | Draws a line at the knee |
| `e2.pth` | Rooms, free to make up texture (`--free`), with 3D rooms | Rejected: faint grain, more specks |
| `big1.pth` | 96 instead of 64 channels | Better scores, looks the same, slower |
| `m2.pth` | Combines frames of videos | Replaced by m3 |
| `m3.pth` | The same, on top of d6 | Best for videos |
| `l1.pth` | Lights the invented creases | Rejected |

To use d6 and d5 together, convert both into one folder. `bake.py` uses `NAME-characters` for characters if it's there:

```bash
python ../training/convert.py models/d6.pth --out two-models --name neverhood-x4 --upscaler realesrgan-ncnn-vulkan
python ../training/convert.py models/d5.pth --out two-models --name neverhood-x4-characters --upscaler realesrgan-ncnn-vulkan
python ../tools/bake.py --game /path/to/neverhood --models two-models --out hd-test --work work-test --upscaler realesrgan-ncnn-vulkan
```

This was baked and tested in the game on 2026-12-25 (called f1): it works, but the difference to c4 is small.

## Rules that came out of this

- Stay faithful. No texture overlays or procedural detail on the game's art: the creases covered every surface with the same
  scribble and buried the modelling that is in the original. A calm wall that stays smooth is better than an invented one.
- Look at whole pictures next to the original before trusting a number. "The shapes agree" is measured at the original's
  size, and says nothing about invented texture.
- No grain. The color of Klaymen's head must not bleed into the root of the stem.
- Walls keep their original contrast.
- Never train on the game's art, or on other games or remasters without permission.
- Players should wait 30-45 minutes at most for all art.

## What was learned

**The art.** Rooms and door or window pieces are dithered, most likely Floyd-Steinberg or something close to it. Which one makes
no difference to the model. Characters aren't dithered at all: every pixel takes the nearest color of a shared palette, so dark
skin turns green. The first room is softer than most (about 1.2 original pixels of blur). The pictures have some noise from
before the dithering, which became grain until the training had noise too.

**Single pictures are near the limit of this small model.** These didn't bring a visible gain: sharper examples alone, longer
training, a bigger model, only undithered cut-outs, textured clay with a stronger judge (e1), and texture that only has to be of
the right kind (e2). Where the original is smooth there's nothing to build on. What the original does show can still get better:
folds, edges, and faint edges in the dark, such as the upper left corner of the first room.

**The light of the characters** is corrected by brightness only (`restore_light` in `bake.py`). Correcting every color put the
false green back.

**Small problems left:** a green patch on the shadow of Klaymen's shirt.

## Videos

Single 320x240 frames lack fine detail, but the camera moves in most of the walks, so neighboring frames together have more. The
model gets 10 neighbors, aligned and drawn into a 4x finer grid, with a map of how far they can be trusted.

- Tracking (`track.py`): SIFT points for the camera, then DIS, the better one per pixel, and a check against the camera.
- 304 of 330 walks and turns show a still set, only 6 of 80 cutscenes do. Moving clay is masked.
- Never combine across a cut. Stop where more than 20% of the lit picture can't be explained by motion (`cuts.py`).
- `m2`: 35.28 dB instead of 34.60 for single frames with a filter against flicker. On 12 real walks 55% less flicker and 11%
  more fine detail than single frames, without visible ghosting.
- `m3`: trained for 90 minutes on top of the newer room model (`d6`). 34.85 dB instead of 34.69 for `m2` on another set
  of clips, but no visible difference on real walks. More training doesn't seem to help. It is much better than single frames in
  the cutscenes, where single frames give invented curls.
- `../tools/tracking.py` replaces `track.py`: about 0.1 to 0.2 s per frame on one core instead of several seconds, and the result
  looks the same. `../tools/video.py` uses it for the filter against flicker and upscales whole videos, about 55 ms per frame.

### Finishing the cutscenes

`m3` alone leaves flicker and uneven outlines. 16 cutscenes were made like this, from the original video to the game's `.avi`:

1. `m3video.py HASH` runs `m3` and writes `png/`, about 0.2 s per frame.
2. `gpu.py HASH` does the rest on the graphics card, about 20 frames/s with 1-2 GB of its memory. `finish.py` is the same on the
   processor, about 5 times slower.
   - It averages up to 15 frames in each direction where they look alike. That takes the dither away.
   - The average goes through the model for single pictures. Strong outlines come from there, surfaces from `m3`.
   - What stands still in the original keeps its HD picture (`intro/carry.py`), and only its light is adjusted.
3. `pack.py HASH FOLDER OUT.avi` makes the video for the game.

`redo.sh` runs the second step and the measurements for several videos and makes videos with both versions beside each other.
The logo of the intro moves as one piece, so its picture is moved along with it: `intro/rigid.py` finds the movement, and
`intro/redo.py` finishes the video. The folders are fixed: `~/Projects/neverhood-hd` with `repo` (this repository), `original`
(the game), `game-all` (the game with HD art) and `cutscenes` (everything made here), and `~/Projects/neverhood-train/venv` for
Python with PyTorch and OpenCV.

What was learned:
- Measure flicker along the movement (`vcheck.py`). Plain differences between frames mislead when something moves.
- Look at faces and outlines too. The first version had good numbers, and jagged eyes and mouths.
- Read both versions in the same way. OpenCV's `VideoCapture` changes the colors a little, enough to look like an improvement.
- Lining up frames only helps where the camera really moves. Anywhere else it follows the noise.
- Holding a picture still needs a way to let go: old marks and a line at the edge of the screen added up (`left.py` finds them).
  Letting go too early brings the flicker back.
- `cudnn.benchmark` makes this almost twice as slow, because the number of pictures per batch changes all the time.
- The upscaler for players mirrors the picture past its edges. Any other border changes the last pixels a lot.

Next steps:
1. A fast program for players which does this without PyTorch. `m3` needs the tracking of 5 frames in each direction.

## Other ideas

- Upscale with our model, shrink back, use a photo model (4xNomos8kSC, CC BY 4.0) and keep its result only along lines. It gave the
  walls more definition for about 4 s per room, but isn't used for now (`tests/mark4.py`).
- Flat-cut cylinders in the training figures, against heads with round rims.

## Setting everything up again

Everything that isn't in the repository can be made again:

1. Follow `../training/README.md` for the downloads and the basic pictures.
2. In `../training`: `python characters.py --data data --count 6000`, `python room_scenes.py --data data --count 3000 --workers 7` (about
   40 minutes), and `python sculpt.py --data data --count 5000 --skin 0.95` in another folder for the textured clay.
3. The scripts here have fixed paths from the old Windows computer: `D:/neverhood-hd/repo` is this repository, `D:/neverhood-train`
   the training folder (`runs/` has the checkpoints), `D:/neverhood-scratch` a folder for the scripts in `tests/` and their results
   in `out/`, and `D:/Neverhood` the game. Replace them all at once:

   ```bash
   grep -rlE 'D:/|/d/' --include='*.py' --include='*.sh' . | xargs sed -i -E \
       -e 's#(D:|/d)/neverhood-hd/repo#'"$HOME"'/neverhood-hd#g' -e 's#(D:|/d)/neverhood-train#'"$HOME"'/neverhood-train#g' \
       -e 's#(D:|/d)/neverhood-scratch#'"$HOME"'/neverhood-scratch#g' -e 's#D:/Neverhood#'"$HOME"'/games/neverhood#g' \
       -e 's#venv/Scripts/python.exe#venv/bin/python#g'
   ```

**On Linux**: tested on 2026-12-26. ScummVM's normal build works, in a folder next to the repository:
`../repo/configure --disable-all-engines --enable-engine=neverhood --disable-detection-full --enable-release && make -j$(nproc)`.
The game reads the art from the folder in the setting `hd_art`. The Python tools compile `dcl.c` and `dither.c` by themselves
with GCC, and realesrgan-ncnn-vulkan has a Linux version. Its art was identical to the art made on Windows in 229 compared frames.

For the hidden play tests, build a second program with `--backend=null` added and start it with `game-tests/play.py`. It
simulates the time, so 81 seconds of play take about 5, and two runs of the same game give the same pictures. On Windows
the tests run at normal speed, and Klaymen's pose differs a little from run to run.

`game-tests/which.py` finds out which frame of a video each picture shows, and whether it is the new version or the old one.
