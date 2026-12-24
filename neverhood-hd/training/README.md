# Training the upscaling model

`neverhood-x4` is a small network, fine-tuned to undo what happened to the game's art: reduced in size, then to 256
colors with Floyd-Steinberg dithering. The fine-tuning never uses the game's art. Instead it uses rendered clay scenes and
figures, sculpted clay, and freely licensed claymation films, textures and photos, which are reduced in the same way.

You need an NVIDIA graphics card (8 GB is enough), Python 3.9 or later, GCC, and [PyTorch](https://pytorch.org) with CUDA.
All commands are run in this folder.

```bash
pip install -r requirements.txt

# Once: 300 MB of textures and photos, 1 GB of claymation films, then 5,000 scenes, 3,000 figures and 5,000 pictures of
# sculpted clay
python download.py --data data
python films.py --data data
python scenes.py --data data
python sculpt.py --data data

# Train, continuing from the current model
python train.py --data data --start ../models/neverhood-x4.pth --out runs/new.pth --minutes 60 \
    --only-clay --sculpted 0.6 --steady 2 --adversarial 0.1

# Convert it for the art tool, and check that the results stay the same
python convert.py runs/new.pth --upscaler path/to/realesrgan-ncnn-vulkan.exe
```

`convert.py` replaces `../models/neverhood-x4.param` and `.bin`. Run `../tools/bake.py` again to see the new model in the
game, it notices that the model changed. To continue from the new model later, or to share it, also copy `runs/new.pth` to
`../models/neverhood-x4.pth`. To try a model without replacing the current one, use `convert.py --name test` and
`bake.py --model test --out somewhere`.

## What to change

- `scenes.py` decides what the model learns. `python scenes.py --data data --preview preview.png` shows some pairs. The
  first attempt had rough clay, and the model turned the dots of the dithering into roughness.
- `sculpt.py` makes what clay looks like when somebody works with it: finger dents, carved lines and writing, rolls, combed
  and torn clay, holes, with real shadows. The scenes have little of that, and a model without it looked too generic.
- `--adversarial` adds a second network which judges whether a picture is real clay. `--only-clay` leaves out the films and
  photos, so it doesn't learn anything else. `--steady` keeps details the same when only the dots differ, against flicker.
- Some rooms of the game are out of focus, such as the first one. `--out-of-focus` is how many pictures are blurred like that.
- `smudges` in `scenes.py` paints faint spots. Without them, the sharper models turned every faint speck into a hard dent.
- `camera_noise` in `scenes.py` adds fine noise before the dithering. The game's art seems to have some too, most of all
  the blue window frame in the first room. Without it, the model turned that noise into grain.
- Delete `data/scenes`, `data/figures` and `data/sculpted` after changing them, existing ones are kept.
- Sprites such as Klaymen are cut out with stepped edges, and their surroundings are filled in before upscaling. The
  figures are prepared in exactly the same way. Without them, the model turned the steps into bumps along his head, and
  made his half closed eyes slanted.
- `films.py` needs about an hour, because Wikimedia limits the downloads. It's optional.

## How the current model was made

Starting from Real-ESRGAN's `realesr-general-x4v3.pth`, on an RTX 3060 Ti:

1. 20 minutes with scenes, textures and photos.
2. 30 minutes with the figures and films too.
3. 30 minutes with new scenes, figures and film tiles: crisp marks in the clay next to really smooth clay, and sharper
   textures. This alone didn't make the game look sharper.
4. 30 minutes with noise added before the dithering, which removed the grain.
5. 30 minutes with 40% of the scenes out of focus, which made the soft rooms crisp.
6. 60 minutes with `--only-clay --sculpted 0.6 --steady 1 --adversarial 0.1`. The walls started to look like worked clay.
7. 56 minutes with `--adversarial 0.2` and a few smudges, which changed little.
8. 90 minutes like in the command above, with more smudges, which faded the false specks.

These didn't look better, so they aren't part of it: 105 minutes more without the figures, 60 of them with
`--adversarial 0.1` but without sculpted clay, and a model with 96 instead of 64 channels.

`CREDITS.txt` lists the films, textures and photos the current model was trained with.
