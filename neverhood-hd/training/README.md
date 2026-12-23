# Training the upscaling model

`neverhood-x4` is a small network, fine-tuned to undo what happened to the game's art: reduced in size, then to 256
colors with Floyd-Steinberg dithering. The fine-tuning never uses the game's art. Instead it uses rendered clay scenes and
figures, and freely licensed claymation films, textures and photos, which are reduced in the same way.

You need an NVIDIA graphics card (8 GB is enough), Python 3.9 or later, GCC, and [PyTorch](https://pytorch.org) with CUDA.
All commands are run in this folder.

```bash
pip install -r requirements.txt

# Once: 300 MB of textures and photos, 1 GB of claymation films, then 5,000 scenes and 3,000 figures
python download.py --data data
python films.py --data data
python scenes.py --data data

# Train, continuing from the current model
python train.py --data data --start ../models/neverhood-x4.pth --out runs/new.pth --minutes 30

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
- Delete `data/scenes` and `data/figures` after changing them, existing ones are kept.
- Sprites such as Klaymen are cut out with stepped edges, and their surroundings are filled in before upscaling. The
  figures are prepared in exactly the same way. Without them, the model turned the steps into bumps along his head, and
  made his half closed eyes slanted.
- `films.py` needs about an hour, because Wikimedia limits the downloads. It's optional.

## How the current model was made

Starting from Real-ESRGAN's `realesr-general-x4v3.pth`: 20 minutes with scenes, textures and photos, then 30 minutes with
the figures and films too. An RTX 3060 Ti was used. Training for 105 minutes more without the figures, 60 of them with
`--adversarial 0.1`, didn't look better, so that isn't part of it.

`CREDITS.txt` lists the films, textures and photos the current model was trained with.
