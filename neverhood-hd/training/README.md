# Training the upscaling model

`neverhood-x4` is a small network, fine-tuned to undo what happened to the game's art: reduced in size, then to 256
colors with Floyd-Steinberg dithering. It never sees the game's art. Instead it's trained with rendered clay scenes and
free textures and photos, which are reduced in the same way.

You need an NVIDIA graphics card (8 GB is enough), Python 3.9 or later, GCC, and [PyTorch](https://pytorch.org) with CUDA.
All commands are run in this folder.

```bash
pip install -r requirements.txt

# Once: about 300 MB of textures and photos, then 3,000 scenes, which takes a few minutes
python download.py --data data
python scenes.py --data data --count 3000

# Train, continuing from the current model
python train.py --data data --start ../models/neverhood-x4.pth --out runs/new.pth --minutes 60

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
- Delete `data/scenes` after changing the scenes, existing ones are kept.
- The current model was trained for 20 minutes, starting from Real-ESRGAN's `realesr-general-x4v3.pth`.

`CREDITS.txt` lists the textures and photos the current model was trained with.
