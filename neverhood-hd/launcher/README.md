# Launcher (prototype)

A window to find the game, start the upscaling, choose the language and play. The upscaling is only pretended for now
(`PretendUpscaler` in `upscaler.h`). The real one has to replace it there, the window doesn't need to change.

`build.sh` needs a C++17 compiler and SDL3. The launcher expects this beside itself:

- `neverhood-hd`: the game program
- `data/`: `neverhood.dat`, and translations as `.nhc` files. `Spanish-hd.nhc` is used with the HD art, and `Spanish.nhc` without it
- It creates `hd/` (the upscaled art), `saves/`, `launcher.ini`, `game.ini` and `log.txt`

To try it with real files, add these to `launcher.ini`. It then links the finished art into `hd/`, one file after the other:

```
finished_art=/path/to/finished/hd
pretend_seconds=120
```

The clay is calculated when the launcher starts, there are no picture or font files. `--script FILE` plays clicks from a file
and saves pictures, see `runScript()`.
