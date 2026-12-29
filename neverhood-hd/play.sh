#!/bin/bash
# Usage: play.sh [--window] "folder with the .blb files"   The folder is remembered.
here="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
fullscreen=true
options=()
if [ "$1" = --window ]; then
	fullscreen=false
	options=(--window-size=1280,960)
	shift
fi

game="$1"
if [ -z "$game" ] && [ -f "$here/game-path.txt" ]; then
	game="$(cat "$here/game-path.txt")"
fi
if [ ! -f "$game/i.blb" ]; then
	echo "Could not find i.blb in \"$game\". Usage: play.sh [--window] \"folder with the .blb files\"" >&2
	exit 1
fi
game="$(realpath "$game")"
echo "$game" > "$here/game-path.txt"
mkdir -p "$here/saves"

# audio_buffer_size: sound prepared ahead (4096 = 93 ms), so it doesn't break up when the computer is busy.
# gui_scale: the HD picture is 4 times larger, so ScummVM's console and menus have to be too.
cat > "$here/hd.ini" <<INI
[scummvm]
gui_theme=builtin
fullscreen=$fullscreen
filtering=true
audio_buffer_size=4096
gui_scale=400
[neverhood]
gameid=neverhood
engineid=neverhood
platform=windows
language=en
path=$game
extrapath=$(realpath "$here/../dists/engine-data")
hd_art=$here/hd
savepath=$here/saves
INI
exec "$here/../scummvm" -c "$here/hd.ini" "${options[@]}" neverhood > "$here/log.txt" 2>&1
