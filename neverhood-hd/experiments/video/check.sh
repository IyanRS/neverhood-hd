#!/bin/bash
# Measures a finished video and makes its sheets: check.sh HASH OUTFOLDER
cd "$(dirname "$0")"; P=~/Projects/neverhood-train/venv/bin/python; G=~/Projects/neverhood-hd; O=$G/game-all/hd/videos/$1.avi; C=$G/cutscenes/$1/${OUT:-out5}
nice $P -W ignore vcheck.py $1 now=$O new=$C 2>/dev/null > $2/$1.v & nice $P -W ignore jcheck.py $1 now=$O new=$C 2>/dev/null > $2/$1.j & nice $P -W ignore scenes.py $1 $2/$1_ $O $C 2>&1 | tail -1 & wait
cat $2/$1.v $2/$1.j
