#!/bin/bash
# Runs videos through m3, one after another: many.sh HASH ...
cd "$(dirname "$0")"; L=~/Projects/neverhood-hd/cutscenes/logs
for h in "$@"; do echo "$h starts $(date +%T)"; nice -n 5 ~/Projects/neverhood-train/venv/bin/python -W ignore m3video.py $h > $L/$h.txt 2>&1 && echo "$h done $(date +%T): $(tail -1 $L/$h.txt)" || { echo "$h FAILED"; tail -3 $L/$h.txt; }; done
