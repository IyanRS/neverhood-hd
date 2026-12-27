#!/bin/bash
# The last step for the nine cutscenes and the chase (TAG: added to the name of the before/after video), with measurements, sheets and before/after videos: OUT=out8 redo.sh "HASH HASH" "HASH HASH"
# Runs on the graphics card, 20 frames/s; STEP=finish.py is the processor version. One lane is enough, two need 2-4 GB of its memory
cd "$(dirname "$0")"; G=~/Projects/neverhood-hd; L=$G/cutscenes; P=~/Projects/neverhood-train/venv/bin/python; export OUT=${OUT:-out8}
one() { h=$1; n=$(ls $L/$h/png | wc -l); o=$(ffprobe -v error -count_packets -select_streams v -show_entries stream=nb_read_packets -of csv=p=0 $G/game-all/hd/videos/$h.avi)
[ "$(ls $L/$h/$OUT 2>/dev/null | wc -l)" = "$n" ] || PYTHONUNBUFFERED=1 N=7 nice -n 10 $P -W ignore ${STEP:-gpu.py} $h > $L/checks/$h.log 2>&1
c=$(ls $L/$h/$OUT | wc -l); [ "$c" = "$n" ] && [ "$c" = "$o" ] || { echo "$h INCOMPLETE $c of $o: $(tail -1 $L/checks/$h.log)"; return; }
./check.sh $h $L/checks > $L/checks/$h.txt 2>&1 & a=$!; nice $P -W ignore side.py $h $L/$h-before-after$TAG.mp4 0 $n $G/game-all/hd/videos/$h.avi $L/$h/$OUT > /dev/null 2>&1; wait $a
echo "$h checked $(date +%T)
$(grep -aE '^ALL|jagged' $L/checks/$h.txt)"; }
# Each argument is a lane: cutscenes done one after another, the lanes at the same time
for lane in "$@"; do (for h in $lane; do one $h; done) & done; wait; echo "all done $(date +%T)"
