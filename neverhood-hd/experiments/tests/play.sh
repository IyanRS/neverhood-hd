#!/bin/bash
cd /d/neverhood-hd/repo; NH_HIDDEN=1 NH_SCRIPT=D:/neverhood-scratch/$1 timeout ${2:-60} ./scummvm.exe -c "D:/neverhood-scratch/hd.ini" -d0 $3 neverhood > D:/neverhood-scratch/run.log 2>&1; echo exit $?; grep -v "Duplicate" D:/neverhood-scratch/run.log | grep -v "^CPU\|^Debug\|^SSE\|^User\|^Using\|^Running" | sort | uniq -c | tail -${4:-15}
