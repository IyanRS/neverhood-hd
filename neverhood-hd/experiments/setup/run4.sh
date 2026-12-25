# usage: run.sh NAME START MINUTES [other options]
N=$1; S=$2; M=$3; shift 3; cd /d/neverhood-train
venv/Scripts/python.exe "D:/neverhood-hd/repo/neverhood-hd/training/train.py" --data D:/neverhood-train/data4 --start runs/$S.pth --out runs/$N.pth --minutes $M "$@" > runs/$N.log 2>&1; echo "exit $?"
grep -aE "^(Start|End)|^[0-9]+ min" runs/$N.log | awk 'NR==1||NR%10==0{print} {l=$0} END{print l}' | cut -c1-260; grep -a "Error" runs/$N.log | tail -3 | cut -c1-300
