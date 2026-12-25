from acc import *
for tex in('clay_floor_001','mud_cracked_dry_03'):
    for n,b in(('sharp',0),('blurred a bit',.45),('blurred a lot',.9)):
        S=synth(tex,b,48); l=[f.mean(2) for f in S]; test(S,[5],name=f'CONTROL {tex[:11]} {n}')
