import sys
S=sys.argv[1]; ev=[(int(t*1000),'key 32') for t in(1,1.6,2.2,2.8,3.4,4,4.6,5.2,5.8,6.4,7,7.6)]
for a in sys.argv[2:]:
    t,c=a.split(':',1); ev.append((int(float(t)*1000),c.replace('shot ','shot '+S+'/')))
for t,c in sorted(ev,key=lambda e:e[0]): print(t,c)
