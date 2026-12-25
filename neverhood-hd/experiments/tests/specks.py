"""Counts small spots that the model makes much stronger than they are in the original. usage: specks.py [gpu] MODEL..."""
import sys; A=sys.argv[1:]; GPU='gpu' in A; N=[a for a in A if a!='gpu']; sys.argv=['x','.']; exec(open('D:/neverhood-train/evalgame.py').read().split("if __name__")[0])
if not GPU:
    torch.set_num_threads(6)
    def model(p): return _n.load_compact(p).eval()
    @torch.no_grad()
    def run(m,b,pad=8):
        a=cv2.copyMakeBorder(b,pad,pad,pad,pad,cv2.BORDER_REPLICATE)[...,::-1].copy(); q=pad*4; z=(m(torch.from_numpy(a).permute(2,0,1)[None].float()/255)[0].clamp(0,1)*255).round().byte().permute(1,2,0).numpy()[...,::-1]; return z[q:-q,q:-q].copy()
g=game(); M=[model(f'D:/neverhood-train/runs/{n}.pth') for n in N]; f=lambda z:cv2.cvtColor(z,6).astype(np.float32)
def spot(z): return cv2.GaussianBlur(z,(0,0),1.2)-cv2.GaussianBlur(z,(0,0),3)   # how much a place of 2-4 pixels stands out
def count(u,o):
    a,b=spot(cv2.resize(f(u),(o.shape[1],o.shape[0]),interpolation=cv2.INTER_AREA)),spot(f(o)); x=np.where(np.sign(a)==np.sign(b),np.abs(a)-np.abs(b),np.abs(a)); p=(x==cv2.dilate(x,np.ones((7,7))))
    ring=np.sqrt(cv2.blur(b*b,(25,25))); p&=ring<2.5   # only where the original is calm
    return [int((p&(x>t)).sum()) for t in(1.5,3)],np.argwhere(p&(x>1.5)),x
if __name__=='__main__':
    print('exaggerated spots in calm places, slight / strong: '+' | '.join(N)); T=np.zeros((len(N),2),int)
    for h in (bake.ROOM,0x2800E011,0x11E00684,0x18800B00):
        d,C=blb.bitmap(g.load(h)[1])[:2]; o=np.ascontiguousarray(np.asarray(C)[np.asarray(d)][...,:3][...,::-1]).astype(np.uint8)[:480,:640]; c=[count(run(m,o),o)[0] for m in M]; T+=np.array(c); print(f'{h:08X}: '+' | '.join(f'{a} / {b}' for a,b in c),flush=True)
    print('total: '+' | '.join(f'{a} / {b}' for a,b in T))
