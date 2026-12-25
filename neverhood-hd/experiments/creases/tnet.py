import sys,torch,torch.nn as nn,torch.nn.functional as F
sys.path.insert(0,'D:/neverhood-hd/repo/neverhood-hd/training'); from network import load_compact
class Textured(nn.Module):
    """The small model, with the skin of the clay as a second input at the final size."""
    def __init__(s,start):
        super().__init__(); s.net=load_compact(start); n=s.net.body[0].out_channels; s.extra=nn.Sequential(nn.Conv2d(16,n,3,1,1),nn.PReLU(n),nn.Conv2d(n,n,3,1,1)); nn.init.zeros_(s.extra[2].weight); nn.init.zeros_(s.extra[2].bias)
    def forward(s,x,skin):
        b=s.net.body; o=b[0](x)+s.extra(F.pixel_unshuffle(skin,4))
        for l in b[1:]: o=l(o)
        return s.net.upsampler(o)+F.interpolate(x,scale_factor=4,mode='nearest')
def load(p,start='D:/neverhood-train/runs/d6.pth'): m=Textured(start); m.load_state_dict(torch.load(p,map_location='cpu',weights_only=True)); return m.cuda().eval()
def slopes(s):
    """How the fine skin rises to the right and downwards, and its height"""
    p=F.pad(s,(1,1,1,1),mode='replicate'); return torch.cat([(p[:,:,1:-1,2:]-p[:,:,1:-1,:-2])*2.5,(p[:,:,2:,1:-1]-p[:,:,:-2,1:-1])*2.5,s],1)
class Lit(nn.Module):
    """The small model unchanged. A small part looks at the picture and says how a slope to the right, a slope downwards and a height change each color there."""
    def __init__(s,start,n=48):
        super().__init__(); s.net=load_compact(start).requires_grad_(False); c=s.net.body[0].out_channels; s.look=nn.Sequential(nn.Conv2d(c+3,n,3,1,1),nn.PReLU(n),nn.Conv2d(n,n,3,1,2,2),nn.PReLU(n),nn.Conv2d(n,n,3,1,4,4),nn.PReLU(n),nn.Conv2d(n,n,3,1,8,8),nn.PReLU(n),nn.Conv2d(n,n,3,1,4,4),nn.PReLU(n),nn.Conv2d(n,9,3,1,1)); nn.init.zeros_(s.look[-1].weight); nn.init.zeros_(s.look[-1].bias)
    def forward(s,x,skin,parts=False):
        o=x
        for l in s.net.body[:-1]: o=l(o)
        k=s.net.upsampler(s.net.body[-1](o))+F.interpolate(x,scale_factor=4,mode='nearest'); a=F.interpolate(s.look(torch.cat([o*.5,x],1)),scale_factor=4,mode='bilinear',align_corners=False); g=slopes(skin); t=sum(a[:,3*i:3*i+3]*g[:,i:i+1] for i in range(3))
        return (k,t) if parts else k+t
def load_lit(p,start='D:/neverhood-train/runs/d6.pth'): m=Lit(start); m.load_state_dict(torch.load(p,map_location='cpu',weights_only=True)); return m.cuda().eval()
