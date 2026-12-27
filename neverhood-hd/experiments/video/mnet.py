import sys,os,torch,torch.nn as nn,torch.nn.functional as F
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))+'/../../training'); from network import Compact,load_compact
def splat(col,pos,w,s=4):
    """col B,N,3,H,W  pos B,N,H,W,2 (small pixels of the current frame)  w B,N,H,W -> colours and weights on the s-times finer grid"""
    B,N,_,H,W=col.shape; X=(pos[...,0]+.5)*s-.5; Y=(pos[...,1]+.5)*s-.5; x0,y0=X.floor(),Y.floor(); fx,fy=X-x0,Y-y0; HS,WS=H*s,W*s; acc=col.new_zeros(B,4,HS*WS); C=torch.cat([col,torch.ones_like(col[:,:,:1])],2)
    for dx in(0,1):
        for dy in(0,1):
            xi,yi=(x0+dx).long(),(y0+dy).long(); k=w*(fx if dx else 1-fx)*(fy if dy else 1-fy)*((xi>=0)&(xi<WS)&(yi>=0)&(yi<HS)); i=(yi.clamp(0,HS-1)*WS+xi.clamp(0,WS-1)).view(B,1,-1).expand(-1,4,-1); acc.scatter_add_(2,i,(C*k[:,:,None]).permute(0,2,1,3,4).reshape(B,4,-1))
    acc=acc.view(B,4,HS,WS); return acc[:,:3],acc[:,3:]
def gate(col,pos,cur,t=.07):
    """How much a neighbour's pixel looks like the current frame at its place, ignoring the dithering"""
    B,N,_,H,W=col.shape; bl=lambda a:F.avg_pool2d(F.pad(a,(2,2,2,2),mode='replicate'),5,1); g=torch.stack([(pos[...,0]*2+1)/W-1,(pos[...,1]*2+1)/H-1],-1).view(B*N,H,W,2); q=F.grid_sample(bl(cur)[:,None].expand(-1,N,-1,-1,-1).reshape(B*N,3,H,W),g,align_corners=False,padding_mode='border'); return torch.exp(-((q-bl(col.reshape(B*N,3,H,W)))**2).mean(1)/(2*t*t)).view(B,N,H,W)
def features(cur,col,pos,ok):
    w=ok*gate(col,pos,cur); c,a=splat(col,pos,w); base=F.interpolate(cur,scale_factor=4,mode='bilinear',align_corners=False); c1,a1=[F.avg_pool2d(F.pad(v,(2,2,2,2)),5,1) for v in(c,a)]; r=torch.where(a>.05,c/a.clamp(min=.05)-base,torch.zeros_like(base)); r1=torch.where(a1>.02,c1/a1.clamp(min=.02)-base,torch.zeros_like(base))
    return torch.cat([F.pixel_unshuffle(r,4),F.pixel_unshuffle((a+1).log2()*.5,4),F.avg_pool2d(r1,4),F.avg_pool2d((a1*25+1).log2()*.2,4)],1)     # 48+16+3+1
class Multi(nn.Module):
    def __init__(s,start):
        super().__init__(); s.net=load_compact(start); n=s.net.body[0].out_channels; s.extra=nn.Sequential(nn.Conv2d(68,n,3,1,1),nn.PReLU(n),nn.Conv2d(n,n,3,1,1)); nn.init.zeros_(s.extra[2].weight); nn.init.zeros_(s.extra[2].bias)
    def forward(s,cur,feat):
        b=s.net.body; o=b[0](cur)+(s.extra(feat) if feat is not None else 0)
        for l in b[1:]: o=l(o)
        return s.net.upsampler(o)+F.interpolate(cur,scale_factor=4,mode='nearest')
