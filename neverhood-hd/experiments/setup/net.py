import torch,torch.nn as nn,torch.nn.functional as F
class Compact(nn.Module):
    """SRVGGNetCompact from Real-ESRGAN (BSD-3-Clause, Xintao Wang)"""
    def __init__(s,nf=64,nc=32,up=4):
        super().__init__(); s.up=up; b=[nn.Conv2d(3,nf,3,1,1),nn.PReLU(nf)]
        for _ in range(nc): b+=[nn.Conv2d(nf,nf,3,1,1),nn.PReLU(nf)]
        s.body=nn.ModuleList(b+[nn.Conv2d(nf,3*up*up,3,1,1)]); s.upsampler=nn.PixelShuffle(up)
    def forward(s,x):
        o=x
        for l in s.body: o=l(o)
        return s.upsampler(o)+F.interpolate(x,scale_factor=s.up,mode='nearest')
from torch.nn.utils import spectral_norm as sn
class Disc(nn.Module):
    def __init__(s,n=48):
        super().__init__(); s.a=nn.Conv2d(3,n,3,1,1); s.d1=sn(nn.Conv2d(n,n*2,4,2,1,bias=False)); s.d2=sn(nn.Conv2d(n*2,n*4,4,2,1,bias=False)); s.d3=sn(nn.Conv2d(n*4,n*8,4,2,1,bias=False))
        s.u1=sn(nn.Conv2d(n*8,n*4,3,1,1,bias=False)); s.u2=sn(nn.Conv2d(n*4,n*2,3,1,1,bias=False)); s.u3=sn(nn.Conv2d(n*2,n,3,1,1,bias=False)); s.o=nn.Sequential(sn(nn.Conv2d(n,n,3,1,1,bias=False)),nn.LeakyReLU(.2),nn.Conv2d(n,1,3,1,1))
    def forward(s,x):
        l=lambda v:F.leaky_relu(v,.2); u=lambda v:F.interpolate(v,scale_factor=2,mode='bilinear',align_corners=False)
        a=l(s.a(x)); b=l(s.d1(a)); c=l(s.d2(b)); d=l(s.d3(c)); d=l(s.u1(u(d)))+c; d=l(s.u2(u(d)))+b; d=l(s.u3(u(d)))+a; return s.o(d)
