from mnet import *
def gblur(a,s=1.2):
    k=torch.arange(-4,5,device=a.device,dtype=a.dtype); k=torch.exp(-k*k/(2*s*s)); k=k/k.sum(); c=a.shape[1]; a=F.pad(a,(4,4,4,4),mode='replicate'); return F.conv2d(F.conv2d(a,k.view(1,1,1,9).expand(c,1,1,9),groups=c),k.view(1,1,9,1).expand(c,1,9,1),groups=c)
def tfilter(cur,col,inv,iok,t=14/255):
    """The temporal filter: averages the neighbours' pixels at the place of each current pixel, where they look the same"""
    B,N,_,H,W=col.shape; g=torch.stack([(inv[...,0]*2+1)/W-1,(inv[...,1]*2+1)/H-1],-1).view(B*N,H,W,2); c=col.reshape(B*N,3,H,W); q=F.grid_sample(c,g,mode='bicubic',align_corners=False,padding_mode='border'); b=F.grid_sample(gblur(c),g,align_corners=False,padding_mode='border'); w=torch.exp(-((b-gblur(cur).repeat_interleave(N,0))**2).sum(1,keepdim=True)/(2*t*t))*gblur(iok.reshape(B*N,1,H,W),.8); s=(q*w).view(B,N,3,H,W).sum(1); return ((cur+s)/(1+w.view(B,N,1,H,W).sum(1))).clamp(0,1)
def inputs(raw,col,pos,ok,inv,iok):
    """What the model gets: the filtered frame, and everything collected on the fine grid, the raw frame included"""
    B,N,_,H,W=col.shape; cur=tfilter(raw,col,inv,iok); yy,xx=torch.meshgrid(torch.arange(H,device=raw.device,dtype=pos.dtype),torch.arange(W,device=raw.device,dtype=pos.dtype),indexing='ij'); own=torch.stack([xx,yy],-1)[None,None].expand(B,1,H,W,2)
    return cur,features(cur,torch.cat([raw[:,None],col],1),torch.cat([own,pos],1),torch.cat([torch.ones_like(ok[:,:1]),ok],1))
