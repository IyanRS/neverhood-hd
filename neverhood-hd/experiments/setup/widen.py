"""Grows a Compact model: more channels, starts with exactly the same results."""
import sys,torch; sys.path.insert(0,'D:/neverhood-hd/repo/neverhood-hd/training'); from network import Compact,load_compact
torch.manual_seed(0); a=load_compact(sys.argv[1]); F=int(sys.argv[3]); n=a.body[0].out_channels; L=(len(a.body)-1)//2-1; b=Compact(F,L,a.scale)
with torch.no_grad():
    for i,(p,q) in enumerate(zip(a.body,b.body)):
        if isinstance(p,torch.nn.PReLU): q.weight.fill_(.2); q.weight[:n]=p.weight; continue
        first,last=i==0,i==len(a.body)-1; o,k=p.weight.shape[:2]; q.weight.mul_(.5); q.bias.zero_(); q.weight[:o,:k]=p.weight; q.bias[:o]=p.bias
        if not first: q.weight[:o,k:]=0          # the new channels don't change the old ones yet
x=torch.rand(2,3,40,40); d=(a(x)-b(x)).abs().max().item(); P=lambda m:sum(v.numel() for v in m.parameters()); print(f'{n} -> {F} channels, {P(a)/1e6:.2f}M -> {P(b)/1e6:.2f}M parameters, largest difference {d:.1e}'); assert d<1e-3; torch.save({'params':b.state_dict()},sys.argv[2])
