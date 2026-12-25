"""Writes the lighting part as three ncnn models for realesrgan-ncnn-vulkan. Each gives a picture: coefficient * GAIN + 0.5. usage: export.py CHECKPOINT OUT UPSCALER"""
import sys,os,subprocess,numpy as np,torch,torch.nn as nn,cv2; sys.path.insert(0,'D:/neverhood-train/tex'); import tnet; from convert import test_image,FLOAT16
def write(m,base,part,gain):
    L=[]; nb=[0]
    def layer(k,i,o,*p): L.append(f'{k:<24} {k.lower()+"_"+str(len(L)):<24} {len(i)} {len(o)} '+' '.join([*i,*o,*p])); nb[0]+=len(o)
    with open(base+'.bin','wb') as f:
        def w(t,half=False):
            d=t.detach().cpu().numpy()
            if half: f.write(np.uint32(FLOAT16).tobytes())
            d=d.astype(np.float16 if half else np.float32).tobytes(); f.write(d+b'\0'*(-len(d)%4))
        n=[0]
        def chain(mods,b):
            for q in mods:
                n[0]+=1; o=f'b{n[0]}'
                if isinstance(q,nn.Conv2d): layer('Convolution',[b],[o],f'0={q.out_channels}','1=3',f'2={q.dilation[0]}',f'4={q.padding[0]}','5=1',f'6={q.weight.numel()}'); w(q.weight,True); w(q.bias)
                else: layer('PReLU',[b],[o],f'0={q.weight.numel()}'); w(q.weight)
                b=o
            return b
        layer('Input',[],['data']); layer('Split',['data'],['image','skip']); b=chain(m.net.body[:-1],'image'); layer('BinaryOp',[b],['half'],'0=2','1=1','2=5.000000e-01'); layer('Concat',['half','skip'],['both'])
        last=nn.Conv2d(m.look[-1].in_channels,3,3,1,1); last.weight.data=m.look[-1].weight.data[3*part:3*part+3].cpu()*gain; last.bias.data=m.look[-1].bias.data[3*part:3*part+3].cpu()*gain+.5
        b=chain([*m.look[:-1],last],'both'); layer('Interp',[b],['output'],'0=2','1=4.000000e+00','2=4.000000e+00')
    open(base+'.param','w',newline='\n').write(f'7767517\n{len(L)} {nb[0]}\n'+'\n'.join(L)+'\n')
if __name__=='__main__':
    ck,out,up=sys.argv[1:4]; os.makedirs(out,exist_ok=True); m=tnet.load_lit(ck); im=test_image(); cv2.imwrite(out+'/in.png',im); x=torch.from_numpy(im[...,::-1].copy()).permute(2,0,1)[None].float().cuda()/255; got={}; h=m.look.register_forward_hook(lambda *a:got.update(a=a[2]))
    with torch.no_grad(): m(x,torch.zeros(1,1,640,960).cuda())
    a=torch.nn.functional.interpolate(got['a'],scale_factor=4,mode='bilinear',align_corners=False)[0]; print('coefficients reach',a.abs().amax((1,2)).cpu().numpy().round(2)); G=[1.,1.,2.]
    for i,name in enumerate(('right','down','height')):
        write(m,f'{out}/neverhood-x4-light-{name}',i,G[i]); r=subprocess.run([up,'-i',out+'/in.png','-o',out+'/t.png','-m',out,'-n','neverhood-x4-light-'+name,'-s','4','-t','1024'],capture_output=True,text=True,errors='replace'); g=cv2.imread(out+'/t.png')
        if g is None: sys.exit(r.stderr[-600:])
        e=((a[3*i:3*i+3]*G[i]+.5).clamp(0,1)*255).permute(1,2,0).cpu().numpy()[...,::-1]; d=np.abs(g-e)[240:-240,240:-240]; print(name,'difference mean %.2f max %.0f of 255'%(d.mean(),d.max()),'spread',e.std().round(1))
