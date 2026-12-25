"""The converted lighting models against PyTorch, on the first room. usage: lightcheck.py CHECKPOINT"""
import sys; A=sys.argv[1:]; sys.argv=['x','l1b']; exec(open('texview.py').read().split("if __name__=='__main__'")[0])
import export,subprocess,os
O='D:/neverhood-train/light-models'; U=os.path.abspath('dl/esr/realesrgan-ncnn-vulkan.exe'); m=tnet.load_lit(f'D:/neverhood-train/runs/{A[0]}.pth'); im=room(0x4086520E); cv2.imwrite(O+'/room.png',im); got={}; m.look.register_forward_hook(lambda *a:got.update(a=a[2]))
with torch.no_grad(): m(torch.from_numpy(im[...,::-1].copy()).permute(2,0,1)[None].float().cuda()/255,torch.zeros(1,1,1920,2560).cuda())
a=torch.nn.functional.interpolate(got['a'].float(),scale_factor=4,mode='bilinear',align_corners=False)[0]; print('largest',a.abs().amax((1,2)).cpu().numpy().round(3),'99.9%',[round(float(np.quantile(a[i].abs().cpu().numpy()[::4,::4],.999)),3) for i in range(9)])
for i,n in enumerate(('right','down','height')):
    G=20.; export.write(m,f'{O}/neverhood-x4-light-{n}',i,G); r=subprocess.run([U,'-i',O+'/room.png','-o',O+'/t.png','-m',O,'-n','neverhood-x4-light-'+n,'-s','4','-t','1024'],capture_output=True,text=True,errors='replace'); g=cv2.imread(O+'/t.png').astype(float); e=((a[3*i:3*i+3]*G+.5).clamp(0,1)*255).permute(1,2,0).cpu().numpy()[...,::-1]; d=np.abs(g-e)[240:-240,240:-240]; print(n,'gain %.1f, difference mean %.2f max %.0f of 255, spread of the picture %.1f'%(G,d.mean(),d.max(),e.std()))
