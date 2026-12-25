from PIL import Image
im=Image.open('out/room/bg.png')
S=Image.new('RGB',(1300,640))
for i,b in enumerate([(120,150,280,310),(330,250,490,410)]): S.paste(im.crop(b).resize((640,640),0),(i*650,0))
S.save('out/zoom.png')
