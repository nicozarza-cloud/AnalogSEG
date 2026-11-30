import subprocess,sys
from PIL import Image, ImageDraw
rows=[l.split("|") for l in open(sys.argv[1]).read().strip().splitlines()]
ps=[0,0.2,0.4,0.5,0.6,0.8,1]
sheet=Image.new("RGB",(120+len(ps)*164,len(rows)*94),"white");d=ImageDraw.Draw(sheet)
for r,(lab,exe,a) in enumerate(rows):
  d.text((4,r*94+40),lab,fill="black")
  for c,p in enumerate(ps):
    out=subprocess.run(["./"+exe]+a.split()+[f"p={p}"],capture_output=True).stdout
    open("x.ppm","wb").write(out); sheet.paste(Image.open("x.ppm").resize((160,90)),(120+c*164,r*94+2))
sheet.save(sys.argv[2])
