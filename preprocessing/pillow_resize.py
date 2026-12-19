import io,numpy as np
from PIL import Image,ImageOps
def fast(blob):
    with Image.open(io.BytesIO(blob)) as raw:
        im = ImageOps.exif_transpose(raw).convert("RGB")
        w,h = im.size
        a,b = w*224//min(w,h), h*224//min(w,h)
        im = im.resize((a,b), Image.Resampling.BILINEAR)
        x,y = round((a-224)/2),round((b-224)/2)
        return (np.asarray(im.crop((x,y,x+224,y+224)),dtype=np.float32)/np.float32(255))[None]

