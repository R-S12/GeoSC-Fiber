"""Source-style red/green overlays and transparent consensus diagnostic panels.

Input masks must be original H x W. No evaluation truth is invented for train
images. PIL-only rendering avoids a GUI and retains TP/FP/FN conventions.
"""
from pathlib import Path
import textwrap
import numpy as np
from PIL import Image, ImageDraw, ImageFont

RED=np.array([230,25,75],dtype=np.uint8)
GREEN=np.array([60,180,75],dtype=np.uint8)
BLUE=np.array([0,130,200],dtype=np.uint8)
YELLOW=np.array([245,180,35],dtype=np.uint8)


def rgb_image(image):
    if isinstance(image,Image.Image): return image.convert('RGB')
    array=np.asarray(image)
    if array.dtype==bool: array=array.astype('uint8')*255
    elif array.dtype.kind=='f' and array.max(initial=0)<=1: array=(array*255).astype('uint8')
    else: array=np.clip(array,0,255).astype('uint8')
    return Image.fromarray(array).convert('RGB')


def binary(mask,size):
    array=np.asarray(mask)
    if array.ndim!=2 or array.shape!=(size[1],size[0]):
        raise ValueError(f'Expected original HxW mask {(size[1],size[0])}, got {array.shape}')
    if not set(np.unique(array).tolist()).issubset({0,1,255,False,True}):
        raise ValueError('Visualize an explicitly thresholded binary mask, not probabilities or logits')
    return array>0


def overlay(image,mask,color=RED,alpha=.45):
    rgb=np.asarray(rgb_image(image)).copy(); selected=binary(mask,(rgb.shape[1],rgb.shape[0]))
    rgb[selected]=np.round((1-alpha)*rgb[selected]+alpha*color).astype('uint8')
    return Image.fromarray(rgb)


def confusion_image(image,pred,gt):
    rgb=np.asarray(rgb_image(image)).copy(); size=(rgb.shape[1],rgb.shape[0])
    p=binary(pred,size); g=binary(gt,size)
    for selected,color in ((p&g,GREEN),(p&~g,RED),(~p&g,BLUE)):
        rgb[selected]=np.round(.3*rgb[selected]+.7*color).astype('uint8')
    return Image.fromarray(rgb)


def font(size=16):
    paths=[r'C:\Windows\Fonts\msyh.ttc',r'C:\Windows\Fonts\simsun.ttc',r'C:\Windows\Fonts\arial.ttf',
           '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf']
    for path in paths:
        if Path(path).is_file(): return ImageFont.truetype(path,size)
    return ImageFont.load_default()


def panel(images,labels,out_path,title='',footer='',max_width=390):
    if len(images)!=len(labels) or not images: raise ValueError('Panel images/labels must match')
    converted=[rgb_image(i) for i in images]
    ratio=converted[0].height/converted[0].width
    width=max(120,min(max_width,converted[0].width)); height=max(80,int(round(width*ratio)))
    pad=10; head=50 if title else 20; label_height=44; foot=38 if footer else 14
    canvas=Image.new('RGB',(pad+len(images)*(width+pad),head+label_height+height+foot),(248,249,251))
    draw=ImageDraw.Draw(canvas); title_font=font(17); small=font(14)
    if title: draw.text((pad,8),str(title)[:200],fill=(15,45,70),font=title_font)
    for i,(im,label) in enumerate(zip(converted,labels)):
        x=pad+i*(width+pad)
        for j,line in enumerate(textwrap.wrap(label,width=max(15,width//8))[:2]):
            draw.text((x,head+j*18),line,fill=(15,45,70),font=small)
        im=im.resize((width,height),Image.Resampling.LANCZOS)
        canvas.paste(im,(x,head+label_height))
        draw.rectangle((x-1,head+label_height-1,x+width,head+label_height+height),outline=(35,60,80),width=1)
    if footer: draw.text((pad,head+label_height+height+8),footer,fill=(35,45,55),font=small)
    path=Path(out_path); path.parent.mkdir(parents=True,exist_ok=True); canvas.save(path)
    return path


def save_prediction_panel(image,pred,out_path,gt=None,title=''):
    im=rgb_image(image); p=binary(pred,im.size)
    if gt is None:
        masks=Image.fromarray(p.astype('uint8')*255)
        return panel([im,masks,overlay(im,p)],['Original image','Predicted binary mask','Prediction overlay'],out_path,title,
            'No manual reference supplied: no ground-truth panel or accuracy metric is shown.')
    g=binary(gt,im.size)
    return panel([im,overlay(im,g,GREEN),overlay(im,p,RED),confusion_image(im,p,g)],
        ['Original image','Manual reference','Model prediction','Pixel-wise confusion'],out_path,title,
        'TP = green   FP = red   FN = blue   Uncoloured = TN')


def save_pseudo_panel(image,kmeans,spectral,consensus,final,out_path,title='',disagreement=None,gray_pass=None,roi=None,
                      *,consensus_only=False):
    im=rgb_image(image); k=binary(kmeans,im.size); m=binary(spectral,im.size)
    c=binary(consensus,im.size); f=binary(final,im.size)
    if not np.array_equal(c,k&m): raise ValueError('Consensus must equal KMeans AND spectral foreground')
    xor=k^m
    if disagreement is not None and not np.array_equal(binary(disagreement,im.size),xor):
        raise ValueError('Disagreement must equal KMeans XOR spectral')
    valid=np.ones_like(c) if roi is None else binary(roi,im.size)
    if consensus_only and not np.array_equal(f,c&valid): raise ValueError('Consensus-only mask must equal agreed foreground inside the ROI')
    if np.any((c&valid)&~f): raise ValueError('Final mask must retain agreed foreground inside the ROI')
    if np.any(f&(~(c|xor)|~valid)): raise ValueError('Final mask cannot include agreed background or pixels outside the ROI')
    agree=np.asarray(im).copy(); agree[c]=np.round(.35*agree[c]+.65*GREEN).astype('uint8')
    both_bg=~k&~m; agree[both_bg]=np.round(.65*agree[both_bg]+.35*BLUE).astype('uint8')
    disagree_view=overlay(im,xor,YELLOW,.65)
    images=[im,overlay(im,k),overlay(im,m),Image.fromarray(agree),disagree_view]
    labels=['Original image','KMeans foreground','Spectral foreground','Consensus: FG green / BG blue',
            'Disagreement candidates']
    if gray_pass is not None:
        scored=binary(gray_pass,im.size)
        if np.any(c&~scored) or np.any(scored&~(c|xor)) or np.any(f&~scored): raise ValueError('Invalid score-stage foreground')
        images.append(overlay(im,scored)); labels.append('After grayscale scoring')
    images.append(overlay(im,f)); labels.append('Selected final pseudo-mask')
    note=('Consensus-only ablation: all disagreement remains background.' if consensus_only
          else 'Agreements are fixed. Only disagreement candidates are scored and filtered.')
    return panel(images,labels,out_path,title,note,max_width=330)
