#!/usr/bin/env python3
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

BASE="/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
OUT=BASE+"/004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY"
files=[("(a) VOE-only: zonal extension pathway","SUPPLEMENTARY/FigS12_VOE_CompositeEvolution.png"),
       ("(b) VON-only: northward alignment pathway","SUPPLEMENTARY/FigS13_VON_CompositeEvolution.png")]
def load_trim(name, keep_fraction=1.0):
    im=Image.open(f"{OUT}/{name}").convert("RGB")
    if keep_fraction < 1: im=im.crop((0,0,im.width,int(im.height*keep_fraction)))
    a=np.asarray(im); mask=np.any(a<248,axis=2); yy,xx=np.where(mask)
    return a[max(0,yy.min()-8):min(a.shape[0],yy.max()+9),
             max(0,xx.min()-8):min(a.shape[1],xx.max()+9)]

fig,axes=plt.subplots(2,1,figsize=(18,6.8))
for i,(ax,(title,name)) in enumerate(zip(axes,files)):
    ax.imshow(load_trim(name,1.0 if i==0 else .67)); ax.axis("off")
    ax.set_title(title,loc="left",fontsize=14,fontweight="bold",pad=4)
fig.suptitle("Distinct atmospheric evolution of VOE and VON events",fontsize=17,fontweight="bold",y=.995)
fig.tight_layout(rect=[0,0,1,.96],h_pad=.25)
for ext in ["png","pdf"]:
    fig.savefig(f"{OUT}/Fig5_VOE_VON_Evolution.{ext}",dpi=450,bbox_inches="tight",pad_inches=.03,facecolor="white")
plt.close(fig)
