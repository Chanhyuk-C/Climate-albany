#!/usr/bin/env python3
import os, sys, warnings
os.environ["OMP_NUM_THREADS"]="2"; warnings.filterwarnings("ignore")
sys.path.insert(0,"/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought/004.Teleconnection/figure01/EastAsia/true_vertical_overlap")
import numpy as np, pandas as pd, xarray as xr
from scipy import stats, signal
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import Rectangle
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from fig_style_refined import *

apply_style()
plt.rcParams.update({"font.size":14,"axes.labelsize":14,"axes.titlesize":15,
                     "xtick.labelsize":14,"ytick.labelsize":14,"legend.fontsize":14})

G=9.80665; Y0,Y1=1982,2025
BASE="/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
ZF=BASE+"/004.Teleconnection/data/ERA5-z500_pentad_19802025.nc"
HF=BASE+"/003.Heatwave_Prcp/000.data/02.For_Satellite/ERA5-land_RZ_pentad_Flash_drought_19802025.nc"
OUT=BASE+"/004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY"
REG={"Mongolia":(slice(42,50),slice(85,110),"#8C6D31"),"SE China":(slice(25,35),slice(105,122),"#C62828"),
     "Korea":(slice(33,38),slice(125,130),"#1455A3"),"Japan":(slice(30,40),slice(130,142),"#2E7D32")}
years=np.arange(Y0,Y1+1)

def dt(v):
    s,*_=stats.linregress(years,v); return v-s*(years-years.mean())
def zscore(v): return (v-np.mean(v))/np.std(v,ddof=1)
def setup(ax):
    ax.set_extent([90,150,15,60],crs=PROJ)
    ax.add_feature(cfeature.LAND.with_scale("50m"),facecolor="#F2F1ED")
    ax.add_feature(cfeature.OCEAN.with_scale("50m"),facecolor="white")
    ax.coastlines("50m",lw=.55,color="#333")
    ax.add_feature(cfeature.BORDERS.with_scale("50m"),lw=.28,edgecolor="#777")
    ax.set_xticks([90,105,120,135,150],crs=PROJ)
    ax.set_yticks([20,30,40,50,60],crs=PROJ)
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(labelsize=14,length=4,width=0.8)
    gl=ax.gridlines(draw_labels=False,linewidth=0.2,color="#BEBEBE",alpha=0.45)
    gl.xlocator=mticker.FixedLocator([90,105,120,135,150])
    gl.ylocator=mticker.FixedLocator([20,30,40,50,60])

ds=xr.open_dataset(ZF); z=(ds.z.sel(time=slice(str(Y0),str(Y1)),lat=slice(15,60),lon=slice(90,150))/G).load(); ds.close()
t=pd.to_datetime(z.time.values); ja=(t.month>=7)&(t.month<=8)
ann=z.isel(time=ja).groupby("time.year").mean("time").sel(year=years)
x=signal.detrend(ann.values-ann.values.mean(0),axis=0); nt,ny,nx=x.shape
w=np.sqrt(np.cos(np.deg2rad(ann.lat.values)))[:,None]; flat=x.reshape(nt,-1); xw=flat*np.broadcast_to(w,(ny,nx)).ravel()
ev,U=np.linalg.eigh(xw@xw.T); ii=np.argsort(ev)[::-1]; ev=ev[ii]; U=U[:,ii]
pcs=[]; pats=[]; vf=[]
for k in range(3):
    pc=U[:,k]*np.sqrt(max(ev[k],0)); pc=zscore(pc); pat=(pc@flat/(pc@pc)).reshape(ny,nx)
    iy,ix=np.unravel_index(np.argmax(abs(pat)),pat.shape)
    if k==1: pc=-pc; pat=-pat
    elif pat[iy,ix]<0: pc=-pc; pat=-pat
    pcs.append(pc); pats.append(pat); vf.append(ev[k]/ev.sum())

ds=xr.open_dataset(HF); h=ds.HFD.sel(time=slice(str(Y0),str(Y1))).load(); ds.close()
ht=pd.to_datetime(h.time.values); hm=(ht.month>=7)&(ht.month<=8); h=h.isel(time=hm); hy=ht[hm].year
metrics={}
for rn,(la,lo,col) in REG.items():
    q=h.sel(lat=la,lon=lo); freq=[]; dur=[]; short=[]
    for y in years:
        a=q.isel(time=hy==y).values>.5; onset=a.copy(); onset[1:]=a[1:]&~a[:-1]
        freq.append(onset.sum(0).mean()); dur.append(a.sum(0).mean())
        cnt=np.zeros(a.shape[1:])
        for j in range(a.shape[1]):
            for i in range(a.shape[2]):
                d=np.diff(np.r_[False,a[:,j,i],False].astype(int)); lens=np.where(d==-1)[0]-np.where(d==1)[0]; cnt[j,i]=np.sum(lens<=3)
        short.append(cnt.mean())
    metrics[(rn,"freq")]=dt(np.array(freq)); metrics[(rn,"dur")]=dt(np.array(dur)); metrics[(rn,"short")]=dt(np.array(short))

fig=plt.figure(figsize=(17.8,11))
gs=fig.add_gridspec(2,3,left=.055,right=.985,top=.93,bottom=.08,hspace=.32,wspace=.22)
v=max(15,5*np.ceil(np.percentile(np.abs(np.asarray(pats)),98)/5)); lev=np.linspace(-v,v,17)
letters="abcdef"

for k in range(3):
    ax=fig.add_subplot(gs[0,k],projection=PROJ); setup(ax)
    cf=ax.contourf(ann.lon,ann.lat,pats[k],levels=lev,cmap=CMAP_DIV,extend="both",transform=PROJ)
    for rn,(la,lo,col) in REG.items():
        ax.add_patch(Rectangle((lo.start,la.start),lo.stop-lo.start,la.stop-la.start,fill=False,ec="black",lw=1.1,transform=PROJ,zorder=8))
    ax.set_title(f"({letters[k]}) Detrended Z500 EOF{k+1} ({vf[k]*100:.1f}%)",loc="left",fontweight="bold",pad=5)

r0_bot=gs[0,0].get_position(fig).y0
cax=fig.add_axes([.22,r0_bot-0.025,.60,.013])
cb=fig.colorbar(cf,cax=cax,orientation="horizontal",extend="both")
cb.set_label("Z500 regression (gpm per 1 SD PC)",fontsize=14,labelpad=1)
cb.ax.tick_params(labelsize=14); cb.outline.set_linewidth(0.45)

# Compute all HFD standardized to find common ylim
cfg=[[("Mongolia","short")],[("Korea","dur"),("Japan","dur")],[("SE China","dur")]]
legend_locs=["upper right","upper right","upper left"]
all_hfd_std=[]
for k,series in enumerate(cfg):
    for rn,met in series:
        all_hfd_std.append(zscore(metrics[(rn,met)]))
hfd_ylim=max(max(abs(np.min(a)),abs(np.max(a))) for a in all_hfd_std)*1.1

ax2_list=[]
for k,series in enumerate(cfg):
    ax=fig.add_subplot(gs[1,k])
    pc=pcs[k]
    ax.bar(years,pc,color=np.where(pc>=0,"#C62828","#1565C0"),alpha=.7,width=.78)
    ax.axhline(0,color="#333",lw=.8)
    ax.set_ylabel(f"PC{k+1} (standardized)",fontsize=14)
    ax.set_xlim(Y0-1,Y1+1)
    ax.tick_params(labelsize=14)
    ax2=ax.twinx()
    for rn,met in series:
        col=REG[rn][2]
        yy=zscore(metrics[(rn,met)])
        r,p=stats.pearsonr(pc,yy)
        star="***" if p<.001 else "**" if p<.01 else "*" if p<.05 else ""
        ax2.plot(years,yy,color=col,lw=2.0,label=f"{rn} r={r:+.2f}{star}")
    ax2.spines["top"].set_visible(False)
    ax2.tick_params(labelsize=14)
    pc_max=max(abs(ax.get_ylim()[0]),abs(ax.get_ylim()[1]))
    ax.set_ylim(-pc_max,pc_max)
    ax2.set_ylim(-hfd_ylim,hfd_ylim)
    ax2.set_ylabel("HFD anomaly (standardized)",fontsize=14)
    h1,l1=ax.get_legend_handles_labels(); h2,l2=ax2.get_legend_handles_labels()
    ax.legend(h2,l2,frameon=False,fontsize=14,loc=legend_locs[k],handlelength=1.5)
    ax.set_title(f"({letters[k+3]}) PC{k+1} and regional HFD",loc="left",fontweight="bold",pad=5)
    ax.grid(axis="y",color="#D0D0D0",lw=.35,alpha=.65)
    ax.spines[["top","right"]].set_visible(False)

fig.suptitle("Regional decomposition of East Asian circulation and HFD (JA 1982-2025)",fontsize=16,fontweight="bold")
for ext in ["png","pdf"]:
    fig.savefig(f"{OUT}/Fig2_Regional_EOF_HFD.{ext}",dpi=450,bbox_inches="tight",pad_inches=.04,facecolor="white")
plt.close(fig); print("Saved Fig2_Regional_EOF_HFD")
