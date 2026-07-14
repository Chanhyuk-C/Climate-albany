import os; os.environ['OMP_NUM_THREADS']='2'
import numpy as np, xarray as xr
from scipy import stats
G=9.80665; Y0,Y1=1982,2023; YEARS=np.arange(Y0,Y1+1); N=len(YEARS)
DAILY="/data1/ERA5/pressure_level/daily_1.0/000.priors"
KJ=(35,50,120,145); EA=(30,40,100,120)
xs=YEARS-YEARS.mean()
def dt(a):
    if a.ndim==1: return a-np.polyval(np.polyfit(xs,a,1),xs)
    b=np.polyfit(xs,a.reshape(N,-1),1); return a-(np.outer(xs,b[0])+b[1]).reshape(a.shape)
def stdz(a): d=dt(a); return (d-d.mean())/d.std()
z2=[];z5=[];z8=[]
for y in YEARS:
    ds=xr.open_dataset(f"{DAILY}/ERA5davg_{y}.nc")
    s=dict(latitude=slice(70,10),longitude=slice(90,175),time=slice(f"{y}-07-01",f"{y}-08-31"))
    z2.append((ds['z'].sel(level=200,**s).mean('time')/G).values)
    z5.append((ds['z'].sel(level=500,**s).mean('time')/G).values)
    z8.append((ds['z'].sel(level=850,**s).mean('time')/G).values)
    lat=ds['z'].sel(latitude=slice(70,10)).latitude.values; lon=ds['z'].sel(longitude=slice(90,175)).longitude.values
    ds.close()
z2,z5,z8=map(np.array,(z2,z5,z8))
def bx(f,b):
    la=(lat>=b[0])&(lat<=b[1]); lo=(lon>=b[2])&(lon<=b[3]); w=np.cos(np.deg2rad(lat[la]))[:,None]
    return (f[:,la][:,:,lo]*w[None]).sum((1,2))/(w.sum()*lo.sum())
kj=stdz(bx(z2,KJ)); ea=stdz(bx(z2,EA))
def reg(field,idx): return (dt(field)*idx[:,None,None]).mean(0)
def peak(r):
    i,j=np.unravel_index(np.nanargmax(r),r.shape); return lat[i],lon[j],r[i,j]
print("r(KJ_idx, EA_idx) =",round(stats.pearsonr(dt(bx(z2,KJ)),dt(bx(z2,EA)))[0],3))
for lv,zz in [("Z200",z2),("Z500",z5),("Z850",z8)]:
    rk=reg(zz,kj); re=reg(zz,ea)
    pk=peak(rk); pe=peak(re)
    # pattern corr over the high region (25-52N,100-150E)
    la=(lat>=25)&(lat<=52); lo=(lon>=100)&(lon<=150); m=np.ix_(la,lo)
    pc=stats.pearsonr(rk[m].ravel(),re[m].ravel())[0]
    print(f"{lv}: KJ-high peak=({pk[0]:.0f}N,{pk[1]:.0f}E,{pk[2]:.0f}m)  EA-high peak=({pe[0]:.0f}N,{pe[1]:.0f}E,{pe[2]:.0f}m)  patternR={pc:+.2f}")
# own-box vertical amplitude (barotropicity)
def ampl(idx,box):
    r2=reg(z2,idx);r5=reg(z5,idx);r8=reg(z8,idx)
    la=(lat>=box[0])&(lat<=box[1]);lo=(lon>=box[2])&(lon<=box[3]);w=np.cos(np.deg2rad(lat[la]))[:,None]
    f=lambda r:(r[la][:,lo]*w).sum()/(w.sum()*lo.sum())
    return f(r2),f(r5),f(r8)
print("KJ high  Z200/500/850 =",[round(v,1) for v in ampl(kj,KJ)])
print("EA high  Z200/500/850 =",[round(v,1) for v in ampl(ea,EA)])
