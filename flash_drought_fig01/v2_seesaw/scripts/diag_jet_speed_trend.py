import os
os.environ["OMP_NUM_THREADS"]="2"; os.environ["MKL_NUM_THREADS"]="2"
import numpy as np, xarray as xr
from scipy import stats
import warnings; warnings.filterwarnings("ignore")

UWD_DIR = "/data1/ERA5/pressure_level/monthly_1.0/u_component_of_wind/dataset"
YEARS = np.arange(1982, 2024)

print("Loading U200...")
u_ja_all = []; lat_g = lon_g = None
for yr in YEARS:
    u2 = []
    for mo in [7,8]:
        dsu = xr.open_dataset(f"{UWD_DIR}/ERA5m_{yr}{mo:02d}.nc")
        u = dsu["u"].squeeze()
        if lat_g is None: lat_g=u.latitude.values; lon_g=u.longitude.values
        lv="level" if "level" in u.dims else "pressure_level"
        u2.append(u.sel({lv:200}).values); dsu.close()
    u_ja_all.append(np.mean(u2,0))
u_ja_all = np.array(u_ja_all)

def wm(u3d, lat, la0, la1, lo0, lo1):
    lm=(lat>=la0)&(lat<=la1); om=(lon_g>=lo0)&(lon_g<=lo1)
    w=np.cos(np.deg2rad(lat[lm]))
    out=[]
    for i in range(len(u3d)):
        sub=u3d[i][lm,:][:,om]
        wt=np.broadcast_to(w[:,None],sub.shape).copy()
        wt[np.isnan(sub)]=0.0; tw=wt.sum()
        out.append(np.nansum(sub*wt)/tw if tw>0 else np.nan)
    return np.array(out)

def sig(p): return "***" if p<0.001 else "**" if p<0.01 else "*" if p<0.05 else "n.s."

boxes = [
    ("EAJ exit (Lin2024: 38.5-44.5N, 90-123E)", 38.5, 44.5,  90, 123),
    ("EAJ broad (35-50N, 80-130E)",              35.0, 50.0,  80, 130),
    ("WPJ       (30-40N, 130-170E)",             30.0, 40.0, 130, 170),
    ("KJ sector (35-50N, 120-160E)",             35.0, 50.0, 120, 160),
    ("SEC sector(25-40N, 90-130E)",              25.0, 40.0,  90, 130),
]

print("\n=== Jet 속도(U200) 평균 추세 ===")
for name, la0, la1, lo0, lo1 in boxes:
    ts = wm(u_ja_all, lat_g, la0, la1, lo0, lo1)
    sl,_,r,p,_ = stats.linregress(YEARS, ts)
    mid = 21
    p1 = np.mean(ts[:mid]); p2 = np.mean(ts[mid:])
    print(f"\n  {name}")
    print(f"    mean={np.mean(ts):+.3f} m/s  trend={sl*10:+.4f} m/s/decade  {sig(p)}")
    print(f"    P1(1982-2002)={p1:+.3f}  P2(2003-2023)={p2:+.3f}  diff={p2-p1:+.3f}")

# 십년별 평균
eaj = wm(u_ja_all, lat_g, 38.5, 44.5, 90, 123)
print("\n=== EAJ exit (Lin2024 정의) 십년별 평균/std ===")
for y0, y1 in [(1982,1991),(1992,2001),(2002,2011),(2012,2023)]:
    m = (YEARS>=y0)&(YEARS<=y1)
    print(f"  {y0}-{y1}: mean={np.mean(eaj[m]):+.3f} m/s  std={np.std(eaj[m],ddof=1):.3f} m/s")

# 전체 시계열 출력
print("\n=== EAJ exit 연도별 속도 ===")
for yr, val in zip(YEARS, eaj):
    print(f"  {yr}: {val:+.2f}")
