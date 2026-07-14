import os
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'

import numpy as np, xarray as xr
from scipy import stats
import pandas as pd
import warnings; warnings.filterwarnings('ignore')

BASE    = '/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought'
GPH_DIR = '/data1/ERA5/pressure_level/monthly_1.0/geopotential/dataset'
HFD_NC  = f'{BASE}/003.Heatwave_Prcp/000.data/02.For_Satellite/ERA5-land_RZ_pentad_Flash_drought_19802025.nc'
YEARS   = np.arange(1982, 2024)

def detrend(yr, v): return v - np.polyval(np.polyfit(yr, v, 1), yr)
def lwm(d2, la, lo, a, b, c, d):
    lm=(la>=a)&(la<=b); om=(lo>=c)&(lo<=d)
    sub=d2[lm,:][:,om].astype(float)
    w=np.cos(np.deg2rad(la[lm]))
    wt=np.broadcast_to(w[:,None],sub.shape).copy(); wt[np.isnan(sub)]=0.0; tw=wt.sum()
    return np.nansum(sub*wt)/tw if tw>0 else np.nan
def sig(p): return '***' if p<0.001 else '**' if p<0.01 else '*' if p<0.05 else 'n.s.'

# ── Load Z200 ─────────────────────────────────────────────────────────────────
print('Loading Z200...')
gph200_JA=[]; gph250_JA=[]; lat_g=lon_g=None
for yr in YEARS:
    g200, g250 = [], []
    for mo in [7,8]:
        dsg = xr.open_dataset(f'{GPH_DIR}/ERA5m_{yr}{mo:02d}.nc')
        z = dsg['z'].squeeze()
        if lat_g is None: lat_g=z.latitude.values; lon_g=z.longitude.values
        lv = 'level' if 'level' in z.dims else 'pressure_level'
        g200.append(z.sel({lv:200}).values/9.80665)
        g250.append(z.sel({lv:250}).values/9.80665)
        dsg.close()
    gph200_JA.append(np.mean(g200,0))
    gph250_JA.append(np.mean(g250,0))
gph200_JA=np.array(gph200_JA); gph250_JA=np.array(gph250_JA)

# ── Z200 seesaw indices (v2_seesaw 확정 박스) ─────────────────────────────────
z200kj = np.array([lwm(gph200_JA[i],lat_g,lon_g,36,50,116,136) for i in range(len(YEARS))])
z200ea = np.array([lwm(gph200_JA[i],lat_g,lon_g,24,36,111,131) for i in range(len(YEARS))])

# ── TEHD index (Jeong et al. 2025, Sci.Adv.) ──────────────────────────────────
# GPH250 z-score mean of:
#   European Russia (ER):  30-65E, 50-70N
#   Northeast Asia (NEA):  85-120E, 30-50N
er_raw  = np.array([lwm(gph250_JA[i],lat_g,lon_g,50,70,30,65)  for i in range(len(YEARS))])
nea_raw = np.array([lwm(gph250_JA[i],lat_g,lon_g,30,50,85,120) for i in range(len(YEARS))])
# z-score each then average (as defined in Jeong et al.)
er_z  = (er_raw  - er_raw.mean())  / er_raw.std()
nea_z = (nea_raw - nea_raw.mean()) / nea_raw.std()
tehd_raw = (er_z + nea_z) / 2.0
# Also compute detrended version
tehd_dt = detrend(YEARS, tehd_raw)

# ── Iran Z200 (Silk Road midpoint) ──────────────────────────────────────────
iran_z200 = np.array([lwm(gph200_JA[i],lat_g,lon_g,30,45,40,65) for i in range(len(YEARS))])

# ── HFD ──────────────────────────────────────────────────────────────────────
ds=xr.open_dataset(HFD_NC); freq=ds['HFD']
lat_h=ds['lat'].values; lon_h=ds['lon'].values
lon360=np.where(lon_h<0,lon_h+360,lon_h)
times=pd.DatetimeIndex(ds['time'].values); yrs_h=times.year; mos_h=times.month
def hfd_ja(la_s,la_n,lo_w,lo_e):
    lm=(lat_h>=la_s)&(lat_h<=la_n); om=(lon360>=lo_w)&(lon360<=lo_e)
    w=np.cos(np.deg2rad(lat_h[lm])); out=[]
    for yr in YEARS:
        mask=(yrs_h==yr)&((mos_h==7)|(mos_h==8))
        arr=freq.isel(time=mask).values; sub=arr[:,lm,:][:,:,om].astype(float)
        wt=np.broadcast_to(w[None,:,None],sub.shape).copy(); wt[np.isnan(sub)]=0.0
        tw=float(wt.sum()); out.append(float(np.nansum(sub*wt)/tw) if tw>0 else np.nan)
    return np.array(out)
hfd_sec = hfd_ja(20,35,95,122)
hfd_kj  = (hfd_ja(30,45,130,145)+hfd_ja(33,43,125,132))/2
ds.close()

dt = lambda v: detrend(YEARS, v)

# ══════════════════════════════════════════════════════════════════════════════
print('\n' + '='*60)
print('TEHD (Jeong et al. 2025) vs v2_seesaw indices')
print('='*60)

print('\n--- 단순 상관 (detrended) ---')
pairs = [
    ('TEHD', 'Z200_KJ', tehd_dt, dt(z200kj)),
    ('TEHD', 'Z200_EA', tehd_dt, dt(z200ea)),
    ('TEHD', 'KJ_HFD',  tehd_dt, dt(hfd_kj)),
    ('TEHD', 'SEC_HFD', tehd_dt, dt(hfd_sec)),
    ('TEHD', 'Iran_Z200',tehd_dt,dt(iran_z200)),
    ('ER only','Z200_KJ', dt(er_z), dt(z200kj)),
    ('ER only','Z200_EA', dt(er_z), dt(z200ea)),
    ('NEA only','Z200_KJ',dt(nea_z),dt(z200kj)),
    ('NEA only','Z200_EA',dt(nea_z),dt(z200ea)),
]
for n1, n2, x, y in pairs:
    r, p = stats.pearsonr(x, y)
    print(f'  r({n1:10s}, {n2:10s}) = {r:+.3f} {sig(p)}')

# 편상관: r(TEHD, Z200_KJ | Z200_EA) 등
def pcorr(x, y, z):
    rx=np.polyfit(z,x,1); ry=np.polyfit(z,y,1)
    return stats.pearsonr(x-np.polyval(rx,z), y-np.polyval(ry,z))

print('\n--- 편상관 ---')
r,p = pcorr(tehd_dt, dt(z200kj), dt(z200ea))
print(f'  pcorr(TEHD, Z200_KJ | Z200_EA) = {r:+.3f} {sig(p)}')
r,p = pcorr(tehd_dt, dt(z200ea), dt(z200kj))
print(f'  pcorr(TEHD, Z200_EA | Z200_KJ) = {r:+.3f} {sig(p)}')
r,p = pcorr(tehd_dt, dt(z200kj), dt(iran_z200))
print(f'  pcorr(TEHD, Z200_KJ | Iran_Z200) = {r:+.3f} {sig(p)}')
r,p = pcorr(tehd_dt, dt(z200ea), dt(iran_z200))
print(f'  pcorr(TEHD, Z200_EA | Iran_Z200) = {r:+.3f} {sig(p)}')
r,p = pcorr(dt(iran_z200), dt(z200kj), tehd_dt)
print(f'  pcorr(Iran_Z200, Z200_KJ | TEHD) = {r:+.3f} {sig(p)}')
r,p = pcorr(dt(iran_z200), dt(z200ea), tehd_dt)
print(f'  pcorr(Iran_Z200, Z200_EA | TEHD) = {r:+.3f} {sig(p)}')

print('\n--- TEHD와 Iran Z200의 관계 ---')
r,p = stats.pearsonr(tehd_dt, dt(iran_z200))
print(f'  r(TEHD, Iran_Z200) = {r:+.3f} {sig(p)}')
r,p = stats.pearsonr(dt(er_z), dt(iran_z200))
print(f'  r(ER,   Iran_Z200) = {r:+.3f} {sig(p)}  [ER=upstream of SRP]')
r,p = stats.pearsonr(dt(nea_z), dt(iran_z200))
print(f'  r(NEA,  Iran_Z200) = {r:+.3f} {sig(p)}  [NEA=downstream of SRP]')

print('\n--- TEHD 분기 가설: ER → KJ 경로, NEA → SEC 경로? ---')
for nm, pred in [('ER',dt(er_z)),('NEA',dt(nea_z)),('TEHD',tehd_dt)]:
    r1,p1=stats.pearsonr(pred, dt(z200kj))
    r2,p2=stats.pearsonr(pred, dt(z200ea))
    r3,p3=stats.pearsonr(pred, dt(hfd_kj))
    r4,p4=stats.pearsonr(pred, dt(hfd_sec))
    print(f'  {nm:5s}: →Z200_KJ={r1:+.3f}{sig(p1)}  →Z200_EA={r2:+.3f}{sig(p2)}'
          f'  →KJ_HFD={r3:+.3f}{sig(p3)}  →SEC_HFD={r4:+.3f}{sig(p4)}')

print('\n--- 연도별 TEHD (참조) ---')
print(f'  {"Year":6s}  {"TEHD_dt":>8s}  {"Z200_KJ_dt":>11s}  {"Z200_EA_dt":>11s}')
for i,yr in enumerate(YEARS):
    if abs(tehd_dt[i]) > 0.8:
        print(f'  {yr}: TEHD={tehd_dt[i]:+.3f}  KJ={dt(z200kj)[i]:+.1f}m  EA={dt(z200ea)[i]:+.1f}m')

print('\nDONE')
