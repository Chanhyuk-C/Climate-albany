#!/usr/bin/env python3
"""
diag_A_early_warning.py
Flash Drought Early Warning — 계절 내 선행 예측 가능성
봄/초여름 Z200이 JA HFD를 얼마나 미리 예측할 수 있는가?
Key: Jul Z200 → Aug HFD (within-season, 1-month lead)
"""
import os
os.environ['OMP_NUM_THREADS'] = '2'; os.environ['MKL_NUM_THREADS'] = '2'; os.environ['OPENBLAS_NUM_THREADS'] = '2'
import numpy as np, xarray as xr, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings; warnings.filterwarnings('ignore')

BASE    = '/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought'
GPH_DIR = '/data1/ERA5/pressure_level/monthly_1.0/geopotential/dataset'
HFD_NC  = f'{BASE}/003.Heatwave_Prcp/000.data/02.For_Satellite/ERA5-land_RZ_pentad_Flash_drought_19802025.nc'
OUTD    = f'{BASE}/004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY/v2_seesaw/diagnostics'
os.makedirs(OUTD, exist_ok=True)
YEARS = np.arange(1982, 2024); N = len(YEARS)
G = 9.80665

def sig(p): return '***' if p<0.001 else '**' if p<0.01 else '*' if p<0.05 else 'n.s.'
def lwm(d2, la, lo, a, b, c, d):
    lm=(la>=a)&(la<=b); om=(lo>=c)&(lo<=d)
    sub=d2[lm,:][:,om].astype(float)
    w=np.cos(np.deg2rad(la[lm]))
    wt=np.broadcast_to(w[:,None],sub.shape).copy(); wt[np.isnan(sub)]=0.0; tw=wt.sum()
    return np.nansum(sub*wt)/tw if tw>0 else np.nan
def dt(v): return v - np.polyval(np.polyfit(YEARS, v, 1), YEARS)

# ── Load Z200 monthly (Mar-Aug) ───────────────────────────────────────────────
print('Loading Z200 monthly (Mar-Aug)...')
MONTHS = [3,4,5,6,7,8]
z200_mo = {m: [] for m in MONTHS}
lat_g = lon_g = None
for yr in YEARS:
    for mo in MONTHS:
        ds = xr.open_dataset(f'{GPH_DIR}/ERA5m_{yr}{mo:02d}.nc')
        z = ds['z'].squeeze()
        if lat_g is None: lat_g=z.latitude.values; lon_g=z.longitude.values
        lv = 'level' if 'level' in z.dims else 'pressure_level'
        z200_mo[mo].append(z.sel({lv:200}).values/G)
        ds.close()
for m in MONTHS: z200_mo[m] = np.array(z200_mo[m])
print('  done.')

# ── HFD monthly (Jul, Aug, JA) ────────────────────────────────────────────────
print('Loading HFD pentad...')
ds = xr.open_dataset(HFD_NC)
hfd = ds['HFD']
lat_h = ds['lat'].values; lon_h = ds['lon'].values
lon360 = np.where(lon_h<0, lon_h+360, lon_h)
times = pd.DatetimeIndex(ds['time'].values)
yrs_h = times.year; mos_h = times.month

def hfd_monthly(la_s,la_n,lo_w,lo_e, target_months):
    lm=(lat_h>=la_s)&(lat_h<=la_n); om=(lon360>=lo_w)&(lon360<=lo_e)
    w=np.cos(np.deg2rad(lat_h[lm])); out=[]
    for yr in YEARS:
        mask=(yrs_h==yr)&np.isin(mos_h, target_months)
        arr=hfd.isel(time=mask).values; sub=arr[:,lm,:][:,:,om].astype(float)
        wt=np.broadcast_to(w[None,:,None],sub.shape).copy(); wt[np.isnan(sub)]=0.0
        tw=float(wt.sum()); out.append(float(np.nansum(sub*wt)/tw) if tw>0 else np.nan)
    return np.array(out)

hfd_kj_jul  = hfd_monthly(33,45,126,146, [7])
hfd_kj_aug  = hfd_monthly(33,45,126,146, [8])
hfd_kj_ja   = hfd_monthly(33,45,126,146, [7,8])
hfd_sec_jul  = hfd_monthly(20,35,95,122, [7])
hfd_sec_aug  = hfd_monthly(20,35,95,122, [8])
hfd_sec_ja   = hfd_monthly(20,35,95,122, [7,8])
ds.close()
print('  done.')

# ── Z200 box indices per month ────────────────────────────────────────────────
def z_idx(month, lat_box):
    return np.array([lwm(z200_mo[month][i], lat_g, lon_g, *lat_box) for i in range(N)])

KJ_BOX = (36,50,116,136); EA_BOX = (24,36,111,131)

# Lead-lag: Z200_KJ[month] vs KJ_HFD[target]
print('\n' + '='*65)
print('PART A: EARLY WARNING — Lead-lag correlation')
print('='*65)

targets_kj  = [('Jul HFD', hfd_kj_jul), ('Aug HFD', hfd_kj_aug), ('JA HFD', hfd_kj_ja)]
targets_sec = [('Jul HFD', hfd_sec_jul), ('Aug HFD', hfd_sec_aug), ('JA HFD', hfd_sec_ja)]
pred_months = ['Mar','Apr','May','Jun','Jul','Aug']

results = {}  # for plotting

print('\n--- KJ HFD 예측: Z200_KJ(month M) → KJ_HFD ---')
r_mat_kj = np.zeros((len(pred_months), 3))
for mi, (mn, mo) in enumerate(zip(pred_months, MONTHS)):
    z_kj = z_idx(mo, KJ_BOX)
    row = []
    for ti, (tname, hfd_t) in enumerate(targets_kj):
        r,p = stats.pearsonr(dt(z_kj), dt(hfd_t))
        row.append(r); r_mat_kj[mi,ti] = r
        if mo in [6,7,8]: print(f'  Z200_KJ({mn}) → KJ_{tname}: r={r:+.3f} {sig(p)}')
    results[f'kj_m{mo}'] = (z_kj, row)

print('\n--- SEC HFD 예측: Z200_EA(month M) → SEC_HFD ---')
r_mat_sec = np.zeros((len(pred_months), 3))
for mi, (mn, mo) in enumerate(zip(pred_months, MONTHS)):
    z_ea = z_idx(mo, EA_BOX)
    row = []
    for ti, (tname, hfd_t) in enumerate(targets_sec):
        r,p = stats.pearsonr(dt(z_ea), dt(hfd_t))
        row.append(r); r_mat_sec[mi,ti] = r
        if mo in [6,7,8]: print(f'  Z200_EA({mn}) → SEC_{tname}: r={r:+.3f} {sig(p)}')
    results[f'sec_m{mo}'] = (z_ea, row)

# ── Within-season spatial correlation maps (Jul Z200 → Aug HFD) ─────────────
# Which Z200 grid points in July predict Aug HFD?
print('\nComputing spatial correlation maps (Jul Z200 → Aug HFD)...')
def regmap_monthly(z_3d, hfd_1d):
    """r at each grid point between detrended Z200[yr] and detrended HFD[yr]"""
    hd = dt(hfd_1d)
    rs = np.zeros(z_3d.shape[1:]); ps = np.ones(z_3d.shape[1:])
    for i in range(z_3d.shape[1]):
        for j in range(z_3d.shape[2]):
            zd = dt(z_3d[:,i,j])
            if np.std(zd)>0: rs[i,j], ps[i,j] = stats.pearsonr(zd, hd)
    return rs, ps

# Only compute for Jul→Aug (the novel within-season link)
r_jul_aug_kj,  p_jul_aug_kj  = regmap_monthly(z200_mo[7], hfd_kj_aug)
r_jul_aug_sec, p_jul_aug_sec = regmap_monthly(z200_mo[7], hfd_sec_aug)
r_ja_ja_kj,    p_ja_ja_kj    = regmap_monthly(z200_mo[8], hfd_kj_aug)  # concurrent Aug
r_jun_ja_kj,   p_jun_ja_kj   = regmap_monthly(z200_mo[6], hfd_kj_ja)   # Jun → JA
r_jun_ja_sec,  p_jun_ja_sec  = regmap_monthly(z200_mo[6], hfd_sec_ja)
print('  done.')

# ── FIGURE ───────────────────────────────────────────────────────────────────
import cartopy.crs as ccrs, cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from matplotlib.patches import Rectangle
PROJ = ccrs.PlateCarree()
LO2, LA2 = np.meshgrid(lon_g, lat_g)
# Fix longitude
lonr = np.where(lon_g>180, lon_g-360, lon_g); od=np.argsort(lonr); lons_s=lonr[od]
def fix_lon(arr): return arr[:, od]
r_jul_kj_f  = fix_lon(r_jul_aug_kj);  p_jul_kj_f  = fix_lon(p_jul_aug_kj)
r_jul_sec_f = fix_lon(r_jul_aug_sec); p_jul_sec_f = fix_lon(p_jul_aug_sec)
r_jun_kj_f  = fix_lon(r_jun_ja_kj);   p_jun_kj_f  = fix_lon(p_jun_ja_kj)
r_jun_sec_f = fix_lon(r_jun_ja_sec);  p_jun_sec_f = fix_lon(p_jun_ja_sec)
LO3, LA3 = np.meshgrid(lons_s, lat_g)

fig = plt.figure(figsize=(168/25.4, 200/25.4))
gs = gridspec.GridSpec(3,2, hspace=0.48, wspace=0.15, top=0.93, bottom=0.06, left=0.07, right=0.97)

def bm(ax, ext=[60,175,5,60], xt=[80,100,120,140,160], yt=[10,30,50]):
    ax.set_extent(ext, crs=PROJ)
    ax.add_feature(cfeature.LAND.with_scale('110m'), facecolor='#F0EDE8', zorder=0)
    ax.add_feature(cfeature.OCEAN.with_scale('110m'), facecolor='white', zorder=0)
    ax.coastlines('110m', lw=0.4, color='#333', zorder=4)
    ax.set_xticks(xt, crs=PROJ); ax.set_yticks(yt, crs=PROJ)
    ax.xaxis.set_major_formatter(LongitudeFormatter(zero_direction_label=True))
    ax.yaxis.set_major_formatter(LatitudeFormatter()); ax.tick_params(labelsize=7.5)
def addbox(ax, b, c, lw=1.5):
    ax.add_patch(Rectangle((b[2],b[0]),b[3]-b[2],b[1]-b[0],fill=False,ec=c,lw=lw,transform=PROJ,zorder=8))

CMAP = 'RdBu_r'; lv = np.linspace(-0.65, 0.65, 14)

# Row0: Lead-lag bar chart
ax0 = fig.add_subplot(gs[0,0])
ax0.spines['top'].set_visible(False); ax0.spines['right'].set_visible(False)
x = np.arange(len(pred_months))
ax0.plot(x, r_mat_kj[:,0], 'o-', color='#2166AC', lw=1.8, ms=6, label='→ Jul HFD')
ax0.plot(x, r_mat_kj[:,1], 's--', color='#4393C3', lw=1.8, ms=6, label='→ Aug HFD')
ax0.plot(x, r_mat_kj[:,2], '^:', color='#92C5DE', lw=1.8, ms=6, label='→ JA HFD')
ax0.axhline(0.304, color='gray', lw=0.8, ls=':', label='p=0.05')  # N=42 df=40
ax0.axhline(0, color='k', lw=0.5); ax0.set_xticks(x); ax0.set_xticklabels(pred_months, fontsize=8.5)
ax0.set_ylabel('r (detrended)', fontsize=9); ax0.set_ylim(-0.3, 0.9)
ax0.legend(fontsize=7.5, loc='upper left'); ax0.tick_params(labelsize=8.5)
ax0.set_title('(a) KJ HFD: Z200_KJ 선행 예측력', fontsize=10, fontweight='bold', loc='left')

ax1 = fig.add_subplot(gs[0,1])
ax1.spines['top'].set_visible(False); ax1.spines['right'].set_visible(False)
ax1.plot(x, r_mat_sec[:,0], 'o-', color='#D6604D', lw=1.8, ms=6, label='→ Jul HFD')
ax1.plot(x, r_mat_sec[:,1], 's--', color='#F4A582', lw=1.8, ms=6, label='→ Aug HFD')
ax1.plot(x, r_mat_sec[:,2], '^:', color='#FDDBC7', lw=1.8, ms=6, label='→ JA HFD')
ax1.axhline(0.304, color='gray', lw=0.8, ls=':')
ax1.axhline(0, color='k', lw=0.5); ax1.set_xticks(x); ax1.set_xticklabels(pred_months, fontsize=8.5)
ax1.set_ylabel('r (detrended)', fontsize=9); ax1.set_ylim(-0.3, 0.9)
ax1.legend(fontsize=7.5, loc='upper left'); ax1.tick_params(labelsize=8.5)
ax1.set_title('(b) SEC HFD: Z200_EA 선행 예측력', fontsize=10, fontweight='bold', loc='left')

# Row1: Jun Z200 → JA HFD spatial map
ax2 = fig.add_subplot(gs[1,0], projection=PROJ); bm(ax2)
cf = ax2.contourf(LO3, LA3, r_jun_kj_f, levels=lv, cmap=CMAP, extend='both', transform=PROJ, zorder=1)
ax2.scatter(LO3[p_jun_kj_f<0.05], LA3[p_jun_kj_f<0.05], s=0.3, c='#333', alpha=0.3, transform=PROJ, zorder=5)
addbox(ax2, KJ_BOX, '#2166AC')
ax2.set_title('(c) Jun Z200 → KJ JA HFD (r map)', fontsize=10, fontweight='bold', loc='left')
plt.colorbar(cf, ax=ax2, orientation='vertical', fraction=0.025, pad=0.02).ax.tick_params(labelsize=7.5)

ax3 = fig.add_subplot(gs[1,1], projection=PROJ); bm(ax3)
cf2 = ax3.contourf(LO3, LA3, r_jun_sec_f, levels=lv, cmap=CMAP, extend='both', transform=PROJ, zorder=1)
ax3.scatter(LO3[p_jun_sec_f<0.05], LA3[p_jun_sec_f<0.05], s=0.3, c='#333', alpha=0.3, transform=PROJ, zorder=5)
addbox(ax3, EA_BOX, '#D6604D')
ax3.set_title('(d) Jun Z200 → SEC JA HFD (r map)', fontsize=10, fontweight='bold', loc='left')
plt.colorbar(cf2, ax=ax3, orientation='vertical', fraction=0.025, pad=0.02).ax.tick_params(labelsize=7.5)

# Row2: Jul Z200 → Aug HFD (within-season early warning)
ax4 = fig.add_subplot(gs[2,0], projection=PROJ); bm(ax4)
cf3 = ax4.contourf(LO3, LA3, r_jul_kj_f, levels=lv, cmap=CMAP, extend='both', transform=PROJ, zorder=1)
ax4.scatter(LO3[p_jul_kj_f<0.05], LA3[p_jul_kj_f<0.05], s=0.3, c='#333', alpha=0.3, transform=PROJ, zorder=5)
addbox(ax4, KJ_BOX, '#2166AC')
ax4.set_title('(e) Jul Z200 → Aug KJ HFD ★within-season', fontsize=10, fontweight='bold', loc='left')
plt.colorbar(cf3, ax=ax4, orientation='vertical', fraction=0.025, pad=0.02).ax.tick_params(labelsize=7.5)

ax5 = fig.add_subplot(gs[2,1], projection=PROJ); bm(ax5)
cf4 = ax5.contourf(LO3, LA3, r_jul_sec_f, levels=lv, cmap=CMAP, extend='both', transform=PROJ, zorder=1)
ax5.scatter(LO3[p_jul_sec_f<0.05], LA3[p_jul_sec_f<0.05], s=0.3, c='#333', alpha=0.3, transform=PROJ, zorder=5)
addbox(ax5, EA_BOX, '#D6604D')
ax5.set_title('(f) Jul Z200 → Aug SEC HFD ★within-season', fontsize=10, fontweight='bold', loc='left')
plt.colorbar(cf4, ax=ax5, orientation='vertical', fraction=0.025, pad=0.02).ax.tick_params(labelsize=7.5)

fig.suptitle('Flash Drought Early Warning: Seasonal Lead-lag Predictability (1982–2023)',
             fontsize=11, fontweight='bold', y=0.96)
plt.savefig(f'{OUTD}/diag_A_early_warning.png', dpi=180, bbox_inches='tight')
print(f'\nSAVED diag_A_early_warning.png')

# ── Text summary ─────────────────────────────────────────────────────────────
print('\n--- 핵심 수치 요약 ---')
for mo, mn in zip([5,6,7], ['May','Jun','Jul']):
    z_kj = z_idx(mo, KJ_BOX); z_ea = z_idx(mo, EA_BOX)
    r1,p1 = stats.pearsonr(dt(z_kj), dt(hfd_kj_aug))
    r2,p2 = stats.pearsonr(dt(z_ea), dt(hfd_sec_aug))
    r3,p3 = stats.pearsonr(dt(z_kj), dt(hfd_kj_ja))
    r4,p4 = stats.pearsonr(dt(z_ea), dt(hfd_sec_ja))
    print(f'  Z200_KJ({mn})→Aug KJ: r={r1:+.3f}{sig(p1)}  Z200_KJ({mn})→JA KJ: r={r3:+.3f}{sig(p3)}')
    print(f'  Z200_EA({mn})→Aug SEC: r={r2:+.3f}{sig(p2)}  Z200_EA({mn})→JA SEC: r={r4:+.3f}{sig(p4)}')
print('DONE A')
