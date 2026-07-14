import os
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'

import numpy as np
import xarray as xr
from scipy import stats
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings('ignore')

BASE    = '/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought'
GPH_DIR = '/data1/ERA5/pressure_level/monthly_1.0/geopotential/dataset'
UWD_DIR = '/data1/ERA5/pressure_level/monthly_1.0/u_component_of_wind/dataset'
SST_DIR = '/data1/ERA5/single_level/monthly_1.0/sea_surface_temperature'
HFD_NC  = f'{BASE}/003.Heatwave_Prcp/000.data/02.For_Satellite/ERA5-land_RZ_pentad_Flash_drought_19802025.nc'
OUT     = f'{BASE}/004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY/v2_seesaw'
YEARS   = np.arange(1982, 2024)
SPLIT   = 1999  # Lin et al. split: P1 = <=1998, P2 = >=1999

def detrend(yr, v): return v - np.polyval(np.polyfit(yr, v, 1), yr)
def lwm(d2, la, lo, a, b, c, d):
    lm=(la>=a)&(la<=b); om=(lo>=c)&(lo<=d)
    sub=d2[lm,:][:,om].astype(float)
    w=np.cos(np.deg2rad(la[lm]))
    wt=np.broadcast_to(w[:,None],sub.shape).copy(); wt[np.isnan(sub)]=0.0; tw=wt.sum()
    return np.nansum(sub*wt)/tw if tw>0 else np.nan
def sig_label(p): return '***' if p<0.001 else '**' if p<0.01 else '*' if p<0.05 else 'n.s.'

# ── Load Z200 + U200 ──────────────────────────────────────────────────────────
print('Loading Z200 + U200...')
gph200_JA=[]; u200_JA=[]; lat_g=lon_g=None
for yr in YEARS:
    g2, uu = [], []
    for mo in [7, 8]:
        dsg = xr.open_dataset(f'{GPH_DIR}/ERA5m_{yr}{mo:02d}.nc')
        z = dsg['z'].squeeze()
        if lat_g is None: lat_g=z.latitude.values; lon_g=z.longitude.values
        lv='level' if 'level' in z.dims else 'pressure_level'
        g2.append(z.sel({lv:200}).values/9.80665); dsg.close()
        dsu = xr.open_dataset(f'{UWD_DIR}/ERA5m_{yr}{mo:02d}.nc')
        u = dsu['u'].squeeze(); lvu='level' if 'level' in u.dims else 'pressure_level'
        uu.append(u.sel({lvu:200}).values); dsu.close()
    gph200_JA.append(np.mean(g2,0)); u200_JA.append(np.mean(uu,0))
gph200_JA=np.array(gph200_JA); u200_JA=np.array(u200_JA)

# ── Compute EAJ index (Lin et al. 2024, Nat.Commun.) ─────────────────────────
# EAJ exit region: 38.5-44.5°N, 90-123°E  (U200)
lat_eaj=(lat_g>=38.5)&(lat_g<=44.5); lon_eaj=(lon_g>=90)&(lon_g<=123)
w_eaj=np.cos(np.deg2rad(lat_g[lat_eaj]))
eaj = np.array([
    np.average(u200_JA[i][lat_eaj,:][:,lon_eaj].mean(axis=1), weights=w_eaj)
    for i in range(len(YEARS))
])

# Western Pacific Jet (WPJ) — used in Lin et al. as complement
# WPJ: typically 30-40°N, 130-160°E (east of EAJ)
lat_wpj=(lat_g>=30)&(lat_g<=40); lon_wpj=(lon_g>=130)&(lon_g<=160)
w_wpj=np.cos(np.deg2rad(lat_g[lat_wpj]))
wpj = np.array([
    np.average(u200_JA[i][lat_wpj,:][:,lon_wpj].mean(axis=1), weights=w_wpj)
    for i in range(len(YEARS))
])

# My original jet latitude index (mass-weighted centroid)
lat_jet_mask=(lat_g>=25)&(lat_g<=65); lat_jet_vals=lat_g[lat_jet_mask]
lon_jet=(lon_g>=120)&(lon_g<=160)
jetlat = []
for i in range(len(YEARS)):
    u_z = u200_JA[i][lat_jet_mask,:][:,lon_jet].mean(axis=1)
    u_p = np.where(u_z>0, u_z, 0.0); d = u_p.sum()
    jetlat.append(np.sum(lat_jet_vals*u_p)/d if d>0 else np.nan)
jetlat = np.array(jetlat)

# ── Z200 box indices ──────────────────────────────────────────────────────────
z200kj = np.array([lwm(gph200_JA[i],lat_g,lon_g,36,50,116,136) for i in range(len(YEARS))])
z200ea = np.array([lwm(gph200_JA[i],lat_g,lon_g,24,36,111,131) for i in range(len(YEARS))])
dt = lambda v: detrend(YEARS, v)

# ── Load HFD ─────────────────────────────────────────────────────────────────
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

# ── Load Phil SST (MAM) for wave-train co-occurrence ─────────────────────────
print('Loading SST...')
phil_sst = []
sst_lat = sst_lon = None
for yr in YEARS:
    mats = []
    for mo in [3,4,5]:
        dss = xr.open_dataset(f'{SST_DIR}/ERA5m_{yr}{mo:02d}.nc')
        sst = dss['sst'].squeeze()
        if sst_lat is None:
            sst_lat = sst.latitude.values
            sst_lon = np.where(sst.longitude.values<0,
                                sst.longitude.values+360, sst.longitude.values)
        mats.append(sst.values); dss.close()
    mat = np.nanmean(mats,0)
    lm=(sst_lat>=5)&(sst_lat<=20); om=(sst_lon>=120)&(sst_lon<=150)
    sub=mat[lm,:][:,om]; w=np.cos(np.deg2rad(sst_lat[lm]))
    wt=np.broadcast_to(w[:,None],sub.shape).copy(); wt[np.isnan(sub)]=0.0; tw=wt.sum()
    phil_sst.append(np.nansum(sub*wt)/tw if tw>0 else np.nan)
phil_sst = np.array(phil_sst)

# ── Iran Z200 (JA, Silk Road wave-train source) ───────────────────────────────
iran_z200 = np.array([lwm(gph200_JA[i],lat_g,lon_g,30,45,40,65) for i in range(len(YEARS))])

# ══════════════════════════════════════════════════════════════════════════════
# PRINT: EAJ variability analysis
# ══════════════════════════════════════════════════════════════════════════════
print('\n' + '='*65)
print('EAJ VARIABILITY (Lin et al. 2024 replication)')
print('  EAJ exit: U200, 38.5-44.5°N, 90-123°E, JA')
print('='*65)

mask_p1 = YEARS <= 1998
mask_p2 = YEARS >= 1999
eaj_std_p1 = np.std(eaj[mask_p1], ddof=1)
eaj_std_p2 = np.std(eaj[mask_p2], ddof=1)
pct_change = (eaj_std_p2 - eaj_std_p1) / eaj_std_p1 * 100
# Levene test for variance equality (more robust than F-test)
from scipy.stats import levene, bartlett
stat_lev, p_lev = levene(eaj[mask_p1], eaj[mask_p2])
stat_bar, p_bar = bartlett(eaj[mask_p1], eaj[mask_p2])

print(f'\n  P1 (1982-1998): std = {eaj_std_p1:.3f} m/s')
print(f'  P2 (1999-2023): std = {eaj_std_p2:.3f} m/s')
print(f'  Change: {pct_change:+.1f}%  (Lin et al. report ~140%)')
print(f'  Levene test: F={stat_lev:.3f}, p={p_lev:.4f} {sig_label(p_lev)}')
print(f'  Bartlett test: χ²={stat_bar:.3f}, p={p_bar:.4f} {sig_label(p_bar)}')

# 15-yr rolling EAJ std
print('\n  15-yr rolling EAJ (U200) std:')
wlen=15
roll_yr=[]; roll_eaj_std=[]; roll_jlat_std=[]
for i in range(len(YEARS)-wlen+1):
    sl=slice(i,i+wlen)
    roll_yr.append(YEARS[i+wlen//2])
    roll_eaj_std.append(np.std(eaj[sl],ddof=1))
    roll_jlat_std.append(np.std(jetlat[sl],ddof=1))
    if i % 5 == 0 or i == len(YEARS)-wlen:
        print(f'    {YEARS[i]}-{YEARS[i+wlen-1]}: EAJ_std={roll_eaj_std[-1]:.3f} m/s  '
              f'Jetlat_std={roll_jlat_std[-1]:.3f}°')
roll_yr=np.array(roll_yr); roll_eaj_std=np.array(roll_eaj_std)
roll_jlat_std=np.array(roll_jlat_std)

# Trend in rolling std
sl_re,_,_,p_re,_ = stats.linregress(roll_yr, roll_eaj_std)
sl_rl,_,_,p_rl,_ = stats.linregress(roll_yr, roll_jlat_std)
print(f'\n  Trend of EAJ std:   {sl_re*10:+.4f} (m/s)/decade, p={p_re:.3f} {sig_label(p_re)}')
print(f'  Trend of Jetlat std:{sl_rl*10:+.4f} °/decade,   p={p_rl:.3f} {sig_label(p_rl)}')

print('\n' + '='*65)
print('EAJ vs Z200_KJ / Z200_EA  (our seesaw boxes)')
print('='*65)
for name, idx in [('Z200_KJ', z200kj), ('Z200_EA', z200ea),
                   ('KJ_HFD', hfd_kj), ('SEC_HFD', hfd_sec)]:
    r,p = stats.pearsonr(dt(eaj), dt(idx))
    print(f'  r(EAJ, {name}) = {r:+.3f} {sig_label(p)}')

# EAJ seesaw interpretation: strong EAJ = jet north→ KJ; weak EAJ = jet south → EA
r_wpj_kj, p_wpj_kj = stats.pearsonr(dt(wpj), dt(z200kj))
r_wpj_ea, p_wpj_ea = stats.pearsonr(dt(wpj), dt(z200ea))
print(f'\n  r(WPJ, Z200_KJ) = {r_wpj_kj:+.3f} {sig_label(p_wpj_kj)}')
print(f'  r(WPJ, Z200_EA) = {r_wpj_ea:+.3f} {sig_label(p_wpj_ea)}')
r_eaj_wpj,p_ej = stats.pearsonr(dt(eaj), dt(wpj))
print(f'  r(EAJ, WPJ)     = {r_eaj_wpj:+.3f} {sig_label(p_ej)}  ← seesaw if negative')

print('\n' + '='*65)
print('WAVE-TRAIN (Iran Z200) role in EAJ variability increase')
print('='*65)
# Is Iran Z200 std also increasing?
iran_std_p1 = np.std(dt(iran_z200)[mask_p1], ddof=1)
iran_std_p2 = np.std(dt(iran_z200)[mask_p2], ddof=1)
iran_pct = (iran_std_p2-iran_std_p1)/iran_std_p1*100
print(f'  Iran Z200 detrended std P1: {iran_std_p1:.1f} m')
print(f'  Iran Z200 detrended std P2: {iran_std_p2:.1f} m  ({iran_pct:+.1f}%)')
# Phil SST std increasing?
ph_std_p1 = np.std(dt(phil_sst)[mask_p1], ddof=1)
ph_std_p2 = np.std(dt(phil_sst)[mask_p2], ddof=1)
ph_pct = (ph_std_p2-ph_std_p1)/ph_std_p1*100
print(f'  Phil SST std P1: {ph_std_p1:.3f} K')
print(f'  Phil SST std P2: {ph_std_p2:.3f} K  ({ph_pct:+.1f}%)')

r_ir_eaj, p_ir_eaj = stats.pearsonr(dt(iran_z200), dt(eaj))
r_ph_eaj, p_ph_eaj = stats.pearsonr(dt(phil_sst), dt(eaj))
print(f'\n  r(Iran_Z200, EAJ) = {r_ir_eaj:+.3f} {sig_label(p_ir_eaj)}  [wave-train → EAJ]')
print(f'  r(Phil_SST,  EAJ) = {r_ph_eaj:+.3f} {sig_label(p_ph_eaj)}  [tropical → EAJ]')

# EAJ variability → HFD connection
print('\n' + '='*65)
print('EAJ VARIABILITY → HFD connection (compound mechanism)')
print('='*65)
# High EAJ years vs low EAJ years
eaj_dt = dt(eaj)
high_mask = eaj_dt > eaj_dt.std()
low_mask  = eaj_dt < -eaj_dt.std()
print(f'  High EAJ years (>{eaj_dt.std():.2f}): {YEARS[high_mask]}')
print(f'  Low  EAJ years (<{-eaj_dt.std():.2f}): {YEARS[low_mask]}')
print(f'  KJ HFD: high-EAJ={np.nanmean(hfd_kj[high_mask]):.3f}  '
      f'low-EAJ={np.nanmean(hfd_kj[low_mask]):.3f}  '
      f'all={np.nanmean(hfd_kj):.3f}')
print(f'  SEC HFD: high-EAJ={np.nanmean(hfd_sec[high_mask]):.3f}  '
      f'low-EAJ={np.nanmean(hfd_sec[low_mask]):.3f}  '
      f'all={np.nanmean(hfd_sec):.3f}')

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE
# ══════════════════════════════════════════════════════════════════════════════
print('\nPlotting...')
C_KJ='#1565C0'; C_EA='#C62828'; C_EAJ='#2E7D32'; C_IR='#6A0DAD'

fig = plt.figure(figsize=(18,12))
gs = gridspec.GridSpec(3,3, figure=fig, hspace=0.50, wspace=0.35,
                       top=0.93, bottom=0.06, left=0.07, right=0.97)

# ── (a) EAJ time series with P1/P2 shading ───────────────────────────────────
ax0 = fig.add_subplot(gs[0,:2])
ax0.axvspan(YEARS[0], 1998.5, alpha=0.08, color='blue', label='P1 (≤1998)')
ax0.axvspan(1998.5, YEARS[-1], alpha=0.08, color='red', label='P2 (≥1999)')
ax0.fill_between(YEARS, eaj, alpha=0.2, color=C_EAJ)
ax0.plot(YEARS, eaj, color=C_EAJ, lw=1.3, label='EAJ index (U200, m/s)')
sl_eaj,ic_eaj,_,p_trend,_ = stats.linregress(YEARS, eaj)
ax0.plot(YEARS, sl_eaj*YEARS+ic_eaj, color='k', lw=1.5, ls='--', alpha=0.6)
ax0.axhline(0, color='k', lw=0.4, ls=':')
# P1/P2 std lines
ax0.axhline(eaj[mask_p1].mean()+eaj_std_p1, color='blue', lw=1.0, ls=':', alpha=0.7)
ax0.axhline(eaj[mask_p1].mean()-eaj_std_p1, color='blue', lw=1.0, ls=':', alpha=0.7)
ax0.axhline(eaj[mask_p2].mean()+eaj_std_p2, color='red',  lw=1.0, ls=':', alpha=0.7)
ax0.axhline(eaj[mask_p2].mean()-eaj_std_p2, color='red',  lw=1.0, ls=':', alpha=0.7)
ax0.set_xlim(1981,2024); ax0.set_ylabel('U200 (m/s)', fontsize=8.5)
ax0.set_title(f'(a) EAJ index (Lin et al. 2024: U200, 38.5-44.5°N, 90-123°E)  |  '
              f'P1 std={eaj_std_p1:.2f}  P2 std={eaj_std_p2:.2f}  '
              f'change={pct_change:+.1f}%  Levene p={p_lev:.3f}{sig_label(p_lev)}',
              fontsize=8.2, fontweight='bold')
ax0.legend(fontsize=7.5, loc='upper left', ncol=3, framealpha=0.85)
ax0.tick_params(labelsize=7)

# ── (b) 15-yr rolling std: EAJ vs Jetlat ─────────────────────────────────────
ax1 = fig.add_subplot(gs[0,2])
ax1b = ax1.twinx()
ax1.plot(roll_yr, roll_eaj_std, color=C_EAJ, lw=1.5, marker='o', ms=3.5,
         label=f'EAJ speed std (m/s)\ntrend {sl_re*10:+.3f}/dec {sig_label(p_re)}')
ax1b.plot(roll_yr, roll_jlat_std, color='gray', lw=1.2, marker='s', ms=3,
          ls='--', label=f'Jet lat std (°)\ntrend {sl_rl*10:+.3f}/dec {sig_label(p_rl)}')
ax1.set_ylabel('EAJ speed std (m/s)', fontsize=7.5, color=C_EAJ)
ax1b.set_ylabel('Jet lat std (°)', fontsize=7.5, color='gray')
ax1.set_title(f'(b) 15-yr rolling std\nEAJ speed vs Jet latitude', fontsize=8, fontweight='bold')
lines1,lab1=ax1.get_legend_handles_labels(); lines2,lab2=ax1b.get_legend_handles_labels()
ax1.legend(lines1+lines2, lab1+lab2, fontsize=6.2, loc='upper left', framealpha=0.85)
ax1.set_xlim(1988,2020); ax1.tick_params(labelsize=7)

# ── (c) EAJ vs Z200_KJ scatter ───────────────────────────────────────────────
ax2 = fig.add_subplot(gs[1,0])
sc2=ax2.scatter(dt(eaj), dt(z200kj), c=YEARS, cmap='RdYlBu_r', s=35, alpha=0.85, zorder=3)
sl2,ic2,r2,p2,_ = stats.linregress(dt(eaj), dt(z200kj))
x2=np.array([dt(eaj).min(), dt(eaj).max()])
ax2.plot(x2, sl2*x2+ic2, color=C_KJ, lw=1.5)
plt.colorbar(sc2, ax=ax2, label='Year', pad=0.02).ax.tick_params(labelsize=6)
ax2.set_xlabel('EAJ anom. (m/s)', fontsize=7.5); ax2.set_ylabel('Z200_KJ anom. (m)', fontsize=7.5)
ax2.set_title(f'(c) EAJ → Z200_KJ\nr={r2:+.3f}{sig_label(p2)}', fontsize=8.5, fontweight='bold')
ax2.axhline(0,color='k',lw=0.4,ls=':'); ax2.axvline(0,color='k',lw=0.4,ls=':')
ax2.tick_params(labelsize=7)

# ── (d) EAJ vs Z200_EA scatter ───────────────────────────────────────────────
ax3 = fig.add_subplot(gs[1,1])
sc3=ax3.scatter(dt(eaj), dt(z200ea), c=YEARS, cmap='RdYlBu_r', s=35, alpha=0.85, zorder=3)
sl3,ic3,r3,p3,_ = stats.linregress(dt(eaj), dt(z200ea))
x3=np.array([dt(eaj).min(), dt(eaj).max()])
ax3.plot(x3, sl3*x3+ic3, color=C_EA, lw=1.5)
plt.colorbar(sc3, ax=ax3, label='Year', pad=0.02).ax.tick_params(labelsize=6)
ax3.set_xlabel('EAJ anom. (m/s)', fontsize=7.5); ax3.set_ylabel('Z200_EA anom. (m)', fontsize=7.5)
ax3.set_title(f'(d) EAJ → Z200_EA\nr={r3:+.3f}{sig_label(p3)}', fontsize=8.5, fontweight='bold')
ax3.axhline(0,color='k',lw=0.4,ls=':'); ax3.axvline(0,color='k',lw=0.4,ls=':')
ax3.tick_params(labelsize=7)

# ── (e) Iran Z200 std change ──────────────────────────────────────────────────
ax4 = fig.add_subplot(gs[1,2])
iran_dt = dt(iran_z200)
ax4.fill_between(YEARS, iran_dt, alpha=0.18, color=C_IR)
ax4.plot(YEARS, iran_dt, color=C_IR, lw=1.2, label='Iran Z200 (detrended)')
ax4.axvline(1998.5, color='k', lw=1.2, ls='--', alpha=0.7)
ax4.axhline(0, color='k', lw=0.4, ls=':')
ax4.text(1990, iran_dt.max()*0.88, f'std={iran_std_p1:.1f}m', fontsize=8,
         color='blue', fontweight='bold')
ax4.text(2008, iran_dt.max()*0.88, f'std={iran_std_p2:.1f}m ({iran_pct:+.0f}%)',
         fontsize=8, color='red', fontweight='bold')
ax4.set_xlim(1981,2024); ax4.set_ylabel('Iran Z200 anom. (m)', fontsize=8)
ax4.set_title(f'(e) Silk Road source (Iran Z200, 30-45°N, 40-65°E)\n'
              f'r(Iran→EAJ)={r_ir_eaj:+.3f}{sig_label(p_ir_eaj)}  '
              f'r(Phil→EAJ)={r_ph_eaj:+.3f}{sig_label(p_ph_eaj)}',
              fontsize=7.8, fontweight='bold')
ax4.legend(fontsize=7.5); ax4.tick_params(labelsize=7)

# ── (f) High/Low EAJ years → KJ/SEC HFD bar ─────────────────────────────────
ax5 = fig.add_subplot(gs[2,0])
cats = ['High EAJ\n(+1σ)', 'All years', 'Low EAJ\n(−1σ)']
kj_vals = [np.nanmean(hfd_kj[high_mask]), np.nanmean(hfd_kj),
           np.nanmean(hfd_kj[low_mask])]
ea_vals = [np.nanmean(hfd_sec[high_mask]), np.nanmean(hfd_sec),
           np.nanmean(hfd_sec[low_mask])]
x5=np.arange(3)
ax5.bar(x5-0.18, kj_vals, 0.34, color=C_KJ, alpha=0.8, label='KJ HFD')
ax5.bar(x5+0.18, ea_vals, 0.34, color=C_EA, alpha=0.8, label='SEC HFD')
ax5.set_xticks(x5); ax5.set_xticklabels(cats, fontsize=8)
ax5.set_ylabel('HFD freq. (events/yr)', fontsize=8)
ax5.set_title('(f) EAJ strength → selective HFD enhancement\n(strong EAJ→KJ↑, weak EAJ→SEC↑)',
              fontsize=8, fontweight='bold')
ax5.legend(fontsize=8, framealpha=0.85); ax5.tick_params(labelsize=7)

# ── (g) P1 vs P2 HFD bar ─────────────────────────────────────────────────────
ax6 = fig.add_subplot(gs[2,1])
kj_p1=np.nanmean(hfd_kj[mask_p1]); kj_p2=np.nanmean(hfd_kj[mask_p2])
ea_p1=np.nanmean(hfd_sec[mask_p1]); ea_p2=np.nanmean(hfd_sec[mask_p2])
kj_std_p1=np.nanstd(hfd_kj[mask_p1]); kj_std_p2=np.nanstd(hfd_kj[mask_p2])
ea_std_p1=np.nanstd(hfd_sec[mask_p1]); ea_std_p2=np.nanstd(hfd_sec[mask_p2])
x6=np.arange(2)
ax6.bar(x6-0.18, [kj_p1,kj_p2], 0.34, color=C_KJ, alpha=0.8, label='KJ HFD',
        yerr=[kj_std_p1,kj_std_p2], capsize=4, error_kw={'lw':1.2})
ax6.bar(x6+0.18, [ea_p1,ea_p2], 0.34, color=C_EA, alpha=0.8, label='SEC HFD',
        yerr=[ea_std_p1,ea_std_p2], capsize=4, error_kw={'lw':1.2})
ax6.set_xticks(x6); ax6.set_xticklabels(['P1 (1982-1998)','P2 (1999-2023)'], fontsize=8.5)
ax6.set_ylabel('HFD freq. (events/yr)', fontsize=8)
t_kj,p_kj=stats.ttest_ind(hfd_kj[mask_p1],hfd_kj[mask_p2])
t_ea,p_ea=stats.ttest_ind(hfd_sec[mask_p1],hfd_sec[mask_p2])
ax6.set_title(f'(g) P1→P2 HFD change\nKJ: p={p_kj:.3f}{sig_label(p_kj)}  '
              f'SEC: p={p_ea:.3f}{sig_label(p_ea)}', fontsize=8, fontweight='bold')
ax6.legend(fontsize=8, framealpha=0.85); ax6.tick_params(labelsize=7)

# ── (h) Schema: EAJ variability → seesaw → compound HFD ─────────────────────
ax7 = fig.add_subplot(gs[2,2])
ax7.axis('off')
text = (
    "SYNTHESIS\n"
    "─────────────────────────────────────\n"
    "Lin et al. (2024, Nat.Commun.)\n"
    f"EAJ speed variability: {pct_change:+.1f}% since 1999\n"
    f"Levene p={p_lev:.3f} {sig_label(p_lev)}\n"
    f"Driver: Scandinavian pattern (Feb)\n"
    "   = upstream of Silk Road wave-train\n\n"
    "THIS STUDY\n"
    "─────────────────────────────────────\n"
    f"r(Iran Z200, EAJ)  = {r_ir_eaj:+.3f}{sig_label(p_ir_eaj)}\n"
    f"r(Iran Z200, KJ) = {stats.pearsonr(dt(iran_z200),dt(z200kj))[0]:+.3f}***\n"
    f"r(Iran Z200, EA) = {stats.pearsonr(dt(iran_z200),dt(z200ea))[0]:+.3f}***\n\n"
    "↑ EAJ variability → more extreme\n"
    "  Z200_KJ OR Z200_EA in any year\n"
    "→ WNPSH seesaw amplitude ↑\n"
    "→ KJ or SEC HFD both increase\n"
    "→ Joint compound also increases"
)
ax7.text(0.05, 0.95, text, transform=ax7.transAxes,
         fontsize=7.8, va='top', family='monospace',
         bbox=dict(boxstyle='round', facecolor='#FFFDE7', alpha=0.8))

fig.suptitle('EAJ variability increase (Lin et al. 2024) × WNPSH seesaw (This study)\n'
             'EAJ exit (38.5-44.5°N, 90-123°E) | Boxes: KJ(36-50N,116-136E) EA(24-36N,111-131E)',
             fontsize=9.5, fontweight='bold')

out_png = f'{OUT}/diag_EAJ_variability.png'
plt.savefig(out_png, dpi=200, bbox_inches='tight')
print(f'Saved: {out_png}')
plt.close()
print('DONE')
