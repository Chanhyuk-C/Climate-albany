#!/usr/bin/env python3
"""
diag_C_intensification.py
Flash Drought Intensification Rate Analysis
Has the SPEED of flash drought development changed over time?
핵심 지표: 최대 SM 감소 속도 (dSM/dt, pentad⁻¹) 추세
"""
import os
os.environ['OMP_NUM_THREADS'] = '2'; os.environ['MKL_NUM_THREADS'] = '2'; os.environ['OPENBLAS_NUM_THREADS'] = '2'
import numpy as np, xarray as xr, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings; warnings.filterwarnings('ignore')

BASE   = '/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought'
SM_NC  = f'{BASE}/003.Heatwave_Prcp/000.data/00.KMA_base/ERA5_land/ERA5-land_SMV_pentad_19802024.nc'
HFD_NC = f'{BASE}/003.Heatwave_Prcp/000.data/02.For_Satellite/ERA5-land_RZ_pentad_Flash_drought_19802025.nc'
GPH_DIR= '/data1/ERA5/pressure_level/monthly_1.0/geopotential/dataset'
OUTD   = f'{BASE}/004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY/v2_seesaw/diagnostics'
os.makedirs(OUTD, exist_ok=True)
YEARS  = np.arange(1982, 2024); N = len(YEARS)
G = 9.80665

def sig(p): return '***' if p<0.001 else '**' if p<0.01 else '*' if p<0.05 else 'n.s.'
def dt(v): return v - np.polyval(np.polyfit(YEARS, v, 1), YEARS)

# ── Load SM pentad data ───────────────────────────────────────────────────────
print('Loading ERA5-land SM pentad...')
ds_sm = xr.open_dataset(SM_NC)
# root zone: weighted sum of swvl1-3 (layer depths 7cm, 21cm, 72cm)
# swvl1: 0-7cm, swvl2: 7-28cm, swvl3: 28-100cm — use root zone = (swvl1*0.07+swvl2*0.21+swvl3*0.72)/1.0
w_sm = np.array([0.07, 0.21, 0.72])
sm_rz = (ds_sm['swvl1'].values * w_sm[0] +
         ds_sm['swvl2'].values * w_sm[1] +
         ds_sm['swvl3'].values * w_sm[2])  # (time, lat, lon)
lat_s = ds_sm['lat'].values; lon_s = ds_sm['lon'].values
times_s = pd.DatetimeIndex(ds_sm['time'].values)
yrs_s = times_s.year; mos_s = times_s.month
ds_sm.close()
print(f'  SM loaded: {sm_rz.shape}  ({times_s[0].date()} ~ {times_s[-1].date()})')

# ── Load HFD pentad (binary events) ──────────────────────────────────────────
print('Loading HFD pentad...')
ds_h = xr.open_dataset(HFD_NC)
hfd = ds_h['HFD'].values   # (time, lat, lon) int8
lat_h = ds_h['lat'].values; lon_h = ds_h['lon'].values
lon360h = np.where(lon_h<0, lon_h+360, lon_h)
times_h = pd.DatetimeIndex(ds_h['time'].values)
yrs_h = times_h.year; mos_h = times_h.month
ds_h.close()
print(f'  HFD loaded: {hfd.shape}')

# ── SM lon handling ───────────────────────────────────────────────────────────
lon_s_pos = np.where(lon_s<0, lon_s+360, lon_s)

def sm_region(la_s_v, la_n, lo_w, lo_e):
    """Area-mean SM pentad time series for a region"""
    lm = (lat_s>=la_s_v) & (lat_s<=la_n)
    om = (lon_s_pos>=lo_w) & (lon_s_pos<=lo_e)
    w   = np.cos(np.deg2rad(lat_s[lm]))          # (nlat,)
    sub = sm_rz[:, lm, :][:, :, om]              # (time, nlat, nlon)
    wt  = w[None, :, None] * np.ones((1, 1, sub.shape[2]))  # broadcast (1,nlat,nlon)
    wt  = np.where(np.isfinite(sub), wt, 0.0)
    tw  = wt.sum(axis=(1,2))
    return np.nansum(sub * wt, axis=(1,2)) / np.where(tw>0, tw, np.nan)

def hfd_region_pentad(la_s_v, la_n, lo_w, lo_e):
    """Spatial-mean HFD per pentad (fractional coverage)"""
    lm = (lat_h>=la_s_v) & (lat_h<=la_n)
    om = (lon360h>=lo_w) & (lon360h<=lo_e)
    w   = np.cos(np.deg2rad(lat_h[lm]))           # (nlat,)
    sub = hfd[:, lm, :][:, :, om].astype(float)   # (time, nlat, nlon)
    wt  = w[None, :, None] * np.ones((1, 1, sub.shape[2]))
    wt  = np.where(np.isfinite(sub), wt, 0.0)
    tw  = wt.sum(axis=(1,2))
    return np.nansum(sub * wt, axis=(1,2)) / np.where(tw>0, tw, np.nan)

print('Computing SM and HFD area-mean series...')
KJ_BOX  = (33,45,126,146)
SEC_BOX = (20,35,95,122)

sm_kj  = sm_region(*KJ_BOX)
sm_sec = sm_region(*SEC_BOX)
hf_kj  = hfd_region_pentad(*KJ_BOX)
hf_sec = hfd_region_pentad(*SEC_BOX)
print('  done.')

# ── Compute intensification metrics per JA season ─────────────────────────────
# JA pentad filter: months 7,8
ja_mask_s = (mos_s==7) | (mos_s==8)
ja_mask_h = (mos_h==7) | (mos_h==8)

def intensification_metrics(sm_ts, sm_yrs, sm_mos, hfd_ts, hfd_yrs, hfd_mos):
    """
    SM and HFD have different time grids — handled separately.
    For each year's JA season:
    - max_decline: max 2-pentad SM decrease (m³/m³/pentad) = rapid drying rate
    - peak_hfd:    maximum HFD spatial coverage in any single JA pentad
    - onset_speed: HFD peak value / pentads-to-peak (rapid development index)
    - duration:    mean consecutive HFD episode length (pentads)
    """
    max_decline=[]; peak_hfd=[]; onset_speed=[]; duration=[]
    for yr in YEARS:
        # SM for this year's JA
        sm_mask = (sm_yrs==yr) & ((sm_mos==7)|(sm_mos==8))
        sm_yr   = sm_ts[sm_mask]
        # HFD for this year's JA
        hfd_mask = (hfd_yrs==yr) & ((hfd_mos==7)|(hfd_mos==8))
        hfd_yr   = hfd_ts[hfd_mask]

        # Max SM decline rate (fastest drying over 2 consecutive pentads)
        if len(sm_yr) >= 2:
            diffs = np.diff(sm_yr)
            neg   = diffs[diffs < 0]
            max_decline.append(-neg.min() if len(neg)>0 else 0.0)
        else:
            max_decline.append(np.nan)

        # Peak HFD coverage
        peak_hfd.append(float(hfd_yr.max()) if len(hfd_yr)>0 else 0.0)

        # Episode duration
        if len(hfd_yr) > 0:
            eps=[]; cnt=0
            for v in hfd_yr:
                if v > 0.05: cnt+=1
                else:
                    if cnt>0: eps.append(cnt); cnt=0
            if cnt>0: eps.append(cnt)
            duration.append(float(np.mean(eps)) if eps else 0.0)
        else:
            duration.append(0.0)

        # Onset speed
        if len(hfd_yr) > 0:
            first  = next((i for i,v in enumerate(hfd_yr) if v>0.05), None)
            peak_i = int(np.argmax(hfd_yr))
            if first is not None and peak_i > first:
                onset_speed.append(float(hfd_yr[peak_i]) / float(peak_i-first+1))
            else:
                onset_speed.append(float(hfd_yr[peak_i]) if first is not None else 0.0)
        else:
            onset_speed.append(0.0)

    return (np.array(max_decline), np.array(peak_hfd),
            np.array(onset_speed), np.array(duration))

print('Computing intensification metrics...')
dec_kj, peak_kj, spd_kj, dur_kj = intensification_metrics(
    sm_kj, yrs_s, mos_s, hf_kj, yrs_h, mos_h)
dec_sec, peak_sec, spd_sec, dur_sec = intensification_metrics(
    sm_sec, yrs_s, mos_s, hf_sec, yrs_h, mos_h)
# Note: sm and hfd have different grids/times; match by YEARS array
print('  done.')

# ── Statistical tests ─────────────────────────────────────────────────────────
print('\n' + '='*65)
print('PART C: FLASH DROUGHT INTENSIFICATION')
print('='*65)

metrics = [
    ('Max SM decline rate (m³/m³/pentad)', dec_kj,  dec_sec),
    ('Peak HFD coverage (fraction)',        peak_kj, peak_sec),
    ('Onset speed index',                   spd_kj,  spd_sec),
    ('Mean episode duration (pentads)',      dur_kj,  dur_sec),
]
for name, vkj, vsec in metrics:
    # remove nan
    mk = np.isfinite(vkj); ms = np.isfinite(vsec)
    sl_kj,_,r_kj,p_kj,_ = stats.linregress(YEARS[mk], vkj[mk])
    sl_sec,_,r_sec,p_sec,_ = stats.linregress(YEARS[ms], vsec[ms])
    print(f'\n  {name}')
    print(f'    KJ  trend: {sl_kj*10:+.5f}/decade  r={r_kj:+.3f} {sig(p_kj)}')
    print(f'    SEC trend: {sl_sec*10:+.5f}/decade  r={r_sec:+.3f} {sig(p_sec)}')

# Pre/post period comparison
print('\n--- 기간별 비교 (1982-2002 vs 2003-2023) ---')
split = 21
for name, vkj, vsec in metrics:
    mk = np.isfinite(vkj); ms = np.isfinite(vsec)
    vkj_f = vkj[mk]; yrs_kj = YEARS[mk]
    vsec_f = vsec[ms]; yrs_sec = YEARS[ms]
    def pmean(v,y,lo,hi): return v[(y>=lo)&(y<=hi)].mean() if ((y>=lo)&(y<=hi)).any() else np.nan
    p1_kj  = pmean(vkj_f, yrs_kj, 1982, 2002); p2_kj  = pmean(vkj_f, yrs_kj, 2003, 2023)
    p1_sec = pmean(vsec_f,yrs_sec,1982, 2002); p2_sec = pmean(vsec_f,yrs_sec,2003, 2023)
    pad = ' ' * 30
    print(f'  {name[:30]:30s}: KJ  P1={p1_kj:.4f} P2={p2_kj:.4f} Δ={p2_kj-p1_kj:+.4f}')
    print(f'  {pad}  SEC P1={p1_sec:.4f} P2={p2_sec:.4f} Δ={p2_sec-p1_sec:+.4f}')

# ── FIGURE ────────────────────────────────────────────────────────────────────
fig,axes = plt.subplots(2,2, figsize=(168/25.4, 160/25.4), tight_layout=True)
C_KJ='#2166AC'; C_SEC='#D6604D'

def sp(ax): ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False); ax.tick_params(labelsize=8.5)
def trend_line(ax, y, v, c):
    m=np.isfinite(v); sl,ic,_,_,_=stats.linregress(y[m],v[m])
    ax.plot(y[m], sl*y[m]+ic, '--', color=c, lw=1.2, alpha=0.7)

for ax,(name,vkj,vsec,unit) in zip(axes.ravel(),[
    ('(a) Max SM 감소 속도', dec_kj,  dec_sec,  'm³m⁻³ pentad⁻¹'),
    ('(b) Peak HFD 공간 피복',peak_kj, peak_sec, 'fraction'),
    ('(c) Onset 속도 지수',   spd_kj,  spd_sec,  'index'),
    ('(d) 에피소드 평균 지속 기간', dur_kj, dur_sec, 'pentads'),
]):
    sp(ax)
    ax.bar(YEARS-0.2, np.where(np.isfinite(vkj),vkj,0), 0.35, color=C_KJ, alpha=0.7, label='KJ')
    ax.bar(YEARS+0.2, np.where(np.isfinite(vsec),vsec,0), 0.35, color=C_SEC, alpha=0.7, label='SEC')
    trend_line(ax, YEARS, vkj, C_KJ); trend_line(ax, YEARS, vsec, C_SEC)
    ax.set_ylabel(unit, fontsize=9); ax.set_title(name, fontsize=10, fontweight='bold', loc='left')
    ax.legend(fontsize=8, loc='upper left')
    m=np.isfinite(vkj); sl,_,r,p,_ = stats.linregress(YEARS[m],vkj[m])
    m2=np.isfinite(vsec); sl2,_,r2,p2,_ = stats.linregress(YEARS[m2],vsec[m2])
    ax.text(0.99,0.97, f'KJ: {sl*10:+.4f}/dec {sig(p)}\nSEC: {sl2*10:+.4f}/dec {sig(p2)}',
            transform=ax.transAxes, fontsize=8, ha='right', va='top',
            bbox=dict(boxstyle='round,pad=0.2',fc='w',ec='gray',alpha=0.8))

fig.suptitle('Flash Drought Intensification Metrics (JA 1982–2023)',
             fontsize=11, fontweight='bold')
plt.savefig(f'{OUTD}/diag_C_intensification.png', dpi=180, bbox_inches='tight')
print(f'\nSAVED diag_C_intensification.png')
print('DONE C')
