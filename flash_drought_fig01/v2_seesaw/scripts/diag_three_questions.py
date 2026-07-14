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

def detrend(yr, v): return v - np.polyval(np.polyfit(yr, v, 1), yr)
def lwm(d2, la, lo, a, b, c, d):
    lm=(la>=a)&(la<=b); om=(lo>=c)&(lo<=d)
    sub=d2[lm,:][:,om].astype(float)
    w=np.cos(np.deg2rad(la[lm]))
    wt=np.broadcast_to(w[:,None],sub.shape).copy(); wt[np.isnan(sub)]=0.0; tw=wt.sum()
    return np.nansum(sub*wt)/tw if tw>0 else np.nan
def sig_label(p): return '***' if p<0.001 else '**' if p<0.01 else '*' if p<0.05 else 'n.s.'

# ── 1. Load Z200 + U200 (JA mean) ──────────────────────────────────────────────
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

# ── 2. Load SST (MAM for Phil, DJF for SCS) ──────────────────────────────────
print('Loading SST...')
def load_sst_season(yr, months):
    """Load area-mean SST for given year and months list."""
    mats = []
    for mo in months:
        y = yr if mo >= 1 else yr-1
        m = mo if mo >= 1 else mo+12
        ds = xr.open_dataset(f'{SST_DIR}/ERA5m_{y}{m:02d}.nc')
        sst = ds['sst'].squeeze()
        if not hasattr(load_sst_season, 'lat_s'):
            load_sst_season.lat_s = sst.latitude.values
            load_sst_season.lon_s = sst.longitude.values
        mats.append(sst.values); ds.close()
    return np.nanmean(mats, axis=0)

# Phil SST: MAM (3,4,5) same year — precursor for Z200_KJ (Pathway 1)
# SCS  SST: DJF (12 of prev, 1, 2) — precursor for Z200_EA (Pathway 2)
# Iran Z200: JA — Silk Road wave-train source for both
phil_sst_series, scs_sst_series, iran_z200_series = [], [], []
sst_loaded = False

for yr in YEARS:
    # Phil SST MAM
    mat_mam = load_sst_season(yr, [3,4,5])
    if not sst_loaded:
        lat_s = load_sst_season.lat_s
        lon_s = load_sst_season.lon_s
        lon_s360 = np.where(lon_s<0, lon_s+360, lon_s)
        sst_loaded = True
    # Phil: 5-20°N, 120-150°E
    lm_p=(lat_s>=5)&(lat_s<=20); om_p=(lon_s360>=120)&(lon_s360<=150)
    sub=mat_mam[lm_p,:][:,om_p]; w=np.cos(np.deg2rad(lat_s[lm_p]))
    wt=np.broadcast_to(w[:,None],sub.shape).copy()
    mask=np.isnan(sub); wt[mask]=0.0; tw=wt.sum()
    phil_sst_series.append(np.nansum(sub*wt)/tw if tw>0 else np.nan)
    # SCS SST DJF (prev Dec, Jan, Feb)
    mat_djf = load_sst_season(yr, [-1, 1, 2])  # -1 → Dec of yr-1
    # SCS: 5-25°N, 105-125°E
    lm_s=(lat_s>=5)&(lat_s<=25); om_s=(lon_s360>=105)&(lon_s360<=125)
    sub2=mat_djf[lm_s,:][:,om_s]; w2=np.cos(np.deg2rad(lat_s[lm_s]))
    wt2=np.broadcast_to(w2[:,None],sub2.shape).copy()
    mask2=np.isnan(sub2); wt2[mask2]=0.0; tw2=wt2.sum()
    scs_sst_series.append(np.nansum(sub2*wt2)/tw2 if tw2>0 else np.nan)
    # Iran Z200: JA, 30-45°N, 40-65°E (Silk Road pattern source region)
    iran_z200_series.append(lwm(gph200_JA[YEARS==yr][0],lat_g,lon_g,30,45,40,65))

phil_sst = np.array(phil_sst_series)
scs_sst  = np.array(scs_sst_series)
iran_z200= np.array(iran_z200_series)

# ── 3. Compute key indices ─────────────────────────────────────────────────────
print('Computing indices...')
dt = lambda v: detrend(YEARS, v)

# Z200 box indices (confirmed optimal boxes)
z200kj = np.array([lwm(gph200_JA[i],lat_g,lon_g,36,50,116,136) for i in range(len(YEARS))])
z200ea = np.array([lwm(gph200_JA[i],lat_g,lon_g,24,36,111,131) for i in range(len(YEARS))])

# Jet latitude index: mass-weighted centroid of U200>0 over East Asia
lat_jet_mask=(lat_g>=25)&(lat_g<=65); lat_jet_vals=lat_g[lat_jet_mask]
lon_jet=(lon_g>=120)&(lon_g<=160)
jetlat = []
for i in range(len(YEARS)):
    u_z = u200_JA[i][lat_jet_mask,:][:,lon_jet].mean(axis=1)
    u_p = np.where(u_z>0, u_z, 0.0); d = u_p.sum()
    jetlat.append(np.sum(lat_jet_vals*u_p)/d if d>0 else np.nan)
jetlat = np.array(jetlat)

# Jet speed index (mean 35-50N, 120-160E): anomalously strong = wave-train
lat_jetspd=(lat_g>=35)&(lat_g<=50); lon_jetspd=(lon_g>=120)&(lon_g<=160)
jetspd = np.array([u200_JA[i][lat_jetspd,:][:,lon_jetspd].mean() for i in range(len(YEARS))])

# WNPSH area: Z200 > 12520 m in 10-40N, 100-160E
lat_wp=(lat_g>=10)&(lat_g<=40); lon_wp=(lon_g>=100)&(lon_g<=160)
wnpsh_area = []
for i in range(len(YEARS)):
    sub = gph200_JA[i][lat_wp,:][:,lon_wp]
    lats_sub = lat_g[lat_wp]
    w = np.cos(np.deg2rad(lats_sub))
    mask_area = sub > 12520
    wt = np.broadcast_to(w[:,None], sub.shape)
    wnpsh_area.append(np.sum(wt[mask_area]))
wnpsh_area = np.array(wnpsh_area, dtype=float)

# Load HFD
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

# ══════════════════════════════════════════════════════════════════════════════
# PRINT RESULTS
# ══════════════════════════════════════════════════════════════════════════════

print('\n' + '='*60)
print('Q1: JET LATITUDE vs Z200_KJ / Z200_EA')
print('='*60)
for name, idx in [('Z200_KJ', z200kj), ('Z200_EA', z200ea),
                   ('KJ_HFD', hfd_kj), ('SEC_HFD', hfd_sec)]:
    r, p = stats.pearsonr(dt(jetlat), dt(idx))
    print(f'  r(jetlat, {name}) = {r:+.3f} {sig_label(p)}')

# Jet direction: +jetlat = northward shift
r_kj, p_kj = stats.pearsonr(dt(jetlat), dt(z200kj))
r_ea, p_ea = stats.pearsonr(dt(jetlat), dt(z200ea))
print(f'\n  → Jet NORTH (+jetlat) → Z200_KJ r={r_kj:+.3f} {sig_label(p_kj)}')
print(f'  → Jet NORTH (+jetlat) → Z200_EA r={r_ea:+.3f} {sig_label(p_ea)}')
print(f'  → r(Z200_KJ, Z200_EA) = {stats.pearsonr(dt(z200kj),dt(z200ea))[0]:+.3f}')
print(f'  → Expected: KJ positive, EA negative (seesaw)')

print('\n' + '='*60)
print('Q2: TROPICAL (Phil SST / SCS SST) vs WAVE-TRAIN (Iran Z200)')
print('='*60)

# Detrend all
ph = dt(phil_sst); sc = dt(scs_sst); ir = dt(iran_z200)
kj = dt(z200kj); ea = dt(z200ea)

# Simple correlations
print('\n  --- KJ PATHWAY (Z200_KJ) ---')
r1,p1 = stats.pearsonr(ph, kj)
r2,p2 = stats.pearsonr(ir, kj)
print(f'  r(Phil_SST_MAM, Z200_KJ) = {r1:+.3f} {sig_label(p1)}  [Tropical]')
print(f'  r(Iran_Z200_JA, Z200_KJ) = {r2:+.3f} {sig_label(p2)}  [Wave-train]')

# Partial correlations
def pcorr(x, y, z):
    """partial corr r(x,y|z)"""
    rx=np.polyfit(z,x,1); ry=np.polyfit(z,y,1)
    res_x=x-np.polyval(rx,z); res_y=y-np.polyval(ry,z)
    r,p=stats.pearsonr(res_x, res_y)
    return r, p

pc_phil_kj_ctrl_ir, pp1 = pcorr(ph, kj, ir)
pc_iran_kj_ctrl_ph, pp2 = pcorr(ir, kj, ph)
print(f'  pcorr(Phil_SST, Z200_KJ | Iran_Z200) = {pc_phil_kj_ctrl_ir:+.3f} {sig_label(pp1)}')
print(f'  pcorr(Iran_Z200, Z200_KJ | Phil_SST) = {pc_iran_kj_ctrl_ph:+.3f} {sig_label(pp2)}')

print('\n  --- SEC PATHWAY (Z200_EA) ---')
r3,p3 = stats.pearsonr(sc, ea)
r4,p4 = stats.pearsonr(ir, ea)
print(f'  r(SCS_SST_DJF,  Z200_EA) = {r3:+.3f} {sig_label(p3)}  [Tropical]')
print(f'  r(Iran_Z200_JA, Z200_EA) = {r4:+.3f} {sig_label(p4)}  [Wave-train]')
pc_scs_ea_ctrl_ir, pp3 = pcorr(sc, ea, ir)
pc_iran_ea_ctrl_sc, pp4 = pcorr(ir, ea, sc)
print(f'  pcorr(SCS_SST,  Z200_EA | Iran_Z200) = {pc_scs_ea_ctrl_ir:+.3f} {sig_label(pp3)}')
print(f'  pcorr(Iran_Z200, Z200_EA | SCS_SST ) = {pc_iran_ea_ctrl_sc:+.3f} {sig_label(pp4)}')

# Are both drivers strengthening together? Correlation between Phil SST and Iran Z200
print('\n  --- Co-occurrence of both drivers ---')
r_co,p_co = stats.pearsonr(ph, ir)
print(f'  r(Phil_SST_MAM, Iran_Z200_JA) = {r_co:+.3f} {sig_label(p_co)}')
print(f'  (positive = tropical & wave-train co-activate; negative = compensating)')

# Running 15-yr correlation between Phil SST and Z200_KJ (strengthening?)
print('\n  --- 15-yr running r(Phil_SST, Z200_KJ) ---')
wlen = 15
for i in range(len(YEARS)-wlen+1):
    sl = slice(i, i+wlen)
    r_run, _ = stats.pearsonr(ph[sl], kj[sl])
    if i % 7 == 0 or i == len(YEARS)-wlen:
        print(f'  {YEARS[i]}-{YEARS[i+wlen-1]}: r = {r_run:+.3f}')

print('\n  --- 15-yr running r(Iran_Z200, Z200_KJ) ---')
for i in range(len(YEARS)-wlen+1):
    sl = slice(i, i+wlen)
    r_run, _ = stats.pearsonr(ir[sl], kj[sl])
    if i % 7 == 0 or i == len(YEARS)-wlen:
        print(f'  {YEARS[i]}-{YEARS[i+wlen-1]}: r = {r_run:+.3f}')

print('\n' + '='*60)
print('Q3: JET VARIABILITY TREND + WNPSH EXPANSION')
print('='*60)

n = len(YEARS)
# Split: first half vs second half (1982-2002 vs 2003-2023)
mid = n // 2
jl_early = jetlat[:mid]; jl_late = jetlat[mid:]
print(f'\n  Jet latitude statistics:')
print(f'  1982-{YEARS[mid-1]}: mean={np.nanmean(jl_early):.2f}°N, std={np.nanstd(jl_early):.2f}°')
print(f'  {YEARS[mid]}-2023:  mean={np.nanmean(jl_late):.2f}°N, std={np.nanstd(jl_late):.2f}°')
# F-test for variance change
f_stat = np.nanvar(jl_late, ddof=1) / np.nanvar(jl_early, ddof=1)
df1 = np.sum(np.isfinite(jl_late))-1; df2 = np.sum(np.isfinite(jl_early))-1
from scipy.stats import f as fdist
p_f = 2*min(fdist.cdf(f_stat,df1,df2), fdist.sf(f_stat,df1,df2))
print(f'  F-test (variance change): F={f_stat:.3f}, p={p_f:.3f} {sig_label(p_f)}')

# Linear trend in jet latitude
sl_jl,_,_,p_jl,_ = stats.linregress(YEARS, jetlat)
print(f'\n  Jet latitude linear trend: {sl_jl*10:+.3f}°N/decade  {sig_label(p_jl)}')

# WNPSH area trend
sl_wp,_,_,p_wp,_ = stats.linregress(YEARS, wnpsh_area)
print(f'  WNPSH area trend (Z200>12520m): {sl_wp*10/wnpsh_area.mean()*100:+.2f}%/decade  {sig_label(p_wp)}')
print(f'  (normalised by mean area)')

# Jet speed trend
sl_js,_,_,p_js,_ = stats.linregress(YEARS, jetspd)
print(f'  Jet speed (35-50N,120-160E) trend: {sl_js*10:+.3f} m/s/decade  {sig_label(p_js)}')

# Decadal jet std (15-yr windows)
print('\n  15-yr rolling jet latitude std:')
for i in range(0, n-wlen+1, 5):
    sl = slice(i, i+wlen)
    std_r = np.nanstd(jetlat[sl])
    print(f'  {YEARS[i]}-{YEARS[i+wlen-1]}: std={std_r:.3f}°')

# ── Are both drivers JOINTLY intensifying in recent decades? ──────────────────
print('\n  --- Joint intensification: Phil_SST trend + Iran_Z200 trend ---')
sl_ph,_,_,p_ph,_ = stats.linregress(YEARS, dt(phil_sst))
sl_ir,_,_,p_ir,_ = stats.linregress(YEARS, dt(iran_z200))
# But note: these are detrended, so trend = 0 by construction
# Instead use raw values
sl_ph_raw,_,_,p_ph_raw,_ = stats.linregress(YEARS, phil_sst)
sl_ir_raw,_,_,p_ir_raw,_ = stats.linregress(YEARS, iran_z200)
print(f'  Phil SST (MAM) raw trend: {sl_ph_raw*10*10:.3f} K/decade  {sig_label(p_ph_raw)}')
print(f'  Iran Z200 (JA) raw trend: {sl_ir_raw*10:.1f} m/decade  {sig_label(p_ir_raw)}')

# Decade-bin averages of Phil SST and Iran Z200
print('\n  Decadal means (Phil_SST, Iran_Z200, Z200_KJ, Z200_EA, Jetlat):')
decades = [(1982,1991),(1992,2001),(2002,2011),(2012,2023)]
for y0,y1 in decades:
    mask = (YEARS>=y0)&(YEARS<=y1)
    ph_d = np.nanmean(phil_sst[mask]); ir_d = np.nanmean(iran_z200[mask])
    kj_d = np.nanmean(z200kj[mask]);   ea_d = np.nanmean(z200ea[mask])
    jl_d = np.nanmean(jetlat[mask])
    print(f'  {y0}-{y1}: Phil={ph_d:.2f}K  Iran_Z200={ir_d:.0f}m  '
          f'Z200_KJ={kj_d:.0f}m  Z200_EA={ea_d:.0f}m  Jet={jl_d:.1f}°N')

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE: 4-panel diagnostic
# ══════════════════════════════════════════════════════════════════════════════
print('\nPlotting diagnostic figure...')

C_KJ='#1565C0'; C_EA='#C62828'; C_IR='#2E7D32'; C_TROP='#E65100'
fig = plt.figure(figsize=(18,13))
gs = gridspec.GridSpec(3,3, figure=fig, hspace=0.45, wspace=0.35,
                       top=0.94, bottom=0.06, left=0.07, right=0.97)

# ── Panel (a): Jet lat vs Z200_KJ and Z200_EA ─────────────────────────────────
ax0 = fig.add_subplot(gs[0,0])
kj_z = (dt(z200kj)-dt(z200kj).mean())/dt(z200kj).std()
ea_z = (dt(z200ea)-dt(z200ea).mean())/dt(z200ea).std()
jl_z = (dt(jetlat)-dt(jetlat).mean())/dt(jetlat).std()
ax0.fill_between(YEARS, jl_z, alpha=0.12, color='gray')
ax0.plot(YEARS, jl_z, color='gray', lw=1.0, label='Jet lat (norm.)')
ax0.plot(YEARS, kj_z, color=C_KJ, lw=0.9, ls='--', alpha=0.85, label='Z200_KJ (norm.)')
ax0.plot(YEARS, ea_z, color=C_EA, lw=0.9, ls=':', alpha=0.85, label='Z200_EA (norm.)')
ax0.axhline(0, color='k', lw=0.4, ls=':')
rk,pk = stats.pearsonr(dt(jetlat),dt(z200kj)); re,pe = stats.pearsonr(dt(jetlat),dt(z200ea))
ax0.set_title(f'(a) Jet lat vs Z200 indices\nr(KJ)={rk:+.3f}{sig_label(pk)}  '
              f'r(EA)={re:+.3f}{sig_label(pe)}', fontsize=8.5, fontweight='bold')
ax0.legend(fontsize=7, loc='lower left', framealpha=0.8)
ax0.set_xlim(1981,2024); ax0.set_ylabel('Norm. anomaly', fontsize=8)
ax0.tick_params(labelsize=7)

# ── Panel (b): Scatter jetlat vs Z200_KJ ──────────────────────────────────────
ax1 = fig.add_subplot(gs[0,1])
jl_dt = dt(jetlat); kj_dt = dt(z200kj)
sc1 = ax1.scatter(jl_dt, kj_dt, c=YEARS, cmap='RdYlBu_r', s=30, alpha=0.85, zorder=3)
sl_b,ic_b,r_b,p_b,_ = stats.linregress(jl_dt, kj_dt)
xr_ = np.array([jl_dt.min(), jl_dt.max()])
ax1.plot(xr_, sl_b*xr_+ic_b, color=C_KJ, lw=1.5, zorder=4)
plt.colorbar(sc1, ax=ax1, label='Year', pad=0.02).ax.tick_params(labelsize=6)
ax1.set_xlabel('Jet lat anomaly (°N)', fontsize=7.5); ax1.set_ylabel('Z200_KJ anom. (m)', fontsize=7.5)
ax1.set_title(f'(b) Jet↑ → Z200_KJ↑\nr={r_b:+.3f}{sig_label(p_b)}', fontsize=8.5, fontweight='bold')
ax1.tick_params(labelsize=7); ax1.axhline(0,color='k',lw=0.4,ls=':'); ax1.axvline(0,color='k',lw=0.4,ls=':')

# ── Panel (c): Scatter jetlat vs Z200_EA ──────────────────────────────────────
ax2 = fig.add_subplot(gs[0,2])
ea_dt = dt(z200ea)
sc2 = ax2.scatter(jl_dt, ea_dt, c=YEARS, cmap='RdYlBu_r', s=30, alpha=0.85, zorder=3)
sl_c,ic_c,r_c,p_c,_ = stats.linregress(jl_dt, ea_dt)
ax2.plot(xr_, sl_c*xr_+ic_c, color=C_EA, lw=1.5, zorder=4)
plt.colorbar(sc2, ax=ax2, label='Year', pad=0.02).ax.tick_params(labelsize=6)
ax2.set_xlabel('Jet lat anomaly (°N)', fontsize=7.5); ax2.set_ylabel('Z200_EA anom. (m)', fontsize=7.5)
ax2.set_title(f'(c) Jet↑ → Z200_EA?\nr={r_c:+.3f}{sig_label(p_c)}', fontsize=8.5, fontweight='bold')
ax2.tick_params(labelsize=7); ax2.axhline(0,color='k',lw=0.4,ls=':'); ax2.axvline(0,color='k',lw=0.4,ls=':')

# ── Panel (d): Q2 — Correlation bar chart ─────────────────────────────────────
ax3 = fig.add_subplot(gs[1,0])
labels = ['Phil_SST\n→Z200_KJ\n(tropical)',
          'Iran_Z200\n→Z200_KJ\n(wave-train)',
          'pcorr(Phil|\nIran)',
          'pcorr(Iran|\nPhil)',
          'SCS_SST\n→Z200_EA\n(tropical)',
          'Iran_Z200\n→Z200_EA\n(wave-train)',
          'pcorr(SCS|\nIran)',
          'pcorr(Iran|\nSCS)']
vals = [r1, r2, pc_phil_kj_ctrl_ir, pc_iran_kj_ctrl_ph,
        r3, r4, pc_scs_ea_ctrl_ir,  pc_iran_ea_ctrl_sc]
colors_ = [C_TROP,C_IR,C_TROP,C_IR, C_TROP,C_IR,C_TROP,C_IR]
xs = range(len(vals))
bars = ax3.bar(xs, vals, color=colors_, alpha=0.75, edgecolor='k', lw=0.5)
ax3.axhline(0, color='k', lw=0.5)
ax3.set_xticks(list(xs)); ax3.set_xticklabels(labels, fontsize=5.8, rotation=0)
ax3.set_ylabel('Pearson r', fontsize=8)
ax3.set_title('(d) Q2: Tropical vs Wave-train drivers\n(orange=tropical, green=Iran wave-train)',
              fontsize=8, fontweight='bold')
ax3.set_ylim(-0.5, 0.8); ax3.tick_params(labelsize=7)
# significance markers
pvals_ = [p1,p2,pp1,pp2,p3,p4,pp3,pp4]
for xi, (v, pv) in enumerate(zip(vals, pvals_)):
    sig = sig_label(pv)
    if sig != 'n.s.':
        ax3.text(xi, v + (0.03 if v>=0 else -0.06), sig, ha='center', fontsize=7, fontweight='bold')
ax3.axvline(3.5, color='k', lw=0.8, ls='--')
ax3.text(1.5, 0.74, 'KJ pathway', ha='center', fontsize=7.5, fontweight='bold', color=C_KJ)
ax3.text(5.5, 0.74, 'SEC pathway', ha='center', fontsize=7.5, fontweight='bold', color=C_EA)

# ── Panel (e): 15-yr running correlations ─────────────────────────────────────
ax4 = fig.add_subplot(gs[1,1])
run_yrs=[]; r_ph_kj_run=[]; r_ir_kj_run=[]; r_sc_ea_run=[]; r_ir_ea_run=[]
for i in range(n-wlen+1):
    sl = slice(i, i+wlen)
    run_yrs.append(YEARS[i+wlen//2])
    r_ph_kj_run.append(stats.pearsonr(dt(phil_sst)[sl], dt(z200kj)[sl])[0])
    r_ir_kj_run.append(stats.pearsonr(dt(iran_z200)[sl], dt(z200kj)[sl])[0])
    r_sc_ea_run.append(stats.pearsonr(dt(scs_sst)[sl], dt(z200ea)[sl])[0])
    r_ir_ea_run.append(stats.pearsonr(dt(iran_z200)[sl], dt(z200ea)[sl])[0])
run_yrs=np.array(run_yrs)
ax4.plot(run_yrs, r_ph_kj_run, color=C_TROP, lw=1.5, ls='-',  label='Phil→KJ (trop)', marker='o', ms=3)
ax4.plot(run_yrs, r_ir_kj_run, color=C_IR,   lw=1.5, ls='--', label='Iran→KJ (WTR)',  marker='s', ms=3)
ax4.plot(run_yrs, r_sc_ea_run, color=C_EA,   lw=1.5, ls='-',  label='SCS→EA (trop)',  marker='^', ms=3, alpha=0.7)
ax4.plot(run_yrs, r_ir_ea_run, color='purple',lw=1.5, ls='--', label='Iran→EA (WTR)',  marker='D', ms=3, alpha=0.7)
ax4.axhline(0, color='k', lw=0.4, ls=':')
ax4.axhline(0.44, color='gray', lw=0.6, ls=':', alpha=0.7)  # ~p<0.05 for n=15
ax4.axhline(-0.44, color='gray', lw=0.6, ls=':', alpha=0.7)
ax4.set_title(f'(e) 15-yr running r (drivers → Z200 boxes)\ngray dot lines = p<0.05 threshold (n=15)',
              fontsize=7.5, fontweight='bold')
ax4.legend(fontsize=6.5, loc='lower left', framealpha=0.85, ncol=2)
ax4.set_xlim(1988, 2020); ax4.set_ylim(-0.9, 0.9)
ax4.set_ylabel('Pearson r (15yr)', fontsize=8); ax4.tick_params(labelsize=7)

# ── Panel (f): Q3 — Jet lat + WNPSH area time series + trend ──────────────────
ax5 = fig.add_subplot(gs[1,2])
ax5b = ax5.twinx()
ax5.plot(YEARS, jetlat, color='gray', lw=1.2, label='Jet lat (°N)')
sl_j,ic_j,_,_,_ = stats.linregress(YEARS, jetlat)
ax5.plot(YEARS, sl_j*YEARS+ic_j, color='gray', lw=2, ls='--')
wnpsh_norm = (wnpsh_area - wnpsh_area.mean())/wnpsh_area.std()
ax5b.plot(YEARS, wnpsh_norm, color='#E65100', lw=1.0, alpha=0.7, label='WNPSH area (norm.)')
sl_w,ic_w,_,p_w,_ = stats.linregress(YEARS, wnpsh_norm)
ax5b.plot(YEARS, sl_w*YEARS+ic_w, color='#E65100', lw=1.8, ls='--', alpha=0.8)
ax5.set_ylabel('Jet latitude (°N)', fontsize=8, color='gray')
ax5b.set_ylabel('WNPSH area (norm.)', fontsize=8, color='#E65100')
ax5.set_title(f'(f) Q3: Jet lat trend = {sl_j*10:+.3f}°/dec {sig_label(p_jl)}\n'
              f'WNPSH area trend {sig_label(p_wp)}',
              fontsize=7.5, fontweight='bold')
lines1, labels1 = ax5.get_legend_handles_labels()
lines2, labels2 = ax5b.get_legend_handles_labels()
ax5.legend(lines1+lines2, labels1+labels2, fontsize=7, loc='upper left', framealpha=0.85)
ax5.set_xlim(1981,2024); ax5.tick_params(labelsize=7)

# ── Panel (g): Q3 — 15-yr rolling jet lat std ─────────────────────────────────
ax6 = fig.add_subplot(gs[2,0])
roll_std_yr=[]; roll_std_val=[]
for i in range(n-wlen+1):
    sl=slice(i,i+wlen)
    roll_std_yr.append(YEARS[i+wlen//2])
    roll_std_val.append(np.nanstd(jetlat[sl]))
roll_std_yr=np.array(roll_std_yr); roll_std_val=np.array(roll_std_val)
ax6.plot(roll_std_yr, roll_std_val, color='gray', lw=1.5, marker='o', ms=3.5)
sl_rs,_,_,p_rs,_ = stats.linregress(roll_std_yr, roll_std_val)
ax6.plot(roll_std_yr, sl_rs*roll_std_yr + (roll_std_val.mean()-sl_rs*roll_std_yr.mean()),
         color='gray', lw=2, ls='--')
ax6.set_ylabel('Jet lat std (°N) [15yr]', fontsize=8); ax6.set_xlabel('Year', fontsize=8)
ax6.set_title(f'(g) Q3: Jet lat variability trend\n{sl_rs*10:+.4f}°/decade/decade, p={p_rs:.3f} {sig_label(p_rs)}',
              fontsize=7.5, fontweight='bold')
ax6.set_xlim(1988, 2020); ax6.tick_params(labelsize=7)

# ── Panel (h): Q2 — Co-activation scatter Phil SST vs Iran Z200 ───────────────
ax7 = fig.add_subplot(gs[2,1])
ph_dt = dt(phil_sst); ir_dt = dt(iran_z200)
col7 = YEARS
sc7 = ax7.scatter(ph_dt, ir_dt, c=col7, cmap='RdYlBu_r', s=35, alpha=0.85, zorder=3)
plt.colorbar(sc7, ax=ax7, label='Year', pad=0.02).ax.tick_params(labelsize=6)
sl7,ic7,r7,p7,_ = stats.linregress(ph_dt, ir_dt)
xr7 = np.array([ph_dt.min(), ph_dt.max()])
ax7.plot(xr7, sl7*xr7+ic7, color='k', lw=1.3, ls='--')
ax7.set_xlabel('Phil SST MAM anom. (K)', fontsize=7.5)
ax7.set_ylabel('Iran Z200 JA anom. (m)', fontsize=7.5)
ax7.set_title(f'(h) Q2: Co-activation of drivers\nr(Phil_SST, Iran_Z200)={r7:+.3f} {sig_label(p7)}',
              fontsize=8, fontweight='bold')
ax7.axhline(0,color='k',lw=0.4,ls=':'); ax7.axvline(0,color='k',lw=0.4,ls=':')
ax7.tick_params(labelsize=7)

# ── Panel (i): Decadal bar plot of both drivers ────────────────────────────────
ax8 = fig.add_subplot(gs[2,2])
dec_labels=['1982-91','1992-01','2002-11','2012-23']
ph_dec=[]; ir_dec=[]
for y0,y1 in decades:
    mask=(YEARS>=y0)&(YEARS<=y1)
    ph_dec.append(np.nanmean(phil_sst[mask]))
    ir_dec.append(np.nanmean(iran_z200[mask]))
ph_norm=(np.array(ph_dec)-np.nanmean(phil_sst))/np.nanstd(phil_sst)
ir_norm=(np.array(ir_dec)-np.nanmean(iran_z200))/np.nanstd(iran_z200)
x_dec=np.arange(len(dec_labels))
ax8.bar(x_dec-0.2, ph_norm, 0.38, color=C_TROP, alpha=0.75, label='Phil SST MAM')
ax8.bar(x_dec+0.2, ir_norm, 0.38, color=C_IR,   alpha=0.75, label='Iran Z200 JA')
ax8.axhline(0, color='k', lw=0.5)
ax8.set_xticks(x_dec); ax8.set_xticklabels(dec_labels, fontsize=7.5)
ax8.set_ylabel('Normalised anomaly', fontsize=8)
ax8.set_title('(i) Q2: Decadal evolution of drivers\n(orange=tropical, green=wave-train)',
              fontsize=7.5, fontweight='bold')
ax8.legend(fontsize=7, framealpha=0.85)
ax8.tick_params(labelsize=7)

fig.suptitle('Diagnostic: Q1 Jet↔Z200 linkage  |  Q2 Tropical vs Wave-train drivers  |  Q3 Jet variability trend\n'
             'Z200_KJ (36-50N,116-136E)  |  Z200_EA (24-36N,111-131E)  |  1982-2023 JA',
             fontsize=9, fontweight='bold')

out_png = f'{OUT}/diag_three_questions.png'
plt.savefig(out_png, dpi=200, bbox_inches='tight')
print(f'\nSaved: {out_png}')
plt.close()
print('DONE')
