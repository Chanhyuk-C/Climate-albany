#!/usr/bin/env python3
"""
IOD / ENSO lead-time predictability for JA Jet Latitude, ZE, and KJ HFD.

Predictors tested across multiple lead seasons:
  - IOD  = SST(W.IO: 50-70E, 10S-10N) - SST(E.IO: 90-110E, 10S-0N)
  - Nino34 = SST(170-120W, 5S-5N)
  - IO_BW   = SST basin-wide (20S-20N, 40-110E)

Lead seasons (progressively shorter lead to JA target):
  FM  : Feb-Mar    (~5-6 months lead)
  MAM : Mar-Apr-May (~2-4 months lead)
  AMJ : Apr-May-Jun (~1-3 months lead)
  MJ  : May-Jun    (~1-2 months lead)
  JJ  : Jun-Jul    (overlapping, reference only)

Targets (JA, detrended):
  - EA Jet Latitude (U200 max at 120-150E)
  - ZE (SAH east edge - WNPSH west edge)
  - KJ HFD frequency

Output:
  Fig_IOD_ENSO_LeadCorr_Bar.png        -- lead-time correlation bars
  Fig_IOD_ENSO_LeadCorr_BestCase.png   -- scatter + time series of best predictor
"""
import os
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'

import warnings; warnings.filterwarnings('ignore')
import matplotlib; matplotlib.use('Agg')

import numpy as np
import xarray as xr
import pandas as pd
from scipy import stats
from scipy.stats import t as t_dist
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# ============================================================
# Paths
# ============================================================
BASE     = ('/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought/'
            '004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY')
CACHE_Z  = f'{BASE}/tmp/Fig2_robust_z_metrics.npz'
U_DIR    = ('/data1/ERA5/pressure_level/monthly_1.0/000.priors/v2/'
            '000.u_component_of_wind.priors')
SST_DIR  = '/data1/ERA5/single_level/monthly_1.0/sea_surface_temperature'
HFD_FILE = ('/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought/'
            '003.Heatwave_Prcp/000.data/02.For_Satellite/'
            'ERA5-land_RZ_pentad_Flash_drought_19802025.nc')
OUT_DIR  = BASE

Y0, Y1       = 1982, 2024
YEARS        = np.arange(Y0, Y1 + 1)
N            = len(YEARS)
CLIM0, CLIM1 = 1982, 2011
clim_mask    = (YEARS >= CLIM0) & (YEARS <= CLIM1)

KJ_LAT0, KJ_LAT1 = 33, 38
KJ_LON0, KJ_LON1 = 125, 145

# Lead seasons
LEAD_SEASONS = {
    'FM\n(Feb-Mar)':    [2, 3],
    'MAM\n(Mar-May)':   [3, 4, 5],
    'AMJ\n(Apr-Jun)':   [4, 5, 6],
    'MJ\n(May-Jun)':    [5, 6],
    'J\n(Jun only)':    [6],
    'JJ\n(Jun-Jul)*':   [6, 7],
}

# SST regions (lon in -180~180)
IOD_W    = ( -10,  10,  50,  70)   # W Indian Ocean pole
IOD_E    = ( -10,   0,  90, 110)   # E Indian Ocean pole
IO_BASIN = ( -20,  20,  40, 110)   # Basin-wide IO
NINO34   = (  -5,   5, -170, -120) # Niño 3.4

# ============================================================
# Helpers
# ============================================================
def detrend_1d(yr, v):
    m = np.isfinite(v)
    if m.sum() < 3:
        return v.copy()
    sl, ic, *_ = stats.linregress(yr[m], v[m])
    return v - (sl * yr + ic)

def pearsonr_safe(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 5:
        return np.nan, np.nan
    return stats.pearsonr(x[m], y[m])

def norm1d(x):
    m = np.isfinite(x)
    return (x - x[m].mean()) / x[m].std()

def region_mean_sst(field, lat, lon, la0, la1, lo0, lo1):
    lm  = (lat >= la0) & (lat <= la1)
    lnm = (lon >= lo0) & (lon <= lo1)
    sub = field[:, lm][:, :, lnm]
    wt  = np.cos(np.deg2rad(lat[lm]))
    out = np.full(field.shape[0], np.nan)
    for ki in range(field.shape[0]):
        v = sub[ki]; m = np.isfinite(v)
        if m.any():
            wt2d = np.broadcast_to(wt[:, np.newaxis], v.shape)
            out[ki] = np.average(v[m], weights=wt2d[m])
    return out

# ============================================================
# 1.  ZE (JA, detrended) from cache
# ============================================================
print('Computing ZE (JA)...', flush=True)
d = np.load(CACHE_Z)
lats_z = d['lats']; lons_z = d['lons']
z200 = d['z200'];   z500  = d['z500']
ze_all = np.full(44, np.nan)
for i in range(44):
    lat_ze = (lats_z >= 25) & (lats_z <= 35)
    sah_e  = [float(lons_z[np.where(row >= 12480)[0][-1]])
              for row in z200[i, lat_ze] if (row >= 12480).any()]
    wnp_w  = []
    for row in z500[i, lat_ze]:
        idx = np.where((row >= 5860) & (lons_z >= 100))[0]
        if len(idx): wnp_w.append(float(lons_z[idx[0]]))
    ze_all[i] = (np.mean(sah_e) - np.mean(wnp_w)) if sah_e and wnp_w else np.nan
ze    = ze_all[:N]
ze_dt = detrend_1d(YEARS.astype(float), ze)
print(f'  ZE valid: {np.sum(np.isfinite(ze))}/{N}', flush=True)

# ============================================================
# 1b. EAJI  (JA, detrended)
#     = U200(40-50N) - U200(30-40N) at 120-150E
# ============================================================
print('Computing EAJI (JA)...', flush=True)
eaji = np.full(N, np.nan)
for ki, y in enumerate(YEARS):
    vals = []
    for mo in [7, 8]:
        fp = f'{U_DIR}/ERA5m_{y}{mo:02d}.nc'
        if not os.path.exists(fp): continue
        ds   = xr.open_dataset(fp)
        u200 = ds['u'].sel(level=200).squeeze().load()
        lat  = u200.latitude.values; lon = u200.longitude.values
        elon = (lon >= 120) & (lon <= 150)
        nb   = (lat >= 40) & (lat <= 50)
        sb   = (lat >= 30) & (lat <= 40)
        wn   = np.cos(np.deg2rad(lat[nb]))
        ws   = np.cos(np.deg2rad(lat[sb]))
        vals.append(
            np.average(u200.values[nb][:, elon].mean(axis=1), weights=wn) -
            np.average(u200.values[sb][:, elon].mean(axis=1), weights=ws))
        ds.close()
    if vals: eaji[ki] = np.mean(vals)
    if ki % 10 == 0: print(f'  EAJI {y}...', flush=True)
eaji_dt = detrend_1d(YEARS.astype(float), eaji)
print(f'  EAJI valid: {np.sum(np.isfinite(eaji))}/{N}', flush=True)

# ============================================================
# 2.  Jet Latitude (JA, detrended)
# ============================================================
print('Computing EA Jet Latitude (JA)...', flush=True)
jet_lat = np.full(N, np.nan)
lat_ref = None
for ki, y in enumerate(YEARS):
    u_ja = []
    for mo in [7, 8]:
        fp = f'{U_DIR}/ERA5m_{y}{mo:02d}.nc'
        if not os.path.exists(fp): continue
        ds   = xr.open_dataset(fp)
        u200 = ds['u'].sel(level=200).squeeze().load()
        lat  = u200.latitude.values; lon = u200.longitude.values
        elon = (lon >= 120) & (lon <= 150)
        u_ja.append(u200.values[:, elon].mean(axis=1))
        if lat_ref is None: lat_ref = lat
        ds.close()
    if u_ja:
        u_mean = np.mean(u_ja, axis=0)
        band   = (lat_ref >= 15) & (lat_ref <= 70)
        jet_lat[ki] = lat_ref[band][np.argmax(u_mean[band])]
    if ki % 10 == 0: print(f'  Jet {y}...', flush=True)
jet_lat_dt = detrend_1d(YEARS.astype(float), jet_lat)
print(f'  Jet Lat mean={np.nanmean(jet_lat):.1f}N', flush=True)

# ============================================================
# 3.  KJ HFD frequency (JA, detrended)
# ============================================================
print('Computing KJ HFD frequency (JA)...', flush=True)
with xr.open_dataset(HFD_FILE) as ds:
    hfd     = ds['HFD']
    hfd_lat = hfd.lat.values; hfd_lon = hfd.lon.values
    times   = pd.DatetimeIndex(hfd.time.values)
    lm  = (hfd_lat >= KJ_LAT0) & (hfd_lat <= KJ_LAT1)
    lnm = (hfd_lon >= KJ_LON0) & (hfd_lon <= KJ_LON1)
    hfd_kj  = hfd[:, lm, :][:, :, lnm].values.astype(float)
    lat_kj  = hfd_lat[lm]
land_mask = np.nanmean(hfd_kj, axis=0) > 0
wt_kj     = np.cos(np.deg2rad(lat_kj))
hfd_kj_freq = np.full(N, np.nan)
for ki, y in enumerate(YEARS):
    ja = (times.year == y) & (times.month.isin([7, 8]))
    if ja.sum() == 0: continue
    sub = hfd_kj[ja].copy(); sub[:, ~land_mask] = np.nan
    freq = np.nanmean(sub, axis=0)
    m2d  = np.isfinite(freq) & land_mask
    if m2d.any():
        wt2d = np.broadcast_to(wt_kj[:, np.newaxis], freq.shape)
        hfd_kj_freq[ki] = np.average(freq[m2d], weights=wt2d[m2d])
hfd_kj_dt = detrend_1d(YEARS.astype(float), hfd_kj_freq)
print(f'  KJ HFD mean={np.nanmean(hfd_kj_freq)*100:.1f}%', flush=True)

# ============================================================
# 4.  Load SST and compute IOD / Nino34 / IO_BW
#     for each lead season
# ============================================================
print('Loading SST for all lead seasons...', flush=True)

# Identify all unique months needed
all_months = sorted(set(m for mos in LEAD_SEASONS.values() for m in mos))
print(f'  Months needed: {all_months}', flush=True)

# Get lat/lon from first file
ds0 = xr.open_dataset(f'{SST_DIR}/ERA5m_{Y0}03.nc')
sst_lat = ds0['sst'].squeeze().latitude.values   # 90->-90
sst_lon = ds0['sst'].squeeze().longitude.values  # 0->359
ds0.close()
sst_lon180 = np.where(sst_lon > 180, sst_lon - 360, sst_lon)

# Load raw monthly SST for needed months
sst_monthly = {}   # {month: (N, nlat, nlon) anomaly array}
for mo in all_months:
    arr = np.full((N, len(sst_lat), len(sst_lon)), np.nan, dtype='float32')
    clim_stack = []
    for ki, y in enumerate(YEARS):
        fp = f'{SST_DIR}/ERA5m_{y}{mo:02d}.nc'
        if not os.path.exists(fp): continue
        ds = xr.open_dataset(fp)
        arr[ki] = ds['sst'].squeeze().values.astype('float32')
        ds.close()
    # Climatology
    clim = np.nanmean(arr[clim_mask], axis=0)
    anom = arr.astype(float) - clim[np.newaxis]
    sst_monthly[mo] = anom
    print(f'  SST month {mo} loaded.', flush=True)

# For each lead season, compute IOD, IO_BW, Nino34
indices = {}   # {season_label: {'IOD': ts, 'IO_BW': ts, 'Nino34': ts}}
for slabel, mos in LEAD_SEASONS.items():
    # Season-mean SST anomaly
    sst_seas = np.nanmean([sst_monthly[m] for m in mos], axis=0)  # (N, nlat, nlon)

    iod_w   = region_mean_sst(sst_seas, sst_lat, sst_lon180, *IOD_W)
    iod_e   = region_mean_sst(sst_seas, sst_lat, sst_lon180, *IOD_E)
    iod     = iod_w - iod_e
    io_bw   = region_mean_sst(sst_seas, sst_lat, sst_lon180, *IO_BASIN)
    nino34  = region_mean_sst(sst_seas, sst_lat, sst_lon180, *NINO34)

    indices[slabel] = {
        'IOD':    detrend_1d(YEARS.astype(float), iod),
        'IO_BW':  detrend_1d(YEARS.astype(float), io_bw),
        'Nino34': detrend_1d(YEARS.astype(float), nino34),
    }
    print(f'  {slabel.split(chr(10))[0]}: IOD std={np.nanstd(iod):.3f}  '
          f'Nino34 std={np.nanstd(nino34):.3f}', flush=True)

# ============================================================
# 5.  Lead-correlation tables
# ============================================================
TARGETS = {
    'Jet Lat': jet_lat_dt,
    'ZE':      ze_dt,
    'EAJI':    eaji_dt,
    'KJ HFD':  hfd_kj_dt,
}
IDX_NAMES = ['IOD', 'IO_BW', 'Nino34']

print('\n===== Lead-time Correlation Summary =====', flush=True)
# Store for plotting
corr_table = {}   # {target: {idx_name: [(season_label, r, p), ...]}}
for tname, tdt in TARGETS.items():
    corr_table[tname] = {iname: [] for iname in IDX_NAMES}
    print(f'\n-- Target: {tname} --', flush=True)
    print(f'{"Season":15s}' + ''.join(f'  {i:>8s}  p' for i in IDX_NAMES), flush=True)
    for slabel, idx_dict in indices.items():
        row = slabel.split('\n')[0]
        line = f'{row:15s}'
        for iname in IDX_NAMES:
            r, p = pearsonr_safe(idx_dict[iname], tdt)
            sig  = '*' if (np.isfinite(p) and p < 0.05) else ' '
            line += f'  {r:>+.3f}{sig}  {p:.4f}'
            corr_table[tname][iname].append((slabel, r, p))
        print(line, flush=True)

# ============================================================
# 6.  Figure 1: Lead-time correlation bar chart (3x3 grid)
#     rows: targets (Jet Lat, ZE, KJ HFD)
#     cols: predictors (IOD, IO_BW, Nino34)
# ============================================================
print('\nPlotting Figure 1 (lead-time correlation bars)...', flush=True)

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'axes.linewidth': 1.2,
    'axes.titlesize': 11, 'axes.labelsize': 10,
    'xtick.labelsize': 9, 'ytick.labelsize': 9,
    'savefig.facecolor': 'white',
})

season_labels = [sl.split('\n')[0] for sl in LEAD_SEASONS.keys()]
p95 = 0.284

TARGET_COLORS = {'Jet Lat': 'steelblue', 'ZE': 'darkgreen', 'EAJI': 'darkorchid', 'KJ HFD': 'tomato'}
IDX_LABELS    = {'IOD': 'IOD (W-E Indian Ocean)', 'IO_BW': 'IO Basin-wide', 'Nino34': 'Niño 3.4'}

fig, axes = plt.subplots(4, 3, figsize=(16, 17), sharey=True)
fig.subplots_adjust(hspace=0.55, wspace=0.18)

panel_idx = 0
for ri, (tname, tdt) in enumerate(TARGETS.items()):
    for ci, iname in enumerate(IDX_NAMES):
        ax   = axes[ri, ci]
        data = corr_table[tname][iname]   # [(slabel, r, p), ...]
        r_vals = [d[1] for d in data]
        p_vals = [d[2] for d in data]

        colors = []
        for r, p in zip(r_vals, p_vals):
            if np.isfinite(p) and p < 0.05:
                colors.append('crimson' if r > 0 else 'royalblue')
            else:
                alpha_col = 'lightcoral' if r > 0 else 'lightsteelblue'
                colors.append(alpha_col)

        bars = ax.bar(np.arange(len(r_vals)), r_vals, color=colors, alpha=0.85,
                      edgecolor='k', linewidth=0.5)

        # Significance asterisks
        for i, (bar, pv, rv) in enumerate(zip(bars, p_vals, r_vals)):
            if np.isfinite(pv) and pv < 0.05:
                ypos = rv + 0.025 * np.sign(rv or 1)
                ax.text(i, ypos, '*', ha='center', va='bottom',
                        fontsize=14, fontweight='bold', color='black')

        ax.axhline(0,    color='k',    lw=0.8)
        ax.axhline( p95, color='gray', lw=1.0, ls='--', alpha=0.6)
        ax.axhline(-p95, color='gray', lw=1.0, ls='--', alpha=0.6)
        ax.set_xticks(np.arange(len(season_labels)))
        ax.set_xticklabels(season_labels, fontsize=8.5, rotation=15, ha='right')
        ax.set_ylim(-0.75, 0.75)
        ax.set_yticks([-0.6, -0.3, 0, 0.3, 0.6])

        lbl = chr(ord('a') + panel_idx)
        ax.set_title(f'({lbl})  {IDX_LABELS[iname]}\n-> {tname}',
                     fontsize=10, fontweight='bold', pad=3)
        if ci == 0:
            ax.set_ylabel('Pearson r', fontsize=9)
        panel_idx += 1

# Color legend
from matplotlib.patches import Patch
legend_els = [
    Patch(facecolor='crimson',      label='Positive  (p<0.05)'),
    Patch(facecolor='royalblue',    label='Negative  (p<0.05)'),
    Patch(facecolor='lightcoral',   label='Positive  (n.s.)'),
    Patch(facecolor='lightsteelblue', label='Negative  (n.s.)'),
]
fig.legend(handles=legend_els, loc='lower center', ncol=4,
           fontsize=9, framealpha=0.8, bbox_to_anchor=(0.5, -0.01))

fig.suptitle('Lead-time Correlation: IOD / IO_BW / Niño 3.4  ->  JA Jet Lat, ZE, KJ HFD\n'
             '(detrended 1982-2024;  dashed: |r|=0.284 (p=0.05, N=43);  *: p<0.05)',
             fontsize=13, fontweight='bold')

out1 = f'{OUT_DIR}/Fig_IOD_ENSO_LeadCorr_Bar.png'
fig.savefig(out1, dpi=200, bbox_inches='tight')
plt.close(fig)
print(f'  Saved: {out1}', flush=True)

# ============================================================
# 7.  Find globally best predictor (highest |r| with p<0.1)
# ============================================================
best = {'r': 0, 'p': 1, 'tname': None, 'iname': None, 'slabel': None, 'ts': None}
for tname, tdt in TARGETS.items():
    for slabel, idx_dict in indices.items():
        for iname in IDX_NAMES:
            r, p = pearsonr_safe(idx_dict[iname], tdt)
            if np.isfinite(r) and np.abs(r) > np.abs(best['r']):
                best.update({'r': r, 'p': p, 'tname': tname,
                             'iname': iname, 'slabel': slabel.split('\n')[0],
                             'ts': idx_dict[iname], 'tdt': tdt})

print(f'\nBest predictor: {best["iname"]} ({best["slabel"]}) -> {best["tname"]}: '
      f'r={best["r"]:.3f} p={best["p"]:.4f}', flush=True)

# ============================================================
# 8.  Figure 2: Best-case scatter + time series comparison
# ============================================================
print('Plotting Figure 2 (best-case)...', flush=True)

fig2 = plt.figure(figsize=(16, 10))
gs2  = gridspec.GridSpec(2, 2, figure=fig2, hspace=0.48, wspace=0.32)

best_ts  = best['ts']
best_tdt = best['tdt']
best_tnm = best['tname']
best_inm = best['iname']
best_slb = best['slabel']

# (a) Scatter: best predictor -> best target
ax = fig2.add_subplot(gs2[0, 0])
m  = np.isfinite(best_ts) & np.isfinite(best_tdt)
sc = ax.scatter(best_ts[m], best_tdt[m], c=YEARS[m],
                cmap='viridis', s=55, zorder=3,
                edgecolors='k', linewidths=0.4)
sl, ic, r_, p_, _ = stats.linregress(best_ts[m], best_tdt[m])
xfit = np.linspace(best_ts[m].min(), best_ts[m].max(), 50)
ax.plot(xfit, sl * xfit + ic, color='tomato', lw=2.2)
plt.colorbar(sc, ax=ax, label='Year', shrink=0.9)
ax.set_xlabel(f'{best_slb} {best_inm} (detrended)', fontsize=10)
ax.set_ylabel(f'JA {best_tnm} (detrended)', fontsize=10)
ax.set_title(f'(a)  {best_inm} ({best_slb})  ->  {best_tnm}\n'
             f'r = {r_:.3f},  p = {p_:.4f}',
             fontsize=11, fontweight='bold')
ax.axhline(np.nanmean(best_tdt), color='gray', lw=0.8, ls=':')
ax.axvline(0, color='gray', lw=0.8, ls=':')
for i in np.argsort(np.abs(best_ts[m]))[-4:]:
    ax.annotate(str(YEARS[m][i]), (best_ts[m][i], best_tdt[m][i]),
                fontsize=7.5, ha='center', va='bottom',
                xytext=(0, 4), textcoords='offset points')

# (b) Full lead-time curve for best predictor vs all targets
ax = fig2.add_subplot(gs2[0, 1])
x_pos = np.arange(len(LEAD_SEASONS))
for tname, col in TARGET_COLORS.items():
    r_curve = [corr_table[tname][best_inm][si][1]
               for si in range(len(LEAD_SEASONS))]
    p_curve = [corr_table[tname][best_inm][si][2]
               for si in range(len(LEAD_SEASONS))]
    ax.plot(x_pos, r_curve, color=col, lw=2.2, marker='o',
            markersize=7, label=tname)
    # Mark significant points
    for xi, (r, p) in enumerate(zip(r_curve, p_curve)):
        if np.isfinite(p) and p < 0.05:
            ax.scatter(xi, r, s=120, c=col, zorder=5,
                       edgecolors='k', linewidths=1.2)

ax.axhline(0,    color='k',    lw=0.8)
ax.axhline( p95, color='gray', lw=1.2, ls='--', alpha=0.7, label='p<0.05')
ax.axhline(-p95, color='gray', lw=1.2, ls='--', alpha=0.7)
ax.set_xticks(x_pos)
ax.set_xticklabels(season_labels, fontsize=9)
ax.set_ylabel('Pearson r', fontsize=10)
ax.set_ylim(-0.75, 0.75)
ax.set_title(f'(b)  {best_inm} Lead Correlation vs All Targets\n'
             '(filled dot: p<0.05)',
             fontsize=11, fontweight='bold')
ax.legend(fontsize=9, framealpha=0.75)

# (c) Time series: best predictor + jet_lat + HFD
ax = fig2.add_subplot(gs2[1, :])
r_jl_best, p_jl_best = pearsonr_safe(best_ts, jet_lat_dt)
r_ze_best, p_ze_best = pearsonr_safe(best_ts, ze_dt)
r_hf_best, p_hf_best = pearsonr_safe(best_ts, hfd_kj_dt)

ln1, = ax.plot(YEARS, norm1d(best_ts),    color='black',     lw=2.2,
               label=f'{best_inm} ({best_slb})')
ln2, = ax.plot(YEARS, norm1d(jet_lat_dt), color='steelblue', lw=2.0, ls='--',
               label=f'JA Jet Lat  (r={r_jl_best:.2f}, p={p_jl_best:.3f})')
ln3, = ax.plot(YEARS, norm1d(ze_dt),      color='darkgreen', lw=2.0, ls='-.',
               label=f'JA ZE       (r={r_ze_best:.2f}, p={p_ze_best:.3f})')
ln4, = ax.plot(YEARS, norm1d(hfd_kj_dt),  color='tomato',    lw=2.0, ls=':',
               label=f'JA KJ HFD  (r={r_hf_best:.2f}, p={p_hf_best:.3f})')
ax.axhline(0, color='gray', lw=0.8, ls=':')
ax.set_xlim(Y0, Y1)
ax.set_ylabel('Normalised anomaly', fontsize=10)
ax.set_xlabel('Year', fontsize=10)
ax.set_title(f'(c)  {best_inm} ({best_slb})  vs  JA Jet Lat / ZE / KJ HFD',
             fontsize=11, fontweight='bold')
ax.legend(fontsize=9, loc='upper right', framealpha=0.75, ncol=2)

fig2.suptitle(f'Best Predictor: {best_inm} ({best_slb})  ->  JA EA Circulation & KJ HFD\n'
              '(detrended 1982-2024)',
              fontsize=13, fontweight='bold')

out2 = f'{OUT_DIR}/Fig_IOD_ENSO_LeadCorr_BestCase.png'
fig2.savefig(out2, dpi=200, bbox_inches='tight')
plt.close(fig2)
print(f'  Saved: {out2}', flush=True)
print('All done.', flush=True)
