import os
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'

"""
Z500 Stationarity → JA CHI Intensity
======================================
가설: 고기압이 정체(stationary)할수록 HFD 강도(CHI)가 강해지는가?

Metrics (JA pentads, KJ 30-45N 125-145E):
  z_amp    : JA-mean Z500 anomaly (gpm)        — amplitude
  z_std    : std of pentad Z500 anomaly         — variability (↓=more stationary)
  z_lag1   : lag-1 AC of pentad anomaly         — persistence
  z_snr    : z_amp / z_std                      — stationarity index (amp/variability)
  z_persist: fraction of JA pentads with Z500 anom > 0
  z_consec : max consecutive pentads with Z500 anom > 0

Figure (3×2):
  (a) Scatter z_amp vs CHI_KJ
  (b) Scatter z_snr vs CHI_KJ   ← key panel
  (c) Scatter z_lag1 vs CHI_KJ
  (d) Composite map: Top-7 CHI years Z500 anomaly
  (e) Composite map: Bottom-7 CHI years Z500 anomaly
  (f) Correlation summary bar chart (6 metrics)
"""

import numpy as np
import pandas as pd
import netCDF4 as nc
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from pathlib import Path
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

G = 9.80665  # m/s² → gpm

# ── paths ─────────────────────────────────────────────────────────────────────
Z500_FILE = Path("/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/"
                 "Flash_drought/004.Teleconnection/data/ERA5-z500_pentad_19802025.nc")
QUAL = Path("/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/"
            "Flash_drought/004.Teleconnection/figure01/EastAsia/"
            "true_vertical_overlap/FINAL_QUALITY")
CHI_CSV = QUAL / "chi_unprecedented_events.csv"
OUT_FIG = QUAL / "Fig_CHI_Z500_stationarity.png"
OUT_PDF = QUAL / "Fig_CHI_Z500_stationarity.pdf"

# ── domains ───────────────────────────────────────────────────────────────────
YEARS  = np.arange(1982, 2026)
NY     = len(YEARS)
KJ_LAT = (30, 45)
KJ_LON = (125, 145)
EA_LAT = (15, 65)
EA_LON = (60, 165)

# ── helpers ───────────────────────────────────────────────────────────────────
def detrend_ts(x, yrs=None):
    x = np.asarray(x, dtype=float)
    if yrs is None:
        yrs = np.arange(len(x))
    valid = np.isfinite(x)
    if valid.sum() < 3:
        return x.copy()
    out = x.copy()
    out[valid] = x[valid] - np.polyval(np.polyfit(yrs[valid], x[valid], 1), yrs[valid])
    return out

def rp(x, y):
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 6:
        return np.nan, np.nan
    return stats.pearsonr(x[valid], y[valid])

def sig_str(p):
    if np.isnan(p): return ''
    return '***' if p<.001 else '**' if p<.01 else '*' if p<.05 else ('†' if p<.10 else 'n.s.')

def lag1_ac(x):
    """Lag-1 autocorrelation, NaN-safe."""
    x = np.asarray(x, dtype=float)
    valid = np.isfinite(x)
    if valid.sum() < 4:
        return np.nan
    # remove mean
    xm = x[valid] - np.nanmean(x[valid])
    if len(xm) < 2:
        return np.nan
    r, _ = stats.pearsonr(xm[:-1], xm[1:])
    return r

def max_consec_positive(x):
    """Max consecutive positive values."""
    x = np.asarray(x, dtype=float)
    mc = 0; cur = 0
    for v in x:
        if np.isfinite(v) and v > 0:
            cur += 1; mc = max(mc, cur)
        else:
            cur = 0
    return mc


# ─────────────────────────────────────────────────────────────────────────────
# 1. Load Z500 pentad data
# ─────────────────────────────────────────────────────────────────────────────
print("Loading Z500 pentad file ...")
with nc.Dataset(Z500_FILE) as d:
    lats = np.array(d.variables['lat'][:])    # -90→90 ascending
    lons = np.array(d.variables['lon'][:])    # -180→179
    t_var = d.variables['time']
    t_arr = nc.num2date(t_var[:], t_var.units)
    t_dates = pd.DatetimeIndex([pd.Timestamp(t.year, t.month, t.day) for t in t_arr])
    z_all  = np.array(d.variables['z'][:], dtype=np.float32) / G  # gpm

# lon: -180→179. KJ: 125-145E, EA: 60-165E (stays positive)
# Convert lon to 0-360 for easier handling, or work in -180→179
# KJ_LON=(125,145), EA_LON=(60,165) → no negative lons needed here

iy_kj = np.where((lats >= KJ_LAT[0]) & (lats <= KJ_LAT[1]))[0]
ix_kj = np.where((lons >= KJ_LON[0]) & (lons <= KJ_LON[1]))[0]
iy_ea = np.where((lats >= EA_LAT[0]) & (lats <= EA_LAT[1]))[0]
ix_ea = np.where((lons >= EA_LON[0]) & (lons <= EA_LON[1]))[0]
lats_kj = lats[iy_kj]
lats_ea = lats[iy_ea]
lons_ea  = lons[ix_ea]

w_kj = np.cos(np.deg2rad(lats_kj))[:, None]

# JA (July-August) mask
mask_ja = (t_dates.month == 7) | (t_dates.month == 8)
z_kj_all = z_all[:, iy_kj[0]:iy_kj[-1]+1, ix_kj[0]:ix_kj[-1]+1]
z_ea_all  = z_all[:, iy_ea[0]:iy_ea[-1]+1, ix_ea[0]:ix_ea[-1]+1]
del z_all  # free memory

# Area-weighted KJ mean timeseries
w_broadcast = np.where(np.isfinite(z_kj_all),
                       w_kj[None, :, :],
                       np.nan)
kj_ts = (np.nansum(z_kj_all * w_broadcast, axis=(1,2)) /
         np.nansum(w_broadcast, axis=(1,2)))  # shape (3329,)

print(f"  Total pentads: {len(kj_ts)}, JA pentads: {mask_ja.sum()}")


# ─────────────────────────────────────────────────────────────────────────────
# 2. JA pentad anomaly (remove climatological JA pentad mean)
# ─────────────────────────────────────────────────────────────────────────────
# For each JA pentad position (1=Jul1-5, 2=Jul6-10, ...), compute clim across years
# Use pentad ordinal within JA: 0-indexed position of pentad within each year's JA
ja_years = t_dates[mask_ja].year.values
ja_months = t_dates[mask_ja].month.values
ja_days   = t_dates[mask_ja].day.values
kj_ts_ja  = kj_ts[mask_ja]

# Assign pentad position within JA for each record
# Use (month*100+day) as sorting key within JA
ja_key = ja_months * 100 + ja_days  # e.g., 701, 706, 711 ...
unique_keys = np.sort(np.unique(ja_key))  # all unique pentad dates in JA
N_PENT_JA   = len(unique_keys)
print(f"  Unique JA pentad positions: {N_PENT_JA}")

# Build dictionary: key → list of (year_idx, value)
pent_idx = np.array([np.where(unique_keys == k)[0][0] for k in ja_key])

# Climatology: mean across all years for each pentad position
clim_kj = np.full(N_PENT_JA, np.nan)
for pi in range(N_PENT_JA):
    vals = kj_ts_ja[pent_idx == pi]
    clim_kj[pi] = np.nanmean(vals)

# Anomaly
kj_anom_ja = kj_ts_ja - clim_kj[pent_idx]


# ─────────────────────────────────────────────────────────────────────────────
# 3. Annual metrics (1982-2025)
# ─────────────────────────────────────────────────────────────────────────────
z_amp     = np.full(NY, np.nan)
z_std     = np.full(NY, np.nan)
z_lag1    = np.full(NY, np.nan)
z_snr     = np.full(NY, np.nan)
z_persist = np.full(NY, np.nan)
z_consec  = np.full(NY, np.nan)
z_mean_ea = np.full((NY, len(iy_ea), len(ix_ea)), np.nan)  # for composite

# EA JA mean for composite
ea_ja_mask_by_year = {}
for yi, yr in enumerate(YEARS):
    yr_mask = mask_ja & (t_dates.year == yr)
    if yr_mask.sum() == 0:
        continue
    anom = kj_anom_ja[ja_years == yr]
    z_amp[yi]     = np.nanmean(anom)
    z_std[yi]     = np.nanstd(anom, ddof=1)
    z_lag1[yi]    = lag1_ac(anom)
    with np.errstate(invalid='ignore'):
        z_snr[yi] = z_amp[yi] / z_std[yi] if z_std[yi] > 0 else np.nan
    z_persist[yi] = np.nanmean(anom > 0)
    z_consec[yi]  = max_consec_positive(anom)
    # EA JA-mean for composite
    z_mean_ea[yi] = np.nanmean(z_ea_all[yr_mask], axis=0)

# EA anomaly for composite (remove JA climatology for each pentad position)
w_ea = np.cos(np.deg2rad(lats_ea))[:, None]
w_ea_bc = np.where(np.isfinite(z_mean_ea),
                   w_ea[None, :, :],
                   np.nan)
ea_clim = np.nanmean(z_mean_ea, axis=0)  # shape (nlat_ea, nlon_ea)
z_anom_ea = z_mean_ea - ea_clim[None, :, :]


# ─────────────────────────────────────────────────────────────────────────────
# 4. CHI_KJ
# ─────────────────────────────────────────────────────────────────────────────
df_chi = pd.read_csv(CHI_CSV)
col_kj = [c for c in df_chi.columns if 'korea' in c.lower() or 'kj' in c.lower()][0]
chi_raw = df_chi.set_index('year')[col_kj].reindex(YEARS).values.astype(float)
chi_dt  = detrend_ts(chi_raw, YEARS)

# Detrend all metrics
metrics = {
    'Z500 Amplitude\n(z_amp, gpm)':   (z_amp,     False, '#C62828'),
    'Stationarity Index\n(z_snr)':    (z_snr,     False, '#1565C0'),
    'Lag-1 AC\n(z_lag1)':             (z_lag1,    False, '#2E7D32'),
    'Variability↓\n(z_std, gpm)':     (z_std,     True,  '#F57C00'),
    'Persistence\n(z_persist)':       (z_persist, False, '#6A1B9A'),
    'Max consec.\n(z_consec, pent)':  (z_consec,  False, '#00838F'),
}

print("\n=== Correlations: Z500 metrics vs KJ CHI (detrended) ===")
corr_results = {}
for mname, (ts, invert, col) in metrics.items():
    ts_dt = detrend_ts(ts, YEARS)
    if invert:
        ts_dt = -ts_dt  # lower std = more stationary = positive correlation expected
    r, p  = rp(ts_dt, chi_dt)
    r_raw, p_raw = rp(ts, chi_raw)
    ss = sig_str(p)
    print(f"  {mname.replace(chr(10),' '):<35}: r_det={r:.3f} {ss}  r_raw={r_raw:.3f}")
    corr_results[mname] = (ts, ts_dt, invert, col, r, p, r_raw, p_raw)


# ─────────────────────────────────────────────────────────────────────────────
# 5. Composite years
# ─────────────────────────────────────────────────────────────────────────────
valid_chi = np.where(np.isfinite(chi_raw))[0]
sorted_idx = valid_chi[np.argsort(chi_raw[valid_chi])]
N_COMP = 7
top_idx = sorted_idx[-N_COMP:]   # highest CHI
bot_idx = sorted_idx[:N_COMP]    # lowest CHI
top_yrs = YEARS[top_idx]
bot_yrs = YEARS[bot_idx]
print(f"\nTop-{N_COMP} CHI years: {top_yrs} → CHI={chi_raw[top_idx]}")
print(f"Bot-{N_COMP} CHI years: {bot_yrs} → CHI={chi_raw[bot_idx]}")

comp_top  = np.nanmean(z_anom_ea[top_idx], axis=0)
comp_bot  = np.nanmean(z_anom_ea[bot_idx], axis=0)
comp_diff = comp_top - comp_bot

# t-test for each grid point (top vs bottom)
t_map = np.full(comp_diff.shape, np.nan)
p_map = np.full(comp_diff.shape, np.nan)
for ii in range(comp_diff.shape[0]):
    for jj in range(comp_diff.shape[1]):
        top_vals = z_anom_ea[top_idx, ii, jj]
        bot_vals = z_anom_ea[bot_idx, ii, jj]
        valid_t = np.isfinite(top_vals) & np.isfinite(bot_vals[:len(top_vals)])
        if valid_t.sum() < 3:
            continue
        t_val, p_val = stats.ttest_ind(top_vals[valid_t], bot_vals[valid_t])
        t_map[ii, jj] = t_val
        p_map[ii, jj] = p_val

# ─────────────────────────────────────────────────────────────────────────────
# 6. FIGURE
# ─────────────────────────────────────────────────────────────────────────────
print("\nPlotting ...")
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 9,
    'axes.labelsize': 9, 'axes.titlesize': 9,
    'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'legend.fontsize': 7.5,
})

fig = plt.figure(figsize=(18, 12))
gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.35)

# color for year
CMAP_YR = plt.cm.RdYlBu_r

def scatter_panel(ax, x_raw, x_dt, y_dt, chi_yrs, xlabel, color, invert=False,
                  panel_label=''):
    valid = np.isfinite(x_dt) & np.isfinite(y_dt)
    x_plt = -x_dt if invert else x_dt
    sc = ax.scatter(x_plt[valid], y_dt[valid],
                    c=chi_yrs[valid], cmap=CMAP_YR, s=35, alpha=0.75, zorder=3)
    plt.colorbar(sc, ax=ax, label='Year', fraction=0.035, pad=0.04)
    for yr in [1994, 2015, 2018, 2022, 2023, 2025]:
        idx = np.where(chi_yrs == yr)[0]
        if idx.size and valid[idx[0]]:
            ax.annotate(str(yr), (x_plt[idx[0]], y_dt[idx[0]]),
                        textcoords='offset points', xytext=(3, 2),
                        fontsize=7, fontweight='bold', color='k')
    if valid.sum() >= 3:
        m, b = np.polyfit(x_plt[valid], y_dt[valid], 1)
        xx = np.linspace(x_plt[valid].min(), x_plt[valid].max(), 50)
        ax.plot(xx, m * xx + b, '--', color=color, lw=1.5)
    r, p = rp(x_plt, y_dt)
    ss = sig_str(p)
    ax.axhline(0, color='k', lw=0.4); ax.axvline(0, color='k', lw=0.4)
    xl = f"{'−' if invert else ''}{xlabel}"
    ax.set_xlabel(xl, fontsize=8)
    ax.set_ylabel('KJ JA CHI (σ, detrended)', fontsize=8)
    wt = 'bold' if p < 0.10 else 'normal'
    ax.set_title(f"({panel_label}) {xlabel.split(chr(10))[0]}\nr={r:.3f} {ss}",
                 loc='left', fontweight='bold', fontsize=9)

# ── (a) z_amp scatter ────────────────────────────────────────────────────────
ax_a = fig.add_subplot(gs[0, 0])
_, ts_dt_amp, _, col_amp, _, _, _, _ = corr_results['Z500 Amplitude\n(z_amp, gpm)']
scatter_panel(ax_a, z_amp, ts_dt_amp, chi_dt, YEARS,
              'Z500 Amplitude (gpm, detrended)', col_amp, panel_label='a')

# ── (b) z_snr scatter ────────────────────────────────────────────────────────
ax_b = fig.add_subplot(gs[0, 1])
_, ts_dt_snr, _, col_snr, _, _, _, _ = corr_results['Stationarity Index\n(z_snr)']
scatter_panel(ax_b, z_snr, ts_dt_snr, chi_dt, YEARS,
              'Stationarity Index z_snr', col_snr, panel_label='b')

# ── (c) z_lag1 scatter ───────────────────────────────────────────────────────
ax_c = fig.add_subplot(gs[0, 2])
_, ts_dt_lag1, _, col_lag1, _, _, _, _ = corr_results['Lag-1 AC\n(z_lag1)']
scatter_panel(ax_c, z_lag1, ts_dt_lag1, chi_dt, YEARS,
              'Lag-1 AC (z_lag1, detrended)', col_lag1, panel_label='c')

# ── (d) Composite map: Top-N CHI years Z500 anomaly ─────────────────────────
def map_panel(ax, data, lons_ea, lats_ea, p_map_in, title, cmap='RdBu_r',
              vmax=30, hatching=True):
    proj = ccrs.PlateCarree()
    ax.set_extent([EA_LON[0], EA_LON[1], EA_LAT[0], EA_LAT[1]], crs=proj)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.6)
    ax.add_feature(cfeature.BORDERS, linewidth=0.3, linestyle=':')
    ax.add_feature(cfeature.LAND, facecolor='#f5f5f5', zorder=0)
    lons2d, lats2d = np.meshgrid(lons_ea, lats_ea)
    cf = ax.contourf(lons2d, lats2d, data, levels=np.linspace(-vmax, vmax, 21),
                     cmap=cmap, extend='both', transform=proj)
    plt.colorbar(cf, ax=ax, label='Z500 anomaly (gpm)', fraction=0.04, pad=0.04,
                 orientation='horizontal', shrink=0.85)
    # Stipple where p < 0.10
    if hatching and p_map_in is not None:
        sig_mask = p_map_in < 0.10
        ax.scatter(lons2d[sig_mask], lats2d[sig_mask],
                   color='k', s=1.5, alpha=0.5, transform=proj, zorder=4)
    # KJ box
    from matplotlib.patches import Rectangle
    rect = Rectangle((KJ_LON[0], KJ_LAT[0]),
                     KJ_LON[1]-KJ_LON[0], KJ_LAT[1]-KJ_LAT[0],
                     linewidth=2, edgecolor='k', facecolor='none',
                     transform=proj, zorder=5)
    ax.add_patch(rect)
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, color='gray', alpha=0.5)
    gl.top_labels = False; gl.right_labels = False
    gl.xlabel_style = {'size': 7}; gl.ylabel_style = {'size': 7}
    ax.set_title(title, loc='left', fontweight='bold', fontsize=9)

ax_d = fig.add_subplot(gs[1, 0], projection=ccrs.PlateCarree())
map_panel(ax_d, comp_top, lons_ea, lats_ea, None,
          f'(d) Top-{N_COMP} CHI yrs Z500 anom\n{list(top_yrs)}',
          vmax=30)

ax_e = fig.add_subplot(gs[1, 1], projection=ccrs.PlateCarree())
map_panel(ax_e, comp_bot, lons_ea, lats_ea, None,
          f'(e) Bot-{N_COMP} CHI yrs Z500 anom\n{list(bot_yrs)}',
          vmax=30)

# ── (f) Correlation bar chart ─────────────────────────────────────────────────
ax_f = fig.add_subplot(gs[1, 2])
short_names  = ['Amplitude\n(z_amp)', 'Stationarity\n(z_snr)', 'Lag-1 AC\n(z_lag1)',
                '−Variability\n(−z_std)', 'Persistence\n(z_persist)', 'Max consec.\n(z_consec)']
r_vals = []
p_vals = []
cols   = []
for mname, (ts, ts_dt, inv, col, r, p, r_raw, p_raw) in corr_results.items():
    r_vals.append(r); p_vals.append(p); cols.append(col)

x_pos = np.arange(len(r_vals))
bars  = ax_f.bar(x_pos, r_vals, color=cols, alpha=0.8, edgecolor='k', linewidth=0.5)
ax_f.axhline(0, color='k', lw=0.7)

# Significance thresholds
from scipy.stats import t as tdist
r05 = np.sqrt(tdist.ppf(0.975, NY-2)**2 / (NY-2+tdist.ppf(0.975, NY-2)**2))
r10 = np.sqrt(tdist.ppf(0.95,  NY-2)**2 / (NY-2+tdist.ppf(0.95, NY-2)**2))
ax_f.axhline( r05, color='#333', lw=1.0, ls='--', alpha=0.7)
ax_f.axhline(-r05, color='#333', lw=1.0, ls='--', alpha=0.7)
ax_f.axhline( r10, color='#888', lw=0.8, ls=':', alpha=0.7)
ax_f.axhline(-r10, color='#888', lw=0.8, ls=':', alpha=0.7)
ax_f.text(5.5, r05+0.02, 'p=0.05', fontsize=7, color='#333', ha='right')
ax_f.text(5.5, r10+0.02, 'p=0.10', fontsize=7, color='#888', ha='right')

for i, (r, p) in enumerate(zip(r_vals, p_vals)):
    ss = sig_str(p)
    if ss and ss != 'n.s.':
        ax_f.text(i, r + (0.02 if r >= 0 else -0.04), ss,
                  ha='center', va='bottom', fontsize=8, fontweight='bold')

ax_f.set_xticks(x_pos)
ax_f.set_xticklabels(short_names, fontsize=7.5, rotation=15, ha='right')
ax_f.set_ylabel('Detrended Pearson r (vs KJ CHI)', fontsize=8)
ax_f.set_ylim(-0.6, 0.7)
ax_f.set_title('(f) Z500 metric correlations\nwith KJ JA CHI',
               loc='left', fontweight='bold', fontsize=9)

plt.suptitle(
    "고기압 정체성(Stationarity) → Korea-Japan HFD 강도(CHI) 분석\n"
    "Z500 pentad (ERA5, 1982–2025) | KJ domain: 30-45°N, 125-145°E",
    fontsize=10.5, fontweight='bold', y=1.02)

plt.savefig(OUT_FIG, dpi=200, bbox_inches='tight')
plt.savefig(OUT_PDF, dpi=150, bbox_inches='tight')
plt.close()

print(f"\nSaved: {OUT_FIG}")
print("Done.")
