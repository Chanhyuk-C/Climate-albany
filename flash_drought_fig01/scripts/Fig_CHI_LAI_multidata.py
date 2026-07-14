import os
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'

"""
Multi-dataset LAI → CHI correlation check
Datasets: ERA5 LAI (0.1°), GIMMS LAI4g (0.5°), GlobMap V3 (0.5°)
Period: 1982-2020 (overlap of all three)
Season: MAM (spring precursor to JA CHI)

Output: Fig_CHI_LAI_multidata.png / .pdf
"""

import numpy as np
import pandas as pd
import netCDF4 as nc
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from scipy import stats
from scipy.stats import theilslopes
import warnings
warnings.filterwarnings('ignore')


def nc_to_np(var):
    arr = var[:]
    if hasattr(arr, 'filled'):
        arr = arr.filled(np.nan)
    return np.asarray(arr, dtype=np.float32)


# ── paths ────────────────────────────────────────────────────────────────────
BASE  = Path("/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought")
QUAL  = BASE / "004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY"

GIMMS_FILE   = Path("/data1/backup/ChanhyukChoi/000.SPS_home/JULES/06.flash_drought_by_Yuan_2023/02.GLEAM_4.1_FD/new_calibrate/GIMMS_LAI4g_V1.2_19822020.nc")
GLOBMAP_DIR  = Path("/data1/backup/ChanhyukChoi/001.SPS_personal/00.OBS/Daily_LAI/002.Globmap-8d/yearly")
ERA5_HV_DIR  = Path("/data1/ERA5/land_level/monthly_0.1/leaf_area_index_high_vegetation/dataset")
ERA5_LV_DIR  = Path("/data1/ERA5/land_level/monthly_0.1/leaf_area_index_low_vegetation/dataset")
CHI_CSV      = QUAL / "chi_unprecedented_events.csv"

OUT_FIG = QUAL / "Fig_CHI_LAI_multidata.png"
OUT_PDF = QUAL / "Fig_CHI_LAI_multidata.pdf"

# ── settings ─────────────────────────────────────────────────────────────────
# Overlap period of all three datasets
YEARS    = np.arange(1982, 2021)   # 1982-2020
NY       = len(YEARS)
LAT_MIN, LAT_MAX = 15.0, 65.0
LON_MIN, LON_MAX = 65.0, 150.0
MAM_MONTHS = [3, 4, 5]

REGIONS = {
    "Mongolia":    (40, 55,  90, 120),
    "S.China":     (20, 35, 105, 125),
    "Korea-Japan": (30, 45, 125, 145),
}
REG_COLORS  = {"Mongolia": "#d62728", "S.China": "#ff7f0e", "Korea-Japan": "#1f77b4"}
DS_STYLES   = {
    "ERA5":    dict(marker='o', ls='-',  lw=1.5, ms=4,  alpha=0.85),
    "GIMMS":   dict(marker='s', ls='--', lw=1.5, ms=4,  alpha=0.85),
    "GlobMap": dict(marker='^', ls=':',  lw=1.5, ms=4,  alpha=0.85),
}
DS_HATCHES  = {"ERA5": '', "GIMMS": '///', "GlobMap": 'xxx'}


def area_wt_mean(arr3d, lats, lons, lat_range, lon_range, land=None):
    """Cosine-lat weighted area mean; arr3d shape (time, lat, lon)."""
    iy = np.where((lats >= lat_range[0]) & (lats <= lat_range[1]))[0]
    ix = np.where((lons >= lon_range[0]) & (lons <= lon_range[1]))[0]
    sub = arr3d[:, iy[:, None], ix[None, :]]
    w   = np.cos(np.deg2rad(lats[iy]))[:, None]
    if land is not None:
        lsub = land[iy[:, None], ix[None, :]]
        w = w * lsub
    w = np.where(np.isfinite(sub), w, np.nan)
    with np.errstate(invalid='ignore'):
        return np.nansum(sub * w, axis=(1, 2)) / np.nansum(w, axis=(1, 2))


def pearson_r_p(x, y):
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 5:
        return np.nan, np.nan
    return stats.pearsonr(x[valid], y[valid])


def detrend(x, years):
    valid = np.isfinite(x)
    if valid.sum() < 3:
        return x.copy()
    trend = np.polyval(np.polyfit(years[valid], x[valid], 1), years)
    return x - trend


# ─────────────────────────────────────────────────────────────────────────────
# 1. CHI ANNUAL TIME SERIES
# ─────────────────────────────────────────────────────────────────────────────
df_chi  = pd.read_csv(CHI_CSV)
print("CHI CSV columns:", list(df_chi.columns))

col_map = {}
for col in df_chi.columns:
    cl = col.lower().replace(' ', '').replace('-', '').replace('_', '')
    if 'mong' in cl:
        col_map["Mongolia"]    = col
    elif 'china' in cl or ('s' in cl and 'c' in cl):
        col_map["S.China"]     = col
    elif 'korea' in cl or 'japan' in cl or 'kj' in cl:
        col_map["Korea-Japan"] = col

# Get CHI series for 1982-2020
chi_series = {}
for rname, col in col_map.items():
    chi_series[rname] = df_chi[df_chi['year'].isin(YEARS)].set_index('year')[col].reindex(YEARS).values.astype(float)
    print(f"  {rname}: CHI col='{col}', valid={np.isfinite(chi_series[rname]).sum()}")

# ─────────────────────────────────────────────────────────────────────────────
# 2. GIMMS LAI4g  (single file, monthly)
# ─────────────────────────────────────────────────────────────────────────────
print("\n[1/3] Loading GIMMS LAI4g ...")
with nc.Dataset(GIMMS_FILE) as d:
    lats_g = np.asarray(d.variables['lat'][:])
    lons_g = np.asarray(d.variables['lon'][:])
    times_raw = nc.num2date(d.variables['time'][:], d.variables['time'].units)
    times_g   = pd.DatetimeIndex([pd.Timestamp(t.year, t.month, t.day) for t in times_raw])
    lai_g_full = nc_to_np(d.variables['LAI'])   # (468, 360, 720)

# Fill physical invalids
lai_g_full = np.where((lai_g_full >= 0) & (lai_g_full <= 10), lai_g_full, np.nan)

# EA subset
iy_g  = np.where((lats_g >= LAT_MIN) & (lats_g <= LAT_MAX))[0]
ix_g  = np.where((lons_g >= LON_MIN) & (lons_g <= LON_MAX))[0]
lats_g_ea = lats_g[iy_g]
lons_g_ea = lons_g[ix_g]
lai_g_ea  = lai_g_full[:, iy_g[:, None], ix_g[None, :]]
land_g    = np.any(np.isfinite(lai_g_ea), axis=0)

# Annual MAM means
lai_g_mam = np.full((NY, len(iy_g), len(ix_g)), np.nan)
for ky, yr in enumerate(YEARS):
    mam_idx = np.where((times_g.year == yr) & (times_g.month.isin(MAM_MONTHS)))[0]
    if mam_idx.size:
        lai_g_mam[ky] = np.nanmean(lai_g_ea[mam_idx], axis=0)

gimms_ts = {}
for rname, (lat_s, lat_n, lon_w, lon_e) in REGIONS.items():
    gimms_ts[rname] = area_wt_mean(lai_g_mam, lats_g_ea, lons_g_ea,
                                   (lat_s, lat_n), (lon_w, lon_e), land_g)
    print(f"  {rname}: valid={np.isfinite(gimms_ts[rname]).sum()}, mean={np.nanmean(gimms_ts[rname]):.2f}")

# ─────────────────────────────────────────────────────────────────────────────
# 3. GLOBMAP V3  (yearly files, 24 time steps per year; MAM = idx 4-9)
# ─────────────────────────────────────────────────────────────────────────────
print("\n[2/3] Loading GlobMap V3 ...")
MAM_IDX_GLOBMAP = [4, 5, 6, 7, 8, 9]   # Mar-1, Mar-16, Apr-1, Apr-16, May-1, May-16

# Read grid from first file
sample_gm = GLOBMAP_DIR / "GlobMapLAIV3.A1982.0.5deg_LAI.nc"
with nc.Dataset(sample_gm) as d:
    lats_gm = np.asarray(d.variables['latitude'][:])   # -90 -> 90
    lons_gm = np.asarray(d.variables['longitude'][:])  # 0 -> 359.5

iy_gm  = np.where((lats_gm >= LAT_MIN) & (lats_gm <= LAT_MAX))[0]
ix_gm  = np.where((lons_gm >= LON_MIN) & (lons_gm <= LON_MAX))[0]
lats_gm_ea = lats_gm[iy_gm]
lons_gm_ea = lons_gm[ix_gm]
FILL_GM    = -32767.0

lai_gm_mam = np.full((NY, len(iy_gm), len(ix_gm)), np.nan, dtype=np.float32)
for ky, yr in enumerate(YEARS):
    fname = GLOBMAP_DIR / f"GlobMapLAIV3.A{yr}.0.5deg_LAI.nc"
    if not fname.exists():
        continue
    with nc.Dataset(fname) as d:
        arr = nc_to_np(d.variables['lai'])   # (24, nlat, nlon)
    arr = arr[MAM_IDX_GLOBMAP][:, iy_gm[:, None], ix_gm[None, :]]
    arr = np.where(arr == FILL_GM, np.nan, arr)
    arr = np.where((arr >= 0) & (arr <= 10), arr, np.nan)
    lai_gm_mam[ky] = np.nanmean(arr, axis=0)

land_gm = np.any(np.isfinite(lai_gm_mam), axis=0)

globmap_ts = {}
for rname, (lat_s, lat_n, lon_w, lon_e) in REGIONS.items():
    globmap_ts[rname] = area_wt_mean(lai_gm_mam, lats_gm_ea, lons_gm_ea,
                                     (lat_s, lat_n), (lon_w, lon_e), land_gm)
    print(f"  {rname}: valid={np.isfinite(globmap_ts[rname]).sum()}, mean={np.nanmean(globmap_ts[rname]):.2f}")

# ─────────────────────────────────────────────────────────────────────────────
# 4. ERA5 LAI  (already computed in previous run, reload from monthly 0.1°)
#    Recompute only for 1982-2020 at 1° grid
# ─────────────────────────────────────────────────────────────────────────────
print("\n[3/3] Loading ERA5 LAI (1982-2020) ...")
COARSEN = 10

with nc.Dataset(ERA5_LV_DIR / "ERA5m-land_198201.nc") as d:
    lats_e5_orig = np.asarray(d.variables['latitude'][:])   # 90 -> -90
    lons_e5_orig = np.asarray(d.variables['longitude'][:])  # 0 -> 360

iy_e5  = np.where((lats_e5_orig >= LAT_MIN) & (lats_e5_orig <= LAT_MAX))[0]
ix_e5  = np.where((lons_e5_orig >= LON_MIN) & (lons_e5_orig <= LON_MAX))[0]
nly_e5 = len(iy_e5) // COARSEN
nlx_e5 = len(ix_e5) // COARSEN
lats_e5 = lats_e5_orig[iy_e5][::COARSEN][:nly_e5]
lons_e5 = lons_e5_orig[ix_e5][::COARSEN][:nlx_e5]

lai_e5_mam = np.full((NY, nly_e5, nlx_e5), np.nan, dtype=np.float32)
for ky, yr in enumerate(YEARS):
    season_vals = []
    for mo in MAM_MONTHS:
        hv_f = ERA5_HV_DIR / f"ERA5m-land_{yr:04d}{mo:02d}.nc"
        lv_f = ERA5_LV_DIR / f"ERA5m-land_{yr:04d}{mo:02d}.nc"
        if not hv_f.exists() or not lv_f.exists():
            continue
        with nc.Dataset(hv_f) as d:
            hv = nc_to_np(d.variables['lai_hv'])[0,
                         iy_e5[0]:iy_e5[-1]+1, ix_e5[0]:ix_e5[-1]+1]
        with nc.Dataset(lv_f) as d:
            lv = nc_to_np(d.variables['lai_lv'])[0,
                         iy_e5[0]:iy_e5[-1]+1, ix_e5[0]:ix_e5[-1]+1]
        combined = hv + lv
        ty = (combined.shape[0] // COARSEN) * COARSEN
        tx = (combined.shape[1] // COARSEN) * COARSEN
        blk = combined[:ty, :tx].reshape(nly_e5, COARSEN, nlx_e5, COARSEN)
        blk = np.where((blk < 0) | (blk > 15), np.nan, blk)
        season_vals.append(np.nanmean(blk, axis=(1, 3)))
    if season_vals:
        lai_e5_mam[ky] = np.nanmean(season_vals, axis=0)

land_e5 = np.any(np.isfinite(lai_e5_mam), axis=0)

era5_ts = {}
for rname, (lat_s, lat_n, lon_w, lon_e) in REGIONS.items():
    era5_ts[rname] = area_wt_mean(lai_e5_mam, lats_e5, lons_e5,
                                  (lat_s, lat_n), (lon_w, lon_e), land_e5)
    print(f"  {rname}: valid={np.isfinite(era5_ts[rname]).sum()}, mean={np.nanmean(era5_ts[rname]):.2f}")

# ─────────────────────────────────────────────────────────────────────────────
# 5. CORRELATION ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────
print("\n--- Correlation: MAM LAI vs JA CHI (raw) ---")
datasets = {"ERA5": era5_ts, "GIMMS": gimms_ts, "GlobMap": globmap_ts}
corr_raw      = {ds: {} for ds in datasets}
corr_detrend  = {ds: {} for ds in datasets}

for dsname, ts_dict in datasets.items():
    print(f"\n  [{dsname}]")
    for rname in REGIONS:
        lai_ts = ts_dict[rname]
        chi_ts = chi_series.get(rname, np.full(NY, np.nan))
        r_raw,   p_raw   = pearson_r_p(lai_ts, chi_ts)
        lai_dt  = detrend(lai_ts, YEARS)
        chi_dt  = detrend(chi_ts, YEARS)
        r_dt,    p_dt    = pearson_r_p(lai_dt, chi_dt)
        corr_raw    [dsname][rname] = (r_raw, p_raw)
        corr_detrend[dsname][rname] = (r_dt,  p_dt)
        sig = '***' if p_dt < 0.001 else '**' if p_dt < 0.01 else '*' if p_dt < 0.05 else 'n.s.'
        print(f"    {rname}: r_raw={r_raw:.2f}(p={p_raw:.3f})  r_detrend={r_dt:.2f}(p={p_dt:.3f}) {sig}")

# ─────────────────────────────────────────────────────────────────────────────
# 6. FIGURE
# ─────────────────────────────────────────────────────────────────────────────
print("\nPlotting ...")

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9,
    'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 7.5,
})

fig = plt.figure(figsize=(16, 10))

# Layout:
# Row 1 (3 panels): MAM LAI time series per region (3 datasets)
# Row 2 (3 panels): Detrended r-value bar chart + scatter for best pair

NREG = len(REGIONS)
reg_names = list(REGIONS.keys())

# ── Row 1: LAI time series ───────────────────────────────────────────────────
axes_ts = [fig.add_subplot(2, 3, i + 1) for i in range(3)]
ds_order = ["ERA5", "GIMMS", "GlobMap"]

for ax, rname in zip(axes_ts, reg_names):
    color = REG_COLORS[rname]
    ax2 = ax.twinx()  # CHI on right axis

    # CHI
    chi_ts = chi_series.get(rname, np.full(NY, np.nan))
    ax2.fill_between(YEARS, chi_ts, alpha=0.15, color='gray', label='CHI (right)')
    ax2.plot(YEARS, chi_ts, color='gray', lw=1.0, alpha=0.6)
    ax2.set_ylabel('JA CHI (σ)', fontsize=8, color='gray')
    ax2.tick_params(axis='y', labelcolor='gray', labelsize=7)
    ax2.set_ylim(-2.5, 4.5)

    # LAI for each dataset
    ts_dicts = [era5_ts, gimms_ts, globmap_ts]
    ds_labels = ds_order
    ds_clrs   = ['#2196F3', '#E91E63', '#4CAF50']
    for ts_dict, dsname, clr in zip(ts_dicts, ds_labels, ds_clrs):
        ts = ts_dict[rname].copy()
        # Normalize to anomaly (z-score) for visual comparison
        valid = np.isfinite(ts)
        ts_z  = (ts - np.nanmean(ts[valid])) / (np.nanstd(ts[valid]) + 1e-9)
        sty   = DS_STYLES[dsname]
        ax.plot(YEARS[valid], ts_z[valid],
                color=clr, label=f'{dsname}',
                marker=sty['marker'], ls=sty['ls'], lw=sty['lw'],
                ms=sty['ms'], alpha=sty['alpha'])

    ax.set_ylabel('MAM LAI anomaly (z)', fontsize=8)
    ax.set_xlabel('Year', fontsize=8)
    ax.axhline(0, color='k', lw=0.4, ls='--')
    ax.set_title(f"({chr(97+reg_names.index(rname))}) {rname}", loc='left',
                 fontweight='bold', fontsize=9)
    ax.set_xlim(1981, 2021)

    # correlation text
    txt_lines = []
    for dsname, clr in zip(ds_order, ds_clrs):
        r, p = corr_detrend[dsname].get(rname, (np.nan, np.nan))
        sig  = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'n.s.'
        txt_lines.append(f"{dsname}: r={r:.2f} {sig}")
    ax.text(0.02, 0.03, '\n'.join(txt_lines), transform=ax.transAxes,
            fontsize=7, va='bottom', ha='left',
            bbox=dict(facecolor='white', alpha=0.85, edgecolor='#ccc', pad=2))

# Legend (shared)
from matplotlib.lines import Line2D
ds_clrs = ['#2196F3', '#E91E63', '#4CAF50']
legend_handles = [
    Line2D([0], [0], color=c, lw=1.5, ls=DS_STYLES[n]['ls'],
           marker=DS_STYLES[n]['marker'], ms=4, label=n)
    for n, c in zip(ds_order, ds_clrs)
]
legend_handles += [mpatches.Patch(facecolor='gray', alpha=0.3, label='JA CHI (right)')]
axes_ts[0].legend(handles=legend_handles, loc='upper left', fontsize=7,
                  framealpha=0.9, ncol=2)

# ── Row 2: Bar chart of detrended r-values ────────────────────────────────────
ax_bar = fig.add_subplot(2, 3, 4)
bar_w  = 0.22
n_ds   = len(ds_order)
x_pos  = np.arange(NREG)
bar_colors = ['#2196F3', '#E91E63', '#4CAF50']

for ki, (dsname, bcolor) in enumerate(zip(ds_order, bar_colors)):
    r_vals = [corr_detrend[dsname][rn][0] for rn in reg_names]
    p_vals = [corr_detrend[dsname][rn][1] for rn in reg_names]
    xpos_k = x_pos + (ki - 1) * bar_w
    bars = ax_bar.bar(xpos_k, r_vals, width=bar_w - 0.02,
                      color=bcolor, alpha=0.75,
                      hatch=DS_HATCHES[dsname], label=dsname,
                      edgecolor='k', linewidth=0.4)
    # Significance markers
    for xi, (r, p) in zip(xpos_k, zip(r_vals, p_vals)):
        if np.isnan(r):
            continue
        sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''
        if sig:
            ypos = r + 0.02 if r >= 0 else r - 0.05
            ax_bar.text(xi, ypos, sig, ha='center', va='bottom',
                        fontsize=8, fontweight='bold', color=bcolor)

ax_bar.axhline(0, color='k', lw=0.7)
# Significance threshold lines
for alpha_str, p_thr, ls in [('p<0.05', 0.05, '--'), ('p<0.1', 0.10, ':')]:
    # Use t-distribution: for n=39, df=37, two-tailed
    from scipy.stats import t as t_dist
    r_crit = np.sqrt(t_dist.ppf(1 - p_thr/2, df=NY - 2) ** 2 /
                     (NY - 2 + t_dist.ppf(1 - p_thr/2, df=NY - 2) ** 2))
    ax_bar.axhline( r_crit, color='#555', lw=0.8, ls=ls, alpha=0.7)
    ax_bar.axhline(-r_crit, color='#555', lw=0.8, ls=ls, alpha=0.7)
    ax_bar.text(NREG - 0.5, r_crit + 0.01, alpha_str, fontsize=7, color='#555')

ax_bar.set_xticks(x_pos)
ax_bar.set_xticklabels(reg_names, fontsize=8)
ax_bar.set_ylabel('Pearson r (detrended)', fontsize=8)
ax_bar.set_ylim(-0.5, 0.55)
ax_bar.set_title('(d) MAM LAI → JA CHI: detrended r', loc='left',
                 fontweight='bold', fontsize=9)
ax_bar.legend(fontsize=7.5, loc='upper right')

# ── Row 2, Panels e-f: Scatter of best pair (GIMMS and GlobMap) ──────────────
for kidx, dsname in enumerate(["GIMMS", "GlobMap"]):
    ax_sc = fig.add_subplot(2, 3, 5 + kidx)
    ts_dict = {"GIMMS": gimms_ts, "GlobMap": globmap_ts}[dsname]

    # Find region with strongest (detrended) correlation
    r_vals = [(abs(corr_detrend[dsname][rn][0]), rn) for rn in reg_names
              if np.isfinite(corr_detrend[dsname][rn][0])]
    best_rname = max(r_vals, key=lambda x: x[0])[1] if r_vals else reg_names[0]
    color = REG_COLORS[best_rname]

    lai_ts  = ts_dict[best_rname]
    chi_ts  = chi_series.get(best_rname, np.full(NY, np.nan))
    lai_dt  = detrend(lai_ts, YEARS)
    chi_dt  = detrend(chi_ts, YEARS)
    valid   = np.isfinite(lai_dt) & np.isfinite(chi_dt)
    r, p    = pearson_r_p(lai_dt, chi_dt)
    sig_str = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'n.s.'

    ax_sc.scatter(lai_dt[valid], chi_dt[valid], c=color, s=25, alpha=0.65,
                  zorder=3)
    # Highlight 2022 if in period
    idx22 = np.where(YEARS == 2022)[0]
    if idx22.size and np.isfinite(lai_dt[idx22[0]]) and np.isfinite(chi_dt[idx22[0]]):
        ax_sc.scatter(lai_dt[idx22[0]], chi_dt[idx22[0]], c='k', s=100,
                      marker='*', zorder=5, label='2022')

    if valid.sum() >= 3:
        m, b = np.polyfit(lai_dt[valid], chi_dt[valid], 1)
        xx   = np.linspace(lai_dt[valid].min(), lai_dt[valid].max(), 50)
        ax_sc.plot(xx, m * xx + b, '--', color=color, lw=1.5)

    ax_sc.axhline(0, color='k', lw=0.4)
    ax_sc.axvline(0, color='k', lw=0.4)
    label_idx = chr(101 + kidx)  # 'e', 'f'
    ax_sc.set_title(f'({label_idx}) {dsname}: {best_rname}\nr = {r:.2f} {sig_str}',
                    loc='left', fontweight='bold', fontsize=9)
    ax_sc.set_xlabel(f'MAM {dsname} LAI anomaly\n(m² m⁻², detrended)', fontsize=8)
    ax_sc.set_ylabel('JA CHI anomaly (σ, detrended)', fontsize=8)

plt.suptitle("Spring (MAM) LAI → Summer CHI: Multi-Dataset Consistency Check\n"
             "(ERA5, GIMMS LAI4g V1.2, GlobMap V3 | 1982–2020 | detrended)",
             fontsize=10, fontweight='bold', y=1.01)
plt.tight_layout(rect=[0, 0, 1, 1])
plt.savefig(OUT_FIG, dpi=200, bbox_inches='tight')
plt.savefig(OUT_PDF, dpi=150, bbox_inches='tight')
plt.close()
print(f"\nSaved: {OUT_FIG}")
print("Done.")
