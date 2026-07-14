import os
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'

"""
Spring Snow → JA CHI Intensity Analysis

Hypothesis:
  Less spring snow (early snowmelt / early bare ground) →
    (1) reduced snowmelt soil-moisture recharge
    (2) albedo feedback (more SW absorbed → warmer soil)
  → drier, hotter soil entering summer → higher CHI intensity

Predictors (spring, FM = Feb-Mar): SWE, snow cover fraction, snow albedo
Response: JA CHI by region (Mongolia, S.China, Korea-Japan, EA)

Also includes:
  - Spatial trend maps (FM SWE, snowc)
  - Regional time series + scatter (detrended)
  - Partial correlation: r(SWE, CHI | Tair_spring) to isolate snow effect

Output:
  Fig_CHI_Snow_v1.png / .pdf
"""

import numpy as np
import pandas as pd
import netCDF4 as nc
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from pathlib import Path
from scipy import stats
from scipy.stats import theilslopes, mannwhitneyu
from matplotlib.lines import Line2D
import warnings
warnings.filterwarnings('ignore')


def nc_to_np(var):
    arr = var[:]
    if hasattr(arr, 'filled'):
        arr = arr.filled(np.nan)
    return np.asarray(arr, dtype=np.float32)


# ── paths ────────────────────────────────────────────────────────────────────
BASE = Path("/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought")
QUAL = BASE / "004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY"

SWE_DIR    = Path("/data1/ERA5/land_level/monthly_0.1/snow_depth_water_equivalent/dataset")
SNOWC_DIR  = Path("/data1/ERA5/land_level/monthly_0.1/snow_cover/dataset")
TAIR_DIR   = Path("/data1/ERA5/land_level/monthly_0.1/2m_temperature/dataset")
CHI_CSV    = QUAL / "chi_unprecedented_events.csv"
OUT_FIG    = QUAL / "Fig_CHI_Snow_v1.png"
OUT_PDF    = QUAL / "Fig_CHI_Snow_v1.pdf"

YEARS   = np.arange(1982, 2026)
NY      = len(YEARS)
LAT_MIN, LAT_MAX = 15.0, 65.0
LON_MIN, LON_MAX = 65.0, 150.0

# Spring predictors: Feb-Mar (late winter snowpack → how much snow before melt)
# and AM (Apr-May, melt phase) for sensitivity
FM_MONTHS  = [2, 3]       # main predictor: Feb-Mar snowpack
MAM_MONTHS = [3, 4, 5]    # also test

REGIONS = {
    "Mongolia":    (40, 55,  90, 120),
    "S.China":     (20, 35, 105, 125),
    "Korea-Japan": (30, 45, 125, 145),
}
REG_COLORS = {"Mongolia": "#d62728", "S.China": "#ff7f0e", "Korea-Japan": "#1f77b4"}
COARSEN    = 10    # 0.1° → 1°


# ── helpers ──────────────────────────────────────────────────────────────────
def area_wt_mean(arr3d, lats, lons, lat_range, lon_range, land=None):
    iy = np.where((lats >= lat_range[0]) & (lats <= lat_range[1]))[0]
    ix = np.where((lons >= lon_range[0]) & (lons <= lon_range[1]))[0]
    sub = arr3d[:, iy[:, None], ix[None, :]]
    w   = np.cos(np.deg2rad(lats[iy]))[:, None]
    if land is not None:
        w = w * land[iy[:, None], ix[None, :]]
    w = np.where(np.isfinite(sub), w, np.nan)
    with np.errstate(invalid='ignore'):
        return np.nansum(sub * w, axis=(1, 2)) / np.nansum(w, axis=(1, 2))


def detrend(x, years=None):
    if years is None:
        years = YEARS
    x = np.asarray(x, dtype=float)
    valid = np.isfinite(x)
    if valid.sum() < 3:
        return x.copy()
    trend = np.polyval(np.polyfit(years[valid], x[valid], 1), years)
    out = x.copy()
    out[valid] = x[valid] - trend[valid]
    return out


def pearson_rp(x, y):
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 5:
        return np.nan, np.nan
    return stats.pearsonr(x[valid], y[valid])


def partial_r(x, y, z):
    """Partial correlation r(x,y|z): correlation of x,y after removing linear effect of z."""
    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if valid.sum() < 6:
        return np.nan, np.nan
    xv, yv, zv = x[valid], y[valid], z[valid]
    # residuals
    res_x = xv - np.polyval(np.polyfit(zv, xv, 1), zv)
    res_y = yv - np.polyval(np.polyfit(zv, yv, 1), zv)
    return stats.pearsonr(res_x, res_y)


def sen_mk_grid(arr3d, years, land, stride=2):
    """Sen slope + MK p-value per pixel; return (slope/decade, p_val)."""
    ny, nlat, nlon = arr3d.shape
    slopes = np.full((nlat, nlon), np.nan)
    pvals  = np.full((nlat, nlon), np.nan)
    for j in range(0, nlat, stride):
        for i in range(0, nlon, stride):
            if not land[j, i]:
                continue
            x = np.asarray(arr3d[:, j, i], dtype=float)
            valid = np.isfinite(x)
            if valid.sum() < 15:
                continue
            try:
                slp = theilslopes(x[valid], years[valid])[0] * 10
            except Exception:
                continue
            n = valid.sum(); xv = x[valid]
            s = 0
            for ii in range(n - 1):
                for jj in range(ii + 1, n):
                    s += np.sign(xv[jj] - xv[ii])
            vs = n * (n - 1) * (2 * n + 5) / 18
            z  = (s - 1) / np.sqrt(vs) if s > 0 else ((s + 1) / np.sqrt(vs) if s < 0 else 0.0)
            p  = 2 * (1 - stats.norm.cdf(abs(z)))
            j1, j2 = j, min(j + stride, nlat)
            i1, i2 = i, min(i + stride, nlon)
            slopes[j1:j2, i1:i2] = slp
            pvals [j1:j2, i1:i2] = p
    return slopes, pvals


# ── load grid info once ───────────────────────────────────────────────────────
sample = SWE_DIR / "ERA5m-land_198203.nc"
with nc.Dataset(sample) as d:
    lats_orig = np.asarray(d.variables['latitude'][:])   # 90 -> -90
    lons_orig = np.asarray(d.variables['longitude'][:])  # 0  -> 360

iy_sub  = np.where((lats_orig >= LAT_MIN) & (lats_orig <= LAT_MAX))[0]
ix_sub  = np.where((lons_orig >= LON_MIN) & (lons_orig <= LON_MAX))[0]
nly     = len(iy_sub) // COARSEN
nlx     = len(ix_sub) // COARSEN
lats_1  = lats_orig[iy_sub][::COARSEN][:nly]
lons_1  = lons_orig[ix_sub][::COARSEN][:nlx]


def load_season_1deg(directory, varname, years, months, fill_thresh=None):
    """Load monthly files → coarsen to 1° → annual seasonal mean.
    fill_thresh: values above this are set to NaN (for SWE in m, e.g. 100)."""
    out = np.full((len(years), nly, nlx), np.nan, dtype=np.float32)
    for ky, yr in enumerate(years):
        vals = []
        for mo in months:
            fname = directory / f"ERA5m-land_{yr:04d}{mo:02d}.nc"
            if not fname.exists():
                continue
            with nc.Dataset(fname) as d:
                raw = nc_to_np(d.variables[varname])[0,
                               iy_sub[0]:iy_sub[-1] + 1,
                               ix_sub[0]:ix_sub[-1] + 1]
            raw = np.where(raw < -1e9, np.nan, raw)
            if fill_thresh is not None:
                raw = np.where(raw > fill_thresh, np.nan, raw)
            raw = np.where(raw < 0, np.nan, raw)
            ty  = (raw.shape[0] // COARSEN) * COARSEN
            tx  = (raw.shape[1] // COARSEN) * COARSEN
            blk = raw[:ty, :tx].reshape(nly, COARSEN, nlx, COARSEN)
            vals.append(np.nanmean(blk, axis=(1, 3)))
        if vals:
            out[ky] = np.nanmean(vals, axis=0)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD SPRING SWE, SNOW COVER, T2m (for partial corr)
# ─────────────────────────────────────────────────────────────────────────────
print("[1/5] Loading SWE (FM) ...")
swe_fm  = load_season_1deg(SWE_DIR,   'sd',    YEARS, FM_MONTHS,  fill_thresh=100)  # m w.e.
swe_mam = load_season_1deg(SWE_DIR,   'sd',    YEARS, MAM_MONTHS, fill_thresh=100)
print("[2/5] Loading snow cover (FM) ...")
snowc_fm  = load_season_1deg(SNOWC_DIR, 'snowc', YEARS, FM_MONTHS,  fill_thresh=101)  # %
snowc_mam = load_season_1deg(SNOWC_DIR, 'snowc', YEARS, MAM_MONTHS, fill_thresh=101)
print("[3/5] Loading T2m (FM, for partial corr) ...")
t2m_fm    = load_season_1deg(TAIR_DIR,  't2m',   YEARS, FM_MONTHS)

# Convert T2m units (if in K, convert to C; if already C, leave)
# Check sample
t2m_sample_val = float(np.nanmedian(t2m_fm[0]))
if t2m_sample_val > 100:   # in Kelvin
    t2m_fm = t2m_fm - 273.15
    print(f"   T2m converted K→C (sample median was {t2m_sample_val:.1f} K)")
else:
    print(f"   T2m already in C (sample median {t2m_sample_val:.1f} C)")

# Land mask: where SWE or snowc is ever non-NaN
land_mask = np.any(np.isfinite(swe_fm), axis=0) | np.any(np.isfinite(snowc_fm), axis=0)

# Also: snowpack-relevant mask = where FM SWE climatology > 1 mm w.e. (meaningful snow)
swe_clim = np.nanmean(swe_fm, axis=0)
snow_mask = (swe_clim > 0.001) & land_mask   # > 1 mm SWE on average

print(f"   Land pixels: {land_mask.sum()}, Snow-relevant: {snow_mask.sum()}")

# ─────────────────────────────────────────────────────────────────────────────
# 2. TREND MAPS
# ─────────────────────────────────────────────────────────────────────────────
print("[4/5] Trend maps ...")
swe_slopes,   swe_sigs   = sen_mk_grid(swe_fm,   YEARS, land_mask, stride=2)
snowc_slopes, snowc_sigs = sen_mk_grid(snowc_fm, YEARS, land_mask, stride=2)

# ─────────────────────────────────────────────────────────────────────────────
# 3. REGIONAL TIME SERIES & CORRELATIONS
# ─────────────────────────────────────────────────────────────────────────────
print("[5/5] Regional correlations ...")

df_chi = pd.read_csv(CHI_CSV)
col_map = {}
for col in df_chi.columns:
    cl = col.lower().replace(' ', '').replace('-', '').replace('_', '')
    if 'mong' in cl:
        col_map["Mongolia"]    = col
    elif 'china' in cl:
        col_map["S.China"]     = col
    elif 'korea' in cl or 'japan' in cl or 'kj' in cl:
        col_map["Korea-Japan"] = col
    elif cl in ('ea_chi', 'eachi'):
        col_map["EA"]          = col

chi_series = {}
for rname, col in col_map.items():
    chi_series[rname] = df_chi[df_chi['year'].isin(YEARS)].set_index('year')[col].reindex(YEARS).values.astype(float)

reg_results = {}
for rname, (lat_s, lat_n, lon_w, lon_e) in REGIONS.items():
    swe_ts   = area_wt_mean(swe_fm,   lats_1, lons_1, (lat_s, lat_n), (lon_w, lon_e), land_mask)
    snowc_ts = area_wt_mean(snowc_fm, lats_1, lons_1, (lat_s, lat_n), (lon_w, lon_e), land_mask)
    t2m_ts   = area_wt_mean(t2m_fm,   lats_1, lons_1, (lat_s, lat_n), (lon_w, lon_e), land_mask)
    # Use snow-mask for SWE to focus on snow-bearing pixels
    swe_snow_ts = area_wt_mean(swe_fm, lats_1, lons_1, (lat_s, lat_n), (lon_w, lon_e), snow_mask)

    chi_ts = chi_series.get(rname, np.full(NY, np.nan))

    # Raw Pearson
    r_swe_raw,   p_swe_raw   = pearson_rp(swe_ts, chi_ts)
    r_snowc_raw, p_snowc_raw = pearson_rp(snowc_ts, chi_ts)

    # Detrended
    swe_dt   = detrend(swe_ts)
    snowc_dt = detrend(snowc_ts)
    chi_dt   = detrend(chi_ts)
    t2m_dt   = detrend(t2m_ts)

    r_swe_dt,   p_swe_dt   = pearson_rp(swe_dt,   chi_dt)
    r_snowc_dt, p_snowc_dt = pearson_rp(snowc_dt, chi_dt)

    # Partial correlation: r(SWE, CHI | T2m_spring)
    # → Does spring snow predict summer CHI beyond shared T2m trend?
    r_swe_partial, p_swe_partial     = partial_r(swe_dt,   chi_dt, t2m_dt)
    r_snowc_partial, p_snowc_partial = partial_r(snowc_dt, chi_dt, t2m_dt)

    # Snow-only pixels (Mongolia meaningful; KJ minimal)
    r_swe_snow_dt,  p_swe_snow_dt   = pearson_rp(detrend(swe_snow_ts), chi_dt)

    # Also test MAM snow
    swe_mam_ts  = area_wt_mean(swe_mam, lats_1, lons_1, (lat_s, lat_n), (lon_w, lon_e), land_mask)
    r_swe_mam_dt, p_swe_mam_dt = pearson_rp(detrend(swe_mam_ts), chi_dt)

    reg_results[rname] = dict(
        swe_ts=swe_ts, snowc_ts=snowc_ts, t2m_ts=t2m_ts, chi_ts=chi_ts,
        swe_dt=swe_dt, snowc_dt=snowc_dt, chi_dt=chi_dt, t2m_dt=t2m_dt,
        r_swe_raw=r_swe_raw, p_swe_raw=p_swe_raw,
        r_snowc_raw=r_snowc_raw, p_snowc_raw=p_snowc_raw,
        r_swe_dt=r_swe_dt, p_swe_dt=p_swe_dt,
        r_snowc_dt=r_snowc_dt, p_snowc_dt=p_snowc_dt,
        r_swe_partial=r_swe_partial, p_swe_partial=p_swe_partial,
        r_snowc_partial=r_snowc_partial, p_snowc_partial=p_snowc_partial,
        r_swe_mam_dt=r_swe_mam_dt, p_swe_mam_dt=p_swe_mam_dt,
    )

    def sig_str(p):
        return '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ('†' if p < 0.10 else 'n.s.')

    print(f"\n  {rname}:")
    print(f"    FM SWE  raw: r={r_swe_raw:.2f}  p={p_swe_raw:.3f}  {sig_str(p_swe_raw)}")
    print(f"    FM SWE  det: r={r_swe_dt:.2f}   p={p_swe_dt:.3f}  {sig_str(p_swe_dt)}")
    print(f"    FM SWE  partial(|T2m): r={r_swe_partial:.2f}  p={p_swe_partial:.3f}  {sig_str(p_swe_partial)}")
    print(f"    MAM SWE det: r={r_swe_mam_dt:.2f}  p={p_swe_mam_dt:.3f}  {sig_str(p_swe_mam_dt)}")
    print(f"    FM snowc det: r={r_snowc_dt:.2f}  p={p_snowc_dt:.3f}  {sig_str(p_snowc_dt)}")
    print(f"    FM snowc partial(|T2m): r={r_snowc_partial:.2f}  p={p_snowc_partial:.3f}  {sig_str(p_snowc_partial)}")


# ─────────────────────────────────────────────────────────────────────────────
# 4. FIGURE  (3 rows × 3 cols)
# ─────────────────────────────────────────────────────────────────────────────
print("\nPlotting ...")

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9,
    'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 7.5,
})

proj   = ccrs.PlateCarree()
EXTENT = [LON_MIN, LON_MAX, LAT_MIN, LAT_MAX]
fig    = plt.figure(figsize=(16, 13))

lon2d, lat2d = np.meshgrid(lons_1, lats_1)

# ── Row 1: Trend maps ────────────────────────────────────────────────────────
# (a) FM SWE trend, (b) FM snow cover trend, (c) FM SWE climatology (where snow matters)
ax_a = fig.add_subplot(3, 3, 1, projection=proj)
ax_b = fig.add_subplot(3, 3, 2, projection=proj)
ax_c = fig.add_subplot(3, 3, 3, projection=proj)

def map_panel(ax, data, cmap, vmax, title, cblabel, sig=None, letter='',
              vcenter=0, hatching=True):
    ax.set_extent(EXTENT, crs=proj)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.4)
    ax.add_feature(cfeature.BORDERS,   linewidth=0.3, linestyle=':')
    ax.add_feature(cfeature.LAND, facecolor='#f5f5f5', zorder=0)
    norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=vcenter, vmax=vmax)
    pc   = ax.pcolormesh(lon2d, lat2d, data, cmap=cmap, norm=norm,
                         transform=proj, rasterized=True)
    if sig is not None and hatching:
        ax.contourf(lon2d, lat2d,
                    ((sig < 0.05) & np.isfinite(data)).astype(float),
                    levels=[0.5, 1.5], colors='none', hatches=['///'],
                    transform=proj)
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.4,
                      xlocs=range(70,160,20), ylocs=range(20,70,10))
    gl.top_labels = False; gl.right_labels = False
    ax.set_title(f"({letter}) {title}", loc='left', fontweight='bold', fontsize=9)
    cb = plt.colorbar(pc, ax=ax, orientation='horizontal', pad=0.03, fraction=0.04, aspect=30)
    cb.set_label(cblabel, fontsize=8); cb.ax.tick_params(labelsize=7)
    return ax

# Mask SWE slope to snow-relevant areas only
swe_slope_masked = np.where(snow_mask, swe_slopes, np.nan)
swe_sig_masked   = np.where(snow_mask, swe_sigs,   np.nan)

map_panel(ax_a, swe_slope_masked, 'RdBu', 0.005,
          'FM SWE trend (snow pixels only)', 'm w.e. decade⁻¹',
          sig=swe_sig_masked, letter='a')

map_panel(ax_b, snowc_slopes, 'RdBu', 3.0,
          'FM snow cover trend', '% decade⁻¹',
          sig=snowc_sigs, letter='b')

# (c) FM SWE climatology as context
ax_c.add_feature(cfeature.COASTLINE, linewidth=0.4)
ax_c.add_feature(cfeature.BORDERS,   linewidth=0.3, linestyle=':')
ax_c.add_feature(cfeature.LAND, facecolor='#f5f5f5', zorder=0)
clim_swe = np.nanmean(swe_fm, axis=0) * 1000   # mm
pc_c = ax_c.pcolormesh(lon2d, lat2d, np.where(clim_swe > 0.5, clim_swe, np.nan),
                        cmap='Blues', vmin=0, vmax=60,
                        transform=proj, rasterized=True)
gl_c = ax_c.gridlines(draw_labels=True, linewidth=0.3, alpha=0.4,
                       xlocs=range(70,160,20), ylocs=range(20,70,10))
gl_c.top_labels = False; gl_c.right_labels = False
ax_c.set_title('(c) FM SWE climatology (1982–2025)', loc='left', fontweight='bold', fontsize=9)
cb_c = plt.colorbar(pc_c, ax=ax_c, orientation='horizontal', pad=0.03, fraction=0.04, aspect=30)
cb_c.set_label('mm w.e.', fontsize=8); cb_c.ax.tick_params(labelsize=7)
# Mark region boxes on climatology map
for rname, (lat_s, lat_n, lon_w, lon_e) in REGIONS.items():
    color = REG_COLORS[rname]
    ax_c.plot([lon_w, lon_e, lon_e, lon_w, lon_w],
              [lat_s, lat_s, lat_n, lat_n, lat_s],
              '-', color=color, lw=1.5, transform=proj)
    ax_c.text((lon_w + lon_e) / 2, lat_n + 0.5, rname[:4],
              ha='center', va='bottom', fontsize=6.5, color=color,
              transform=proj, fontweight='bold')

# ── Row 2: Detrended scatter per region ────────────────────────────────────
for kid, rname in enumerate(REGIONS):
    ax = fig.add_subplot(3, 3, 4 + kid)
    d   = reg_results[rname]
    col = REG_COLORS[rname]

    swe_dt  = d['swe_dt']
    chi_dt  = d['chi_dt']
    valid   = np.isfinite(swe_dt) & np.isfinite(chi_dt)
    yrs_v   = YEARS[valid]
    x_v     = swe_dt[valid] * 1000   # → mm
    y_v     = chi_dt[valid]

    sc = ax.scatter(x_v, y_v, c=col, s=22, alpha=0.65, zorder=3)

    # Label notable years
    top_chi = np.argsort(y_v)[-3:]
    for ki in top_chi:
        ax.annotate(str(yrs_v[ki]), (x_v[ki], y_v[ki]),
                    textcoords='offset points', xytext=(3, 2),
                    fontsize=6.5, color='#333')

    if valid.sum() >= 3:
        m, b = np.polyfit(x_v, y_v, 1)
        xx   = np.linspace(x_v.min(), x_v.max(), 50)
        ax.plot(xx, m * xx + b, '--', color=col, lw=1.5)

    r  = d['r_swe_dt']
    p  = d['p_swe_dt']
    rp = d['r_swe_partial']
    pp = d['p_swe_partial']

    def sig_str(pv):
        return '***' if pv < 0.001 else '**' if pv < 0.01 else '*' if pv < 0.05 else ('†' if pv < 0.10 else 'n.s.')

    txt = (f"r = {r:.2f} {sig_str(p)}\n"
           f"partial r (|T2m) = {rp:.2f} {sig_str(pp)}")
    ax.text(0.04, 0.97, txt, transform=ax.transAxes, fontsize=7.5,
            va='top', ha='left',
            bbox=dict(facecolor='white', alpha=0.85, edgecolor='#ccc', pad=2))

    ax.axhline(0, color='k', lw=0.4)
    ax.axvline(0, color='k', lw=0.4)
    ltr = chr(100 + kid)   # d, e, f
    ax.set_title(f"({ltr}) {rname}: FM SWE vs JA CHI",
                 loc='left', fontweight='bold', fontsize=9)
    ax.set_xlabel('FM SWE anomaly (mm, detrended)', fontsize=8)
    ax.set_ylabel('JA CHI anomaly (σ, detrended)', fontsize=8)

# ── Row 3: Summary bar chart + time series for Mongolia ──────────────────────
# (g) r bar chart across regions × metrics
ax_bar = fig.add_subplot(3, 3, 7)

reg_names = list(REGIONS.keys())
metrics   = [('FM SWE', 'r_swe_dt', 'p_swe_dt'),
             ('MAM SWE', 'r_swe_mam_dt', 'p_swe_mam_dt'),
             ('FM Snowc', 'r_snowc_dt', 'p_snowc_dt'),
             ('partial\nSWE|T2m', 'r_swe_partial', 'p_swe_partial')]
bw   = 0.18
xctr = np.arange(len(reg_names))
mcols = ['#1565C0', '#42A5F5', '#388E3C', '#F57F17']
mhatch = ['', '///', '', 'xxx']

for ki, (mlabel, rkey, pkey) in enumerate(metrics):
    r_vals = [reg_results[rn][rkey] for rn in reg_names]
    p_vals = [reg_results[rn][pkey] for rn in reg_names]
    xpos   = xctr + (ki - 1.5) * bw
    ax_bar.bar(xpos, r_vals, width=bw - 0.02, color=mcols[ki],
               alpha=0.75, hatch=mhatch[ki], label=mlabel,
               edgecolor='k', linewidth=0.35)
    for xi, (rv, pv) in zip(xpos, zip(r_vals, p_vals)):
        if np.isnan(rv):
            continue
        sig = '**' if pv < 0.01 else '*' if pv < 0.05 else ('†' if pv < 0.10 else '')
        if sig:
            yoff = rv + 0.02 if rv >= 0 else rv - 0.06
            ax_bar.text(xi, yoff, sig, ha='center', fontsize=8,
                        fontweight='bold', color=mcols[ki])

# Significance thresholds
from scipy.stats import t as tdist
for alpha_thr, ls, lbl in [(0.05, '--', 'p=0.05'), (0.10, ':', 'p=0.10')]:
    tc    = tdist.ppf(1 - alpha_thr / 2, df=NY - 2)
    r_crit = np.sqrt(tc**2 / (NY - 2 + tc**2))
    for sign in [1, -1]:
        ax_bar.axhline(sign * r_crit, color='#666', lw=0.7, ls=ls, alpha=0.8)
    ax_bar.text(len(reg_names) - 0.2, r_crit + 0.01, lbl, fontsize=6.5, color='#555')

ax_bar.set_xticks(xctr); ax_bar.set_xticklabels(reg_names, fontsize=8)
ax_bar.set_ylabel('Pearson r (detrended)', fontsize=8)
ax_bar.set_ylim(-0.55, 0.65)
ax_bar.axhline(0, color='k', lw=0.6)
ax_bar.set_title('(g) Spring snow → JA CHI: r summary', loc='left',
                 fontweight='bold', fontsize=9)
ax_bar.legend(fontsize=7, ncol=2, loc='upper left')

# (h) Mongolia: SWE and CHI time series
ax_h = fig.add_subplot(3, 3, 8)
rn   = "Mongolia"
d    = reg_results[rn]
col  = REG_COLORS[rn]

ax_h2 = ax_h.twinx()
# CHI
chi_valid = np.isfinite(d['chi_ts'])
ax_h2.fill_between(YEARS[chi_valid], d['chi_ts'][chi_valid],
                   alpha=0.12, color='gray')
ax_h2.plot(YEARS[chi_valid], d['chi_ts'][chi_valid],
           color='gray', lw=1.0, alpha=0.6, label='CHI (right)')
ax_h2.set_ylabel('JA CHI (σ)', fontsize=8, color='gray')
ax_h2.tick_params(axis='y', labelcolor='gray', labelsize=7)

# SWE
swe_mm = d['swe_ts'] * 1000
swe_valid = np.isfinite(swe_mm)
ax_h.plot(YEARS[swe_valid], swe_mm[swe_valid], color=col,
          lw=1.5, label='FM SWE (mm w.e.)')
# Rolling mean
try:
    swe_s = pd.Series(swe_mm).rolling(5, center=True, min_periods=3).mean().values
    ax_h.plot(YEARS[swe_valid], swe_s[swe_valid], color=col, lw=2.5, alpha=0.6)
except Exception:
    pass

ax_h.set_ylabel('FM SWE (mm w.e.)', fontsize=8, color=col)
ax_h.tick_params(axis='y', labelcolor=col, labelsize=7)
ax_h.set_xlabel('Year', fontsize=8)
ax_h.set_xlim(1981, 2026)

# Correlation text
r_h  = d['r_swe_dt'];  p_h  = d['p_swe_dt']
rp_h = d['r_swe_partial']; pp_h = d['p_swe_partial']
sig_h  = '***' if p_h  < 0.001 else '**' if p_h  < 0.01 else '*' if p_h  < 0.05 else ('†' if p_h  < 0.10 else 'n.s.')
sigp_h = '***' if pp_h < 0.001 else '**' if pp_h < 0.01 else '*' if pp_h < 0.05 else ('†' if pp_h < 0.10 else 'n.s.')
ax_h.text(0.02, 0.97,
          f"r={r_h:.2f} {sig_h} | partial={rp_h:.2f} {sigp_h}",
          transform=ax_h.transAxes, fontsize=7.5, va='top', ha='left',
          bbox=dict(facecolor='white', alpha=0.85, edgecolor='#ccc', pad=2))
ax_h.set_title('(h) Mongolia: FM SWE vs JA CHI', loc='left',
               fontweight='bold', fontsize=9)

handles_h = [Line2D([0],[0], color=col, lw=1.5, label='FM SWE'),
             Line2D([0],[0], color='gray', lw=1.0, label='JA CHI')]
ax_h.legend(handles=handles_h, fontsize=7, loc='lower left')

# (i) Korea-Japan time series (minimal snow, shows contrast)
ax_i = fig.add_subplot(3, 3, 9)
rn   = "Korea-Japan"
d    = reg_results[rn]
col  = REG_COLORS[rn]

ax_i2 = ax_i.twinx()
chi_valid = np.isfinite(d['chi_ts'])
ax_i2.fill_between(YEARS[chi_valid], d['chi_ts'][chi_valid],
                   alpha=0.12, color='gray')
ax_i2.plot(YEARS[chi_valid], d['chi_ts'][chi_valid],
           color='gray', lw=1.0, alpha=0.6)
ax_i2.set_ylabel('JA CHI (σ)', fontsize=8, color='gray')
ax_i2.tick_params(axis='y', labelcolor='gray', labelsize=7)

swe_mm = d['swe_ts'] * 1000
swe_valid = np.isfinite(swe_mm)
ax_i.plot(YEARS[swe_valid], swe_mm[swe_valid], color=col, lw=1.5)
ax_i.set_ylabel('FM SWE (mm w.e.)', fontsize=8, color=col)
ax_i.tick_params(axis='y', labelcolor=col, labelsize=7)
ax_i.set_xlabel('Year', fontsize=8)
ax_i.set_xlim(1981, 2026)

r_i  = d['r_swe_dt']; p_i = d['p_swe_dt']
sig_i = '***' if p_i < 0.001 else '**' if p_i < 0.01 else '*' if p_i < 0.05 else ('†' if p_i < 0.10 else 'n.s.')
ax_i.text(0.02, 0.97, f"r={r_i:.2f} {sig_i}",
          transform=ax_i.transAxes, fontsize=7.5, va='top', ha='left',
          bbox=dict(facecolor='white', alpha=0.85, edgecolor='#ccc', pad=2))
ax_i.set_title('(i) Korea-Japan: FM SWE vs JA CHI', loc='left',
               fontweight='bold', fontsize=9)

plt.suptitle(
    "Spring Snowpack (FM SWE) → Summer HFD Intensity (CHI)\n"
    "Early snowmelt / bare ground exposure as intensity precursor (ERA5-Land, 1982–2025)",
    fontsize=10, fontweight='bold', y=1.01)
plt.tight_layout(rect=[0, 0, 1, 1])
plt.savefig(OUT_FIG, dpi=200, bbox_inches='tight')
plt.savefig(OUT_PDF, dpi=150, bbox_inches='tight')
plt.close()
print(f"\nSaved: {OUT_FIG}")
print("Done.")
