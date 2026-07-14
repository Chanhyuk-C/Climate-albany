import os
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'

"""
Deep-dive: Korea-Japan Spring Green-up → JA CHI

Checks:
  1. Multi-metric sensitivity  : 6 spring ramp definitions × 3 datasets
  2. Multi-dataset consistency  : GIMMS vs GlobMap vs ERA5 LAI
  3. Physical pathway           : green-up → spring SM → summer CHI (mediation)
  4. Jackknife stability        : leave-one-out r for best metric
  5. Time series + scatter      : best pair with event labeling

Output: Fig_CHI_KJ_greenup.png / .pdf
"""

import numpy as np
import pandas as pd
import netCDF4 as nc
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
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
BASE = Path("/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought")
QUAL = BASE / "004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY"

GIMMS_FILE   = Path("/data1/backup/ChanhyukChoi/000.SPS_home/JULES/"
                    "06.flash_drought_by_Yuan_2023/02.GLEAM_4.1_FD/new_calibrate/"
                    "GIMMS_LAI4g_V1.2_19822020.nc")
GLOBMAP_DIR  = Path("/data1/backup/ChanhyukChoi/001.SPS_personal/00.OBS/"
                    "Daily_LAI/002.Globmap-8d/yearly")
ERA5_HV_DIR  = Path("/data1/ERA5/land_level/monthly_0.1/leaf_area_index_high_vegetation/dataset")
ERA5_LV_DIR  = Path("/data1/ERA5/land_level/monthly_0.1/leaf_area_index_low_vegetation/dataset")
ERA5_SM_DIR  = Path("/data1/ERA5/land_level/monthly_0.1/volumetric_soil_water_layer_1/dataset")
CHI_CSV      = QUAL / "chi_unprecedented_events.csv"
OUT_FIG      = QUAL / "Fig_CHI_KJ_greenup.png"
OUT_PDF      = QUAL / "Fig_CHI_KJ_greenup.pdf"

# Korea-Japan domain
KJ_LAT = (30, 45)
KJ_LON = (125, 145)

# All three datasets share 1982-2020
YEARS   = np.arange(1982, 2021)
NY      = len(YEARS)

COARSEN = 10   # ERA5 0.1° → 1°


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


def detrend(x):
    x = np.asarray(x, dtype=float)
    valid = np.isfinite(x)
    if valid.sum() < 3:
        return x.copy()
    trend = np.polyval(np.polyfit(YEARS[valid], x[valid], 1), YEARS)
    out = x.copy()
    out[valid] = x[valid] - trend[valid]
    return out


def rp(x, y):
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 6:
        return np.nan, np.nan
    return stats.pearsonr(x[valid], y[valid])


def partial_r(x, y, z):
    """r(x, y | z): residuals of x and y after regressing out z."""
    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if valid.sum() < 6:
        return np.nan, np.nan
    xv, yv, zv = x[valid], y[valid], z[valid]
    rx = xv - np.polyval(np.polyfit(zv, xv, 1), zv)
    ry = yv - np.polyval(np.polyfit(zv, yv, 1), zv)
    return stats.pearsonr(rx, ry)


def jackknife_r(x, y):
    """Leave-one-out r values."""
    valid = np.isfinite(x) & np.isfinite(y)
    x_v, y_v = x[valid], y[valid]
    n = len(x_v)
    r_loo = np.full(n, np.nan)
    for i in range(n):
        mask = np.ones(n, dtype=bool); mask[i] = False
        if mask.sum() >= 5:
            r_loo[i], _ = stats.pearsonr(x_v[mask], y_v[mask])
    return r_loo, YEARS[valid]


def sig_str(p):
    if np.isnan(p): return ''
    return '***' if p<.001 else '**' if p<.01 else '*' if p<.05 else ('†' if p<.10 else 'n.s.')


# ─────────────────────────────────────────────────────────────────────────────
# 1. CHI for Korea-Japan (1982-2020)
# ─────────────────────────────────────────────────────────────────────────────
df_chi = pd.read_csv(CHI_CSV)
col_kj = [c for c in df_chi.columns if 'korea' in c.lower() or 'japan' in c.lower()
          or 'kj' in c.lower()][0]
print(f"CHI column: {col_kj}")
chi_kj_raw = df_chi.set_index('year')[col_kj].reindex(YEARS).values.astype(float)
chi_kj_dt  = detrend(chi_kj_raw)

# ─────────────────────────────────────────────────────────────────────────────
# 2. SPRING LAI METRICS  ─ 6 definitions × 3 datasets
# ─────────────────────────────────────────────────────────────────────────────
# Metric definitions: (name, month_A, month_B) → LAI_B - LAI_A (ramp)
# Plus: (name, [months], None) → mean LAI over season
METRICS = [
    ("Mar-Jan",  1,  3),   # ramp Feb→Mar
    ("Apr-Jan",  1,  4),   # broader spring ramp
    ("Mar-Feb",  2,  3),   # acceleration Feb→Mar
    ("Apr-Feb",  2,  4),   # FM→Apr
    ("MAM mean", [3,4,5], None),   # absolute spring LAI
    ("FM mean",  [2,3],   None),   # early spring LAI
]

print("\n[1/4] Loading GIMMS LAI ...")
with nc.Dataset(GIMMS_FILE) as d:
    lats_g  = np.asarray(d.variables['lat'][:])
    lons_g  = np.asarray(d.variables['lon'][:])
    times_g = nc.num2date(d.variables['time'][:], d.variables['time'].units)
    tg_idx  = pd.DatetimeIndex([pd.Timestamp(t.year, t.month, t.day) for t in times_g])
    lai_g   = nc_to_np(d.variables['LAI'])
    lai_g   = np.where((lai_g >= 0) & (lai_g <= 10), lai_g, np.nan)

# Pre-compute monthly means for KJ domain
def gimms_monthly_mean(month):
    idx = np.where(tg_idx.month == month)[0]
    # shape (nyr_total, nlat, nlon) per month
    arrs = np.full((NY, lai_g.shape[1], lai_g.shape[2]), np.nan)
    for ki, yr in enumerate(YEARS):
        iy2 = np.where((tg_idx.year == yr) & (tg_idx.month == month))[0]
        if iy2.size:
            arrs[ki] = lai_g[iy2[0]]
    return arrs

gimms_mo = {mo: gimms_monthly_mean(mo) for mo in [1, 2, 3, 4, 5]}
land_g   = np.any(np.isfinite(lai_g), axis=0)

def gimms_metric(mname, a, b):
    if b is None:   # mean over season
        months = a
        arrs   = [area_wt_mean(gimms_mo[m], lats_g, lons_g, KJ_LAT, KJ_LON, land_g)
                  for m in months]
        return np.nanmean(arrs, axis=0)
    else:
        ts_a = area_wt_mean(gimms_mo[a], lats_g, lons_g, KJ_LAT, KJ_LON, land_g)
        ts_b = area_wt_mean(gimms_mo[b], lats_g, lons_g, KJ_LAT, KJ_LON, land_g)
        return ts_b - ts_a

gimms_ts = {}
for mname, a, b in METRICS:
    gimms_ts[mname] = gimms_metric(mname, a, b)

print("[2/4] Loading GlobMap LAI ...")
# GlobMap: 24 steps/year (bi-monthly), step indices:
# Jan: 0,1 | Feb: 2,3 | Mar: 4,5 | Apr: 6,7 | May: 8,9
GM_MO_IDX = {1:[0,1], 2:[2,3], 3:[4,5], 4:[6,7], 5:[8,9]}
FILL_GM   = -32767.0

with nc.Dataset(GLOBMAP_DIR / "GlobMapLAIV3.A1982.0.5deg_LAI.nc") as d:
    lats_gm  = np.asarray(d.variables['latitude'][:])
    lons_gm  = np.asarray(d.variables['longitude'][:])

iy_gm  = np.where((lats_gm >= KJ_LAT[0]) & (lats_gm <= KJ_LAT[1]))[0]
ix_gm  = np.where((lons_gm >= KJ_LON[0]) & (lons_gm <= KJ_LON[1]))[0]
lats_gm_kj = lats_gm[iy_gm]; lons_gm_kj = lons_gm[ix_gm]

# Load GlobMap for months 1-5
gm_mo = {mo: np.full((NY, len(iy_gm), len(ix_gm)), np.nan, dtype=np.float32)
         for mo in [1,2,3,4,5]}
for ki, yr in enumerate(YEARS):
    fname = GLOBMAP_DIR / f"GlobMapLAIV3.A{yr}.0.5deg_LAI.nc"
    if not fname.exists(): continue
    with nc.Dataset(fname) as d:
        raw = nc_to_np(d.variables['lai'])[:, iy_gm[0]:iy_gm[-1]+1, ix_gm[0]:ix_gm[-1]+1]
    raw = np.where(raw == FILL_GM, np.nan, raw)
    raw = np.where((raw < 0)|(raw > 10), np.nan, raw)
    for mo, step_idx in GM_MO_IDX.items():
        gm_mo[mo][ki] = np.nanmean(raw[step_idx], axis=0)

land_gm = np.any(np.isfinite(gm_mo[3]), axis=0)

def gm_area(mo):
    return area_wt_mean(gm_mo[mo], lats_gm_kj, lons_gm_kj, KJ_LAT, KJ_LON, land_gm)

gm_ts = {}
for mname, a, b in METRICS:
    if b is None:
        gm_ts[mname] = np.nanmean([gm_area(m) for m in a], axis=0)
    else:
        gm_ts[mname] = gm_area(b) - gm_area(a)

print("[3/4] Loading ERA5 LAI ...")
# ERA5 LAI: 0.1°, need COARSEN=10
with nc.Dataset(ERA5_LV_DIR / "ERA5m-land_198201.nc") as d:
    lats_e5 = np.asarray(d.variables['latitude'][:])
    lons_e5 = np.asarray(d.variables['longitude'][:])

iy_e5 = np.where((lats_e5 >= KJ_LAT[0]) & (lats_e5 <= KJ_LAT[1]))[0]
ix_e5 = np.where((lons_e5 >= KJ_LON[0]) & (lons_e5 <= KJ_LON[1]))[0]
nly_e5 = len(iy_e5) // COARSEN
nlx_e5 = len(ix_e5) // COARSEN
lats_e5_kj = lats_e5[iy_e5][::COARSEN][:nly_e5]
lons_e5_kj = lons_e5[ix_e5][::COARSEN][:nlx_e5]

def load_e5_lai_month(yr, mo):
    hv_f = ERA5_HV_DIR / f"ERA5m-land_{yr:04d}{mo:02d}.nc"
    lv_f = ERA5_LV_DIR / f"ERA5m-land_{yr:04d}{mo:02d}.nc"
    if not hv_f.exists() or not lv_f.exists():
        return None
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
    return np.nanmean(blk, axis=(1, 3))

e5_mo = {mo: np.full((NY, nly_e5, nlx_e5), np.nan, dtype=np.float32)
         for mo in [1, 2, 3, 4, 5]}
for ki, yr in enumerate(YEARS):
    for mo in [1, 2, 3, 4, 5]:
        arr = load_e5_lai_month(yr, mo)
        if arr is not None:
            e5_mo[mo][ki] = arr

land_e5 = np.any(np.isfinite(e5_mo[3]), axis=0)

def e5_area(mo):
    return area_wt_mean(e5_mo[mo], lats_e5_kj, lons_e5_kj, KJ_LAT, KJ_LON, land_e5)

e5_ts = {}
for mname, a, b in METRICS:
    if b is None:
        e5_ts[mname] = np.nanmean([e5_area(m) for m in a], axis=0)
    else:
        e5_ts[mname] = e5_area(b) - e5_area(a)

# ─────────────────────────────────────────────────────────────────────────────
# 3. SPRING SM (KJ domain, MAM, ERA5-land monthly 0.1°)
# ─────────────────────────────────────────────────────────────────────────────
print("[4/4] Loading spring SM (KJ, MAM) ...")

iy_sm = np.where((lats_e5 >= KJ_LAT[0]) & (lats_e5 <= KJ_LAT[1]))[0]
ix_sm = np.where((lons_e5 >= KJ_LON[0]) & (lons_e5 <= KJ_LON[1]))[0]
nly_sm = len(iy_sm) // COARSEN
nlx_sm = len(ix_sm) // COARSEN
lats_sm = lats_e5[iy_sm][::COARSEN][:nly_sm]
lons_sm = lons_e5[ix_sm][::COARSEN][:nlx_sm]

sm_mam = np.full((NY, nly_sm, nlx_sm), np.nan, dtype=np.float32)
for ki, yr in enumerate(YEARS):
    vals = []
    for mo in [3, 4, 5]:
        fname = ERA5_SM_DIR / f"ERA5m-land_{yr:04d}{mo:02d}.nc"
        if not fname.exists(): continue
        with nc.Dataset(fname) as d:
            raw = nc_to_np(d.variables['swvl1'])[0,
                          iy_sm[0]:iy_sm[-1]+1, ix_sm[0]:ix_sm[-1]+1]
        raw = np.where((raw < 0) | (raw > 1), np.nan, raw)
        ty = (raw.shape[0] // COARSEN) * COARSEN
        tx = (raw.shape[1] // COARSEN) * COARSEN
        blk = raw[:ty, :tx].reshape(nly_sm, COARSEN, nlx_sm, COARSEN)
        vals.append(np.nanmean(blk, axis=(1, 3)))
    if vals:
        sm_mam[ki] = np.nanmean(vals, axis=0)

land_sm = np.any(np.isfinite(sm_mam), axis=0)
sm_ts   = area_wt_mean(sm_mam, lats_sm, lons_sm, KJ_LAT, KJ_LON, land_sm)
sm_dt   = detrend(sm_ts)

# ─────────────────────────────────────────────────────────────────────────────
# 4. CORRELATION MATRIX  (6 metrics × 3 datasets)
# ─────────────────────────────────────────────────────────────────────────────
print("\n=== Correlation Matrix: LAI metric vs KJ CHI (detrended) ===")
mnames  = [m[0] for m in METRICS]
ds_dict = {"GIMMS": gimms_ts, "GlobMap": gm_ts, "ERA5": e5_ts}

mat_r = np.full((len(mnames), 3), np.nan)
mat_p = np.full((len(mnames), 3), np.nan)
mat_r_raw = np.full((len(mnames), 3), np.nan)

for mi, mname in enumerate(mnames):
    for di, (dsname, ts_d) in enumerate(ds_dict.items()):
        ts_raw = ts_d.get(mname, np.full(NY, np.nan))
        ts_dt  = detrend(ts_raw)
        r, p   = rp(ts_dt, chi_kj_dt)
        r_raw, _ = rp(ts_raw, chi_kj_raw)
        mat_r[mi, di]     = r
        mat_p[mi, di]     = p
        mat_r_raw[mi, di] = r_raw
        ss = sig_str(p)
        print(f"  {mname:10s} {dsname:8s}: r_det={r:.3f} ({ss}), r_raw={r_raw:.3f}")

# ─────────────────────────────────────────────────────────────────────────────
# 5. PHYSICAL PATHWAY (using best GIMMS metric = Mar-Jan)
# ─────────────────────────────────────────────────────────────────────────────
print("\n=== Physical Pathway ===")
best_ts = detrend(gimms_ts["Mar-Jan"])   # GIMMS Mar-Jan ramp, detrended
best_ts_raw = gimms_ts["Mar-Jan"]

# a) Green-up → spring SM
r_gu_sm,  p_gu_sm  = rp(best_ts, sm_dt)
# b) Spring SM → CHI
r_sm_chi, p_sm_chi = rp(sm_dt, chi_kj_dt)
# c) Green-up → CHI (direct)
r_gu_chi, p_gu_chi = rp(best_ts, chi_kj_dt)
# d) Partial r(green-up, CHI | spring SM)  → is SM the mediator?
r_gu_chi_partial, p_gu_chi_partial = partial_r(best_ts, chi_kj_dt, sm_dt)
# e) Partial r(spring SM, CHI | green-up)
r_sm_chi_partial, p_sm_chi_partial = partial_r(sm_dt, chi_kj_dt, best_ts)

print(f"  Green-up → Spring SM    : r={r_gu_sm:.3f}  {sig_str(p_gu_sm)}")
print(f"  Spring SM → CHI         : r={r_sm_chi:.3f}  {sig_str(p_sm_chi)}")
print(f"  Green-up → CHI (direct) : r={r_gu_chi:.3f}  {sig_str(p_gu_chi)}")
print(f"  Partial r(GU,CHI|SM)    : r={r_gu_chi_partial:.3f}  {sig_str(p_gu_chi_partial)}")
print(f"  Partial r(SM,CHI|GU)    : r={r_sm_chi_partial:.3f}  {sig_str(p_sm_chi_partial)}")

# Also test other GIMMS green-up metrics
print("\n=== All metrics vs SM ===")
for mname in mnames:
    ts_dt2 = detrend(gimms_ts[mname])
    r2, p2 = rp(ts_dt2, sm_dt)
    print(f"  GIMMS {mname:10s} → SM: r={r2:.3f} {sig_str(p2)}")

# ─────────────────────────────────────────────────────────────────────────────
# 6. JACKKNIFE  (best metric: GIMMS Mar-Jan)
# ─────────────────────────────────────────────────────────────────────────────
print("\n=== Jackknife (GIMMS Mar-Jan → KJ CHI, detrended) ===")
jk_r, jk_yrs = jackknife_r(best_ts, chi_kj_dt)
print(f"  Full r={r_gu_chi:.3f}, JK range: [{np.nanmin(jk_r):.3f}, {np.nanmax(jk_r):.3f}]")
print(f"  JK r<0.10: {(jk_r < 0.10).sum()} years  (sign change if<0: {(jk_r<0).sum()})")

# For each dataset, jackknife on best metric
jk_results = {}
for dsname, ts_d in ds_dict.items():
    ts_dt3 = detrend(ts_d["Mar-Jan"])
    jk_r3, jk_yrs3 = jackknife_r(ts_dt3, chi_kj_dt)
    r3, p3 = rp(ts_dt3, chi_kj_dt)
    jk_results[dsname] = (r3, p3, jk_r3, jk_yrs3)
    print(f"  {dsname}: r={r3:.3f} {sig_str(p3)}, JK [{np.nanmin(jk_r3):.2f}, {np.nanmax(jk_r3):.2f}]")

# ─────────────────────────────────────────────────────────────────────────────
# 7. FIGURE
# ─────────────────────────────────────────────────────────────────────────────
print("\nPlotting ...")

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 9,
    'axes.labelsize': 9, 'axes.titlesize': 9,
    'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'legend.fontsize': 7.5,
})

fig = plt.figure(figsize=(17, 12))
gs  = gridspec.GridSpec(3, 4, figure=fig, hspace=0.42, wspace=0.38)

DS_COLORS = {"GIMMS": "#1565C0", "GlobMap": "#388E3C", "ERA5": "#C62828"}

# ── (a) Correlation heatmap: metric × dataset ────────────────────────────────
ax_heat = fig.add_subplot(gs[0, :2])
norm_h  = plt.Normalize(vmin=-0.55, vmax=0.55)
cmap_h  = plt.cm.RdBu_r

im = ax_heat.imshow(mat_r, cmap=cmap_h, norm=norm_h, aspect='auto')
for mi in range(len(mnames)):
    for di in range(3):
        r  = mat_r[mi, di]
        p  = mat_p[mi, di]
        if np.isnan(r): continue
        ss = sig_str(p)
        clr = 'white' if abs(r) > 0.3 else 'black'
        wt  = 'bold'  if p < 0.10   else 'normal'
        ax_heat.text(di, mi, f"{r:.2f}{ss}", ha='center', va='center',
                     fontsize=8, color=clr, fontweight=wt)

ax_heat.set_xticks(range(3))
ax_heat.set_xticklabels(list(ds_dict.keys()), fontsize=9)
ax_heat.set_yticks(range(len(mnames)))
ax_heat.set_yticklabels(mnames, fontsize=8.5)
ax_heat.set_title("(a) Detrended r: Spring LAI metric → KJ CHI\n"
                  "(† p<0.10  * p<0.05  ** p<0.01)",
                  loc='left', fontweight='bold', fontsize=9)
plt.colorbar(im, ax=ax_heat, fraction=0.04, pad=0.03,
             label='Pearson r')

# Also show raw r as secondary annotation
ax_heat.set_xlabel("Dataset  (detrended r, raw r in parentheses)", fontsize=8)
for mi in range(len(mnames)):
    for di in range(3):
        r_raw = mat_r_raw[mi, di]
        if np.isnan(r_raw): continue
        ax_heat.text(di, mi + 0.3, f"({r_raw:.2f})", ha='center', va='center',
                     fontsize=6.5, color='gray')

# ── (b) Physical pathway diagram ─────────────────────────────────────────────
ax_path = fig.add_subplot(gs[0, 2:])
ax_path.set_xlim(0, 10)
ax_path.set_ylim(0, 5)
ax_path.set_axis_off()
ax_path.set_title("(b) Physical pathway: KJ green-up → CHI",
                  loc='left', fontweight='bold', fontsize=9)

# Boxes
boxes = [
    (1.5, 3.2, "Spring\nGreen-up\n(GIMMS MAR-JAN LAI)", "#BBDEFB"),
    (5.0, 4.0, "Spring\nSM (MAM)", "#C8E6C9"),
    (5.0, 2.2, "Spring\nT2m (FM)", "#FFE0B2"),
    (8.5, 3.2, "JA\nCHI", "#FFCDD2"),
]
for bx, by, btext, bcolor in boxes:
    rect = plt.Rectangle((bx - 1.1, by - 0.55), 2.2, 1.1,
                          facecolor=bcolor, edgecolor='k', linewidth=1.2, zorder=3)
    ax_path.add_patch(rect)
    ax_path.text(bx, by, btext, ha='center', va='center', fontsize=8,
                 fontweight='bold', zorder=4)

# Arrows with r values
def arrow(ax, x0, y0, x1, y1, r, p, color='k', dy_txt=0.18):
    ax.annotate('', xy=(x1-1.1, y1), xytext=(x0+1.1, y0),
                arrowprops=dict(arrowstyle='->', color=color, lw=1.5))
    mx, my = (x0+x1)/2, (y0+y1)/2
    ss = sig_str(p)
    wt = 'bold' if p < 0.10 else 'normal'
    ax.text(mx, my + dy_txt, f"r={r:.2f}{ss}", ha='center', va='bottom',
            fontsize=8, color=color, fontweight=wt,
            bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', pad=1))

# GU → SM
arrow(ax_path, 1.5, 3.2, 5.0, 4.0, r_gu_sm, p_gu_sm, '#1565C0')
# SM → CHI
arrow(ax_path, 5.0, 4.0, 8.5, 3.2, r_sm_chi, p_sm_chi, '#388E3C')
# GU → CHI (direct, dashed)
ax_path.annotate('', xy=(7.4, 3.2), xytext=(2.6, 3.2),
                 arrowprops=dict(arrowstyle='->', color='gray', lw=1.5, linestyle='dashed'))
ss_gu = sig_str(p_gu_chi)
ax_path.text(5.0, 2.8, f"direct: r={r_gu_chi:.2f}{ss_gu}\npartial|SM: r={r_gu_chi_partial:.2f}{sig_str(p_gu_chi_partial)}",
             ha='center', va='top', fontsize=7.5, color='gray',
             bbox=dict(facecolor='white', alpha=0.85, edgecolor='#ccc', pad=2))
# SM partial
ax_path.text(5.0, 1.5,
             f"Partial r(SM,CHI|GU)={r_sm_chi_partial:.2f}{sig_str(p_sm_chi_partial)}",
             ha='center', va='center', fontsize=7.5, color='#388E3C',
             bbox=dict(facecolor='white', alpha=0.85, edgecolor='#ccc', pad=2))

# ── (c) Jackknife plot ───────────────────────────────────────────────────────
ax_jk = fig.add_subplot(gs[1, :2])
for di, (dsname, (r_full, p_full, jk_r3, jk_yrs3)) in enumerate(jk_results.items()):
    col = DS_COLORS[dsname]
    ax_jk.scatter(jk_yrs3, jk_r3, color=col, s=25, alpha=0.7,
                  label=f"{dsname} LOO (full r={r_full:.2f}{sig_str(p_full)})")
    ax_jk.axhline(r_full, color=col, lw=1.2, ls='--', alpha=0.7)

ax_jk.axhline(0, color='k', lw=0.7)
# Significance threshold (n=38, df=36)
from scipy.stats import t as tdist
r_crit_05 = np.sqrt(tdist.ppf(0.975, NY-2)**2 / (NY-2+tdist.ppf(0.975, NY-2)**2))
r_crit_10 = np.sqrt(tdist.ppf(0.95,  NY-2)**2 / (NY-2+tdist.ppf(0.95, NY-2)**2))
ax_jk.axhline( r_crit_05, color='#333', lw=0.8, ls=':', alpha=0.8)
ax_jk.axhline(-r_crit_05, color='#333', lw=0.8, ls=':', alpha=0.8)
ax_jk.text(1984, r_crit_05+0.01, 'p=0.05', fontsize=7, color='#333')
ax_jk.set_ylabel('Leave-one-out r', fontsize=8)
ax_jk.set_xlabel('Excluded year', fontsize=8)
ax_jk.set_title("(c) Jackknife (LOO) r: Mar-Jan LAI ramp → KJ CHI",
                loc='left', fontweight='bold', fontsize=9)
ax_jk.legend(fontsize=7.5, loc='lower left')
ax_jk.set_xlim(1981, 2021)

# ── (d) Time series: GIMMS Mar-Jan ramp vs KJ CHI ───────────────────────────
ax_ts = fig.add_subplot(gs[1, 2:])
ax_ts2 = ax_ts.twinx()
col_g = DS_COLORS["GIMMS"]
valid_mask = np.isfinite(best_ts_raw) & np.isfinite(chi_kj_raw)

ax_ts2.fill_between(YEARS[valid_mask], chi_kj_raw[valid_mask], alpha=0.12, color='gray')
ax_ts2.plot(YEARS[valid_mask], chi_kj_raw[valid_mask], color='gray', lw=1.0, alpha=0.5)
ax_ts2.set_ylabel('JA CHI (σ)', fontsize=8, color='gray')
ax_ts2.tick_params(axis='y', labelcolor='gray', labelsize=7)

ax_ts.plot(YEARS[valid_mask], best_ts_raw[valid_mask], color=col_g, lw=1.5, label='GIMMS Mar-Jan')
ax_ts.set_ylabel('KJ Mar-Jan LAI ramp (m²/m²)', fontsize=8, color=col_g)
ax_ts.tick_params(axis='y', labelcolor=col_g, labelsize=7)
ax_ts.set_xlabel('Year', fontsize=8)
ax_ts.set_xlim(1981, 2021)
ax_ts.axhline(np.nanmean(best_ts_raw), color=col_g, lw=0.8, ls='--', alpha=0.5)
ax_ts.set_title(f"(d) GIMMS Mar-Jan LAI ramp vs KJ CHI  r={r_gu_chi:.2f}{sig_str(p_gu_chi)}",
                loc='left', fontweight='bold', fontsize=9)

# Annotate notable years
for yr in [1994, 2018, 2022]:
    idx = np.where(YEARS == yr)[0]
    if idx.size and valid_mask[idx[0]]:
        ax_ts.annotate(str(yr), (yr, best_ts_raw[idx[0]]),
                       textcoords='offset points', xytext=(2, 4),
                       fontsize=7, color='k')

# ── (e-f) Scatter plots: detrended (best 2 datasets) ────────────────────────
for plot_idx, (dsname, ts_d) in enumerate(list(ds_dict.items())[:2]):
    ax_sc = fig.add_subplot(gs[2, plot_idx * 2: plot_idx * 2 + 2])
    col   = DS_COLORS[dsname]
    ts_dt3 = detrend(ts_d["Mar-Jan"])
    valid3 = np.isfinite(ts_dt3) & np.isfinite(chi_kj_dt)
    r3, p3 = rp(ts_dt3, chi_kj_dt)
    ss3    = sig_str(p3)

    sc = ax_sc.scatter(ts_dt3[valid3], chi_kj_dt[valid3], c=YEARS[valid3],
                       cmap='RdYlBu_r', s=30, alpha=0.75, zorder=3)
    plt.colorbar(sc, ax=ax_sc, label='Year', fraction=0.03)

    # Label notable years
    for yr in [1994, 2015, 2018, 2022, 2023]:
        idx2 = np.where(YEARS == yr)[0]
        if idx2.size and valid3[idx2[0]]:
            ax_sc.annotate(str(yr), (ts_dt3[idx2[0]], chi_kj_dt[idx2[0]]),
                           textcoords='offset points', xytext=(3, 2),
                           fontsize=7, color='k', fontweight='bold')

    if valid3.sum() >= 3:
        m3, b3 = np.polyfit(ts_dt3[valid3], chi_kj_dt[valid3], 1)
        xx3    = np.linspace(ts_dt3[valid3].min(), ts_dt3[valid3].max(), 50)
        ax_sc.plot(xx3, m3 * xx3 + b3, '--', color=col, lw=1.5)

    ax_sc.axhline(0, color='k', lw=0.4)
    ax_sc.axvline(0, color='k', lw=0.4)
    ltr = chr(101 + plot_idx)
    ax_sc.set_title(f"({ltr}) {dsname} Mar-Jan LAI ramp vs KJ CHI (detrended)\n"
                    f"r={r3:.2f} {ss3}  partial|SM={r_gu_chi_partial:.2f}{sig_str(p_gu_chi_partial)}",
                    loc='left', fontweight='bold', fontsize=8.5)
    ax_sc.set_xlabel(f'{dsname} Mar-Jan LAI ramp anomaly (m²/m², detrended)', fontsize=8)
    ax_sc.set_ylabel('KJ JA CHI anomaly (σ, detrended)', fontsize=8)

plt.suptitle("Korea-Japan Spring Green-up → Summer CHI: Deep-Dive Verification\n"
             "(GIMMS × GlobMap × ERA5 | 6 metrics | pathway analysis | jackknife | 1982–2020)",
             fontsize=10, fontweight='bold', y=1.01)

plt.savefig(OUT_FIG, dpi=200, bbox_inches='tight')
plt.savefig(OUT_PDF, dpi=150, bbox_inches='tight')
plt.close()
print(f"\nSaved: {OUT_FIG}")
print("Done.")
