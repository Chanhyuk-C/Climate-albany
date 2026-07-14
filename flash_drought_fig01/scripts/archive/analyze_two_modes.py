#!/usr/bin/env python3
"""Definitive analysis: EOF2 = Blocking mode + Wave Train mode.
Comprehensive evidence for two independent pathways.
"""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
                "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap")

import numpy as np, pandas as pd, xarray as xr
from scipy import stats, signal
from scipy.ndimage import gaussian_filter
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle
from fig_style_refined import apply_style, CMAP_DIV, PROJ, despine

apply_style()
plt.rcParams.update({"font.size": 11})
G = 9.80665
Y0, Y1 = 1982, 2023
BASE = "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
DAILY = "/data1/ERA5/pressure_level/daily_1.0/000.priors"
ZF = BASE + "/004.Teleconnection/data/ERA5-z500_pentad_19802025.nc"
OUT = BASE + "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY"
years = np.arange(Y0, Y1 + 1)
SAH_TH, WNP_TH = 12520, 5880
a_earth = 6.371e6


def roll(da, lon_range, lat_range):
    return (da.assign_coords(longitude=((da.longitude + 180) % 360) - 180)
            .sortby("longitude")
            .sel(longitude=slice(lon_range[0], lon_range[1]),
                 latitude=slice(lat_range[1], lat_range[0]))
            .sortby("latitude"))


def von_edge(z2, z5, latv, lonv):
    lm = (lonv >= 115) & (lonv <= 145)
    rows = ((z2[:, lm] >= SAH_TH) & (z5[:, lm] >= WNP_TH)).any(axis=1)
    idx = np.where(rows)[0]
    return np.nan if len(idx) == 0 else float(latv[idx[-1]])


def ttest_comp(data, cond):
    sub = data[cond]
    n = sub.shape[0]
    return sub.mean(0) / (sub.std(0, ddof=1) / np.sqrt(n))


# ============================================================
# 1. EOF2 pattern (East Asia)
# ============================================================
print("1. EOF2 pattern...", flush=True)
ds = xr.open_dataset(ZF)
z = (ds.z.sel(time=slice(str(Y0), str(Y1)),
              lat=slice(15, 60), lon=slice(90, 150)) / G).load()
ds.close()
tt = pd.to_datetime(z.time.values)
ja = (tt.month >= 7) & (tt.month <= 8)
ann = z.isel(time=ja).groupby("time.year").mean("time")
x = signal.detrend(ann.values - ann.values.mean(0), axis=0)
nt, ny, nx = x.shape
w = np.sqrt(np.cos(np.deg2rad(ann.lat.values)))[:, None]
flat = x.reshape(nt, -1)
wflat = np.broadcast_to(w, (ny, nx)).ravel()
Cov = (flat * wflat) @ (flat * wflat).T
ev, U = np.linalg.eigh(Cov)
ii = np.argsort(ev)[::-1]
pc = U[:, ii[1]] * np.sqrt(ev[ii[1]])
pc = (pc - pc.mean()) / pc.std(ddof=1)
pat_ea = (pc @ flat / (pc @ pc)).reshape(ny, nx)
la_ea, lo_ea = ann.lat.values, ann.lon.values
if np.nanmean(pat_ea[np.ix_((la_ea >= 30) & (la_ea <= 42),
                              (lo_ea >= 120) & (lo_ea <= 145))]) < 0:
    pat_ea = -pat_ea

# ============================================================
# 2. Load daily wide-domain Z500 + Z200 for all JA years
# ============================================================
print("2. Loading daily data...", flush=True)

# Build DOY climatology for EOF domain
doy_z5_ea = {}
for y in years:
    d = xr.open_dataset(f"{DAILY}/ERA5davg_{y}.nc")
    z5e = roll(d.z.sel(level=500, time=slice(f"{y}-07-01", f"{y}-08-31")) / G,
               (90, 150), (15, 60)).load()
    d.close()
    for k, dt in enumerate(pd.to_datetime(z5e.time.values)):
        key = dt.strftime("%m-%d")
        if key not in doy_z5_ea:
            doy_z5_ea[key] = []
        doy_z5_ea[key].append(z5e.isel(time=k).values)

clim_ea = {k: np.mean(v, axis=0) for k, v in doy_z5_ea.items()}
trend_ea = {}
for key, vals in doy_z5_ea.items():
    arr = np.array(vals)
    yrs_arr = np.array(years[:len(arr)], dtype=float)
    ym = yrs_arr.mean()
    y0 = yrs_arr - ym
    slope = np.tensordot(y0, arr - arr.mean(0), axes=(0, 0)) / np.sum(y0**2)
    trend_ea[key] = (arr.mean(0), slope, ym)

# Load wide-domain fields
doy_z5w = {}; doy_z2w = {}
all_z5w = []; all_z2w = []
all_eof2 = []; all_von = []
all_year_tag = []; all_doy_tag = []

for y in years:
    print(f"   {y}...", end="\r", flush=True)
    d = xr.open_dataset(f"{DAILY}/ERA5davg_{y}.nc")
    z5w = roll(d.z.sel(level=500, time=slice(f"{y}-07-01", f"{y}-08-31")) / G,
               (-60, 180), (10, 80)).load()
    z2w = roll(d.z.sel(level=200, time=slice(f"{y}-07-01", f"{y}-08-31")) / G,
               (-60, 180), (10, 80)).load()
    z5e = roll(d.z.sel(level=500, time=slice(f"{y}-07-01", f"{y}-08-31")) / G,
               (90, 150), (15, 60)).load()
    z5bnd = roll(d.z.sel(level=500, time=slice(f"{y}-07-01", f"{y}-08-31")) / G,
                 (90, 160), (15, 60)).load()
    z2bnd = roll(d.z.sel(level=200, time=slice(f"{y}-07-01", f"{y}-08-31")) / G,
                 (90, 160), (15, 60)).load()
    d.close()

    latv_b = z5bnd.latitude.values
    lonv_b = z5bnd.longitude.values
    dates_y = pd.to_datetime(z5w.time.values)

    for k, dt in enumerate(dates_y):
        key = dt.strftime("%m-%d")
        z5w_v = z5w.isel(time=k).values.astype(np.float64)
        z2w_v = z2w.isel(time=k).values.astype(np.float64)

        if key not in doy_z5w: doy_z5w[key] = []
        doy_z5w[key].append(z5w_v)
        if key not in doy_z2w: doy_z2w[key] = []
        doy_z2w[key].append(z2w_v)

        all_z5w.append(z5w_v)
        all_z2w.append(z2w_v)

        # EOF2 projection
        z5e_v = z5e.isel(time=k).values
        if key in trend_ea:
            c, s, ym = trend_ea[key]
            expected = c + s * (y - ym)
        else:
            expected = clim_ea[key]
        proj = np.nansum((z5e_v - expected) * pat_ea) / np.nansum(pat_ea**2)
        all_eof2.append(proj)

        # VON
        von = von_edge(z2bnd.isel(time=k).values, z5bnd.isel(time=k).values,
                       latv_b, lonv_b)
        all_von.append(von)
        all_year_tag.append(y)
        all_doy_tag.append(key)

print("   Done.                    ")

latw = z5w.latitude.values
lonw = z5w.longitude.values
ndays = len(all_eof2)

all_z5w = np.array(all_z5w)
all_z2w = np.array(all_z2w)
all_eof2 = np.array(all_eof2)
all_von = np.array(all_von)
all_year_tag = np.array(all_year_tag)
all_doy_tag = np.array(all_doy_tag)

# DOY climatology
doy_z5w_clim = {k: np.mean(v, axis=0) for k, v in doy_z5w.items()}
doy_z2w_clim = {k: np.mean(v, axis=0) for k, v in doy_z2w.items()}

# Anomalies
print("3. Computing anomalies...", flush=True)
all_z5w_anom = np.zeros_like(all_z5w)
all_z2w_anom = np.zeros_like(all_z2w)
for i in range(ndays):
    all_z5w_anom[i] = all_z5w[i] - doy_z5w_clim[all_doy_tag[i]]
    all_z2w_anom[i] = all_z2w[i] - doy_z2w_clim[all_doy_tag[i]]

# Standardize EOF2
eof2_z = (all_eof2 - all_eof2.mean()) / all_eof2.std(ddof=1)

# ============================================================
# 3. Categories
# ============================================================
valid = np.isfinite(all_von) & np.isfinite(eof2_z)
von_median = np.nanmedian(all_von[valid])
thresh_eof2 = 0.5

cond_A = valid & (eof2_z >= thresh_eof2) & (all_von >= von_median)  # blocking
cond_B = valid & (eof2_z >= thresh_eof2) & (all_von < von_median)   # wave train

print(f"A (blocking): N={cond_A.sum()}")
print(f"B (wave train): N={cond_B.sum()}")

# Composites
comp_A_z5 = all_z5w_anom[cond_A].mean(0)
comp_B_z5 = all_z5w_anom[cond_B].mean(0)
comp_A_z2 = all_z2w_anom[cond_A].mean(0)
comp_B_z2 = all_z2w_anom[cond_B].mean(0)
diff_z5 = comp_B_z5 - comp_A_z5

# ============================================================
# 4. Wave Activity Flux (Takaya & Nakamura 2001)
# ============================================================
print("4. Computing WAF...", flush=True)

# Climatological wind from Z500 gradient (geostrophic approx)
z5_clim = np.mean(all_z5w, axis=0)  # JA mean absolute Z500
lat_rad = np.deg2rad(latw)
dlon = np.deg2rad(np.diff(lonw).mean())
dlat = np.deg2rad(np.diff(latw).mean())
f = 2 * 7.292e-5 * np.sin(lat_rad)[:, None]
f = np.where(np.abs(f) < 1e-6, 1e-6, f)
coslat = np.cos(lat_rad)[:, None]

# Geostrophic wind from clim Z500 (u = -g/f * dz/dy, v = g/f * dz/dx / coslat)
dz_dy = np.gradient(z5_clim * G, dlat * a_earth, axis=0)
dz_dx = np.gradient(z5_clim * G, axis=1) / (a_earth * coslat * dlon)
u_clim = -dz_dy / f
v_clim = dz_dx / f
U_mag = np.sqrt(u_clim**2 + v_clim**2)
U_mag = np.where(U_mag < 1, 1, U_mag)


def compute_waf(psi_anom):
    """Takaya-Nakamura WAF at 500 hPa."""
    p = 500 / 1000  # pressure scaling
    psi_x = np.gradient(psi_anom, axis=1) / (a_earth * coslat * dlon)
    psi_y = np.gradient(psi_anom, axis=0) / (a_earth * dlat)
    psi_xx = np.gradient(psi_x, axis=1) / (a_earth * coslat * dlon)
    psi_yy = np.gradient(psi_y, axis=0) / (a_earth * dlat)
    psi_xy = np.gradient(psi_x, axis=0) / (a_earth * dlat)

    Fx = (p / (2 * U_mag)) * (u_clim * (psi_x**2 - psi_anom * psi_xx) +
                                v_clim * (psi_x * psi_y - psi_anom * psi_xy))
    Fy = (p / (2 * U_mag)) * (u_clim * (psi_x * psi_y - psi_anom * psi_xy) +
                                v_clim * (psi_y**2 - psi_anom * psi_yy))
    return Fx, Fy


# Convert Z500 anomaly to streamfunction anomaly: psi = g*z/f
psi_A = comp_A_z5 * G / f
psi_B = comp_B_z5 * G / f
waf_Ax, waf_Ay = compute_waf(psi_A)
waf_Bx, waf_By = compute_waf(psi_B)

# Smooth WAF for plotting
sig_waf = 3
waf_Ax = gaussian_filter(waf_Ax, sig_waf)
waf_Ay = gaussian_filter(waf_Ay, sig_waf)
waf_Bx = gaussian_filter(waf_Bx, sig_waf)
waf_By = gaussian_filter(waf_By, sig_waf)

# ============================================================
# 5. Define Wave Train Index (WTI) from B-A upstream pattern
# ============================================================
print("5. Defining indices...", flush=True)

# WTI: use the trough-ridge dipole from B-A difference
# Trough region: 50-70N, 0-30E (negative in B)
# Ridge region: 45-65N, 130-160E (positive in B)
# WTI = ridge - trough (positive = wave train active)

lat_t = (latw >= 50) & (latw <= 70)
lon_t = (lonw >= 0) & (lonw <= 30)
lat_r = (latw >= 45) & (latw <= 65)
lon_r = (lonw >= 130) & (lonw <= 160)

wti = np.array([
    np.nanmean(all_z5w_anom[i][np.ix_(lat_r, lon_r)]) -
    np.nanmean(all_z5w_anom[i][np.ix_(lat_t, lon_t)])
    for i in range(ndays)
])
wti_z = (wti - wti.mean()) / wti.std(ddof=1)

# Blocking Index (BI): meridional gradient reversal over East Asia
# BI = Z500(30-42N, 115-145E) - Z500(50-62N, 115-145E)
# Positive = subtropical high extends north (blocking-like)
lat_s = (latw >= 30) & (latw <= 42)
lat_n = (latw >= 50) & (latw <= 62)
lon_ea = (lonw >= 115) & (lonw <= 145)

bi = np.array([
    np.nanmean(all_z5w_anom[i][np.ix_(lat_s, lon_ea)]) -
    np.nanmean(all_z5w_anom[i][np.ix_(lat_n, lon_ea)])
    for i in range(ndays)
])
bi_z = (bi - bi.mean()) / bi.std(ddof=1)

# Statistics
print(f"\n=== Index statistics by category ===")
for name, idx in [("WTI", wti_z), ("BI", bi_z)]:
    ma, mb = idx[cond_A].mean(), idx[cond_B].mean()
    t, p = stats.ttest_ind(idx[cond_B], idx[cond_A])
    print(f"{name}: A={ma:+.2f}, B={mb:+.2f}, diff={mb-ma:+.2f}, t={t:.2f}, p={p:.1e}")

# Correlations
r_eof2_wti = stats.pearsonr(eof2_z[valid], wti_z[valid])
r_eof2_bi = stats.pearsonr(eof2_z[valid], bi_z[valid])
r_wti_bi = stats.pearsonr(wti_z[valid], bi_z[valid])
r_von_bi = stats.pearsonr(all_von[valid], bi_z[valid])
r_von_wti = stats.pearsonr(all_von[valid], wti_z[valid])
print(f"\nr(EOF2, WTI) = {r_eof2_wti[0]:.3f} (p={r_eof2_wti[1]:.1e})")
print(f"r(EOF2, BI)  = {r_eof2_bi[0]:.3f} (p={r_eof2_bi[1]:.1e})")
print(f"r(WTI, BI)   = {r_wti_bi[0]:.3f} (p={r_wti_bi[1]:.1e})")
print(f"r(VON, BI)   = {r_von_bi[0]:.3f} (p={r_von_bi[1]:.1e})")
print(f"r(VON, WTI)  = {r_von_wti[0]:.3f} (p={r_von_wti[1]:.1e})")

# Multiple regression: EOF2 = a*BI + b*WTI + c
from numpy.linalg import lstsq
X = np.column_stack([bi_z[valid], wti_z[valid], np.ones(valid.sum())])
beta, _, _, _ = lstsq(X, eof2_z[valid], rcond=None)
yhat = X @ beta
r2_full = 1 - np.sum((eof2_z[valid] - yhat)**2) / np.sum((eof2_z[valid] - eof2_z[valid].mean())**2)
# Semi-partial R²
for idx_name, col_idx in [("BI", 0), ("WTI", 1)]:
    other = 1 - col_idx
    X_red = np.column_stack([X[:, other], X[:, 2]])
    beta_red, _, _, _ = lstsq(X_red, eof2_z[valid], rcond=None)
    yhat_red = X_red @ beta_red
    r2_red = 1 - np.sum((eof2_z[valid] - yhat_red)**2) / np.sum((eof2_z[valid] - eof2_z[valid].mean())**2)
    sr2 = r2_full - r2_red
    print(f"Semi-partial R²({idx_name}) = {sr2:.3f} ({100*sr2:.1f}%)")
print(f"Total R² = {r2_full:.3f} ({100*r2_full:.1f}%)")

# ============================================================
# 6. Temporal clustering: is B just a transition around A?
# ============================================================
print("\n6. Temporal clustering analysis...", flush=True)

# For each B day, find distance to nearest A day (within same year)
b_to_a_dist = []
for i in np.where(cond_B)[0]:
    y = all_year_tag[i]
    a_same_year = np.where(cond_A & (all_year_tag == y))[0]
    if len(a_same_year) > 0:
        b_to_a_dist.append(np.min(np.abs(a_same_year - i)))
    else:
        b_to_a_dist.append(999)  # no A in same year
b_to_a_dist = np.array(b_to_a_dist)

# How many B days are isolated (>5 days from any A day)?
n_isolated = (b_to_a_dist > 5).sum()
n_adjacent = (b_to_a_dist <= 2).sum()
n_near = ((b_to_a_dist > 2) & (b_to_a_dist <= 5)).sum()
print(f"B days adjacent to A (≤2d): {n_adjacent} ({100*n_adjacent/cond_B.sum():.0f}%)")
print(f"B days near A (3-5d): {n_near} ({100*n_near/cond_B.sum():.0f}%)")
print(f"B days isolated (>5d): {n_isolated} ({100*n_isolated/cond_B.sum():.0f}%)")

# Do isolated B days have different WTI/BI than adjacent B days?
b_idx = np.where(cond_B)[0]
isolated_mask = b_to_a_dist > 5
adjacent_mask = b_to_a_dist <= 2
print(f"\nIsolated B: WTI={wti_z[b_idx[isolated_mask]].mean():+.2f}, BI={bi_z[b_idx[isolated_mask]].mean():+.2f}")
print(f"Adjacent B: WTI={wti_z[b_idx[adjacent_mask]].mean():+.2f}, BI={bi_z[b_idx[adjacent_mask]].mean():+.2f}")

# ============================================================
# 7. Lead-lag composites (Z500 anom at -10, -5, 0 for A and B)
# ============================================================
print("\n7. Lead-lag composites...", flush=True)

# Find onset days of A and B episodes (first day of consecutive run)
def find_onsets(cond_arr):
    onsets = []
    in_episode = False
    for i in range(len(cond_arr)):
        if cond_arr[i] and not in_episode:
            onsets.append(i)
            in_episode = True
        elif not cond_arr[i]:
            in_episode = False
    return np.array(onsets)

onsets_A = find_onsets(cond_A)
onsets_B = find_onsets(cond_B)
print(f"A onsets: {len(onsets_A)}, B onsets: {len(onsets_B)}")

lead_lags = [-10, -5, 0, 5]
ll_comp_A = {}
ll_comp_B = {}

for lag in lead_lags:
    # A composites at lag
    valid_idx = [o + lag for o in onsets_A if 0 <= o + lag < ndays]
    ll_comp_A[lag] = all_z5w_anom[valid_idx].mean(0) if valid_idx else np.zeros_like(comp_A_z5)

    valid_idx = [o + lag for o in onsets_B if 0 <= o + lag < ndays]
    ll_comp_B[lag] = all_z5w_anom[valid_idx].mean(0) if valid_idx else np.zeros_like(comp_B_z5)

# ============================================================
# 8. PLOT — comprehensive 4-row figure
# ============================================================
print("\n8. Plotting...", flush=True)

fig = plt.figure(figsize=(19, 22))
gs = fig.add_gridspec(4, 4, left=0.05, right=0.95, top=0.95, bottom=0.03,
                       hspace=0.30, wspace=0.20,
                       height_ratios=[1, 1, 0.85, 1])

lon2d, lat2d = np.meshgrid(lonw, latw)
skip = 4  # WAF arrow skip


def setup_map(ax, extent=(-55, 175, 12, 75)):
    ax.set_extent(extent, crs=PROJ)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#F2F1ED")
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="white")
    ax.coastlines("50m", lw=0.5, color="#333")
    ax.set_xticks([-40, 0, 40, 80, 120, 160], crs=PROJ)
    ax.set_yticks([20, 40, 60], crs=PROJ)
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())


zlev = np.linspace(-50, 50, 21)

# ---- Row 1: Blocking mode vs Wave Train mode composites + WAF ----
# (a) Blocking mode
ax = fig.add_subplot(gs[0, 0:2], projection=PROJ)
setup_map(ax)
cf = ax.contourf(lonw, latw, comp_A_z5, levels=zlev, cmap=CMAP_DIV,
                 extend="both", transform=PROJ)
sig = np.abs(ttest_comp(all_z5w_anom, cond_A)) > 2.0
ax.scatter(lon2d[sig][::5], lat2d[sig][::5], s=0.3, c="k", alpha=0.3,
           transform=PROJ, zorder=3)
# WAF arrows
waf_mag = np.sqrt(waf_Ax**2 + waf_Ay**2)
mask_waf = waf_mag > np.percentile(waf_mag, 70)
ax.quiver(lonw[::skip], latw[::skip],
          waf_Ax[::skip, ::skip], waf_Ay[::skip, ::skip],
          transform=PROJ, scale=2.5, width=0.003, color="#222", alpha=0.6, zorder=4)
# BI box
ax.add_patch(Rectangle((115, 30), 30, 12, linewidth=2, edgecolor="#B22222",
                        facecolor="none", transform=PROJ, zorder=5, ls="-"))
ax.add_patch(Rectangle((115, 50), 30, 12, linewidth=2, edgecolor="#1565C0",
                        facecolor="none", transform=PROJ, zorder=5, ls="-"))
ax.set_title(f"(a) Blocking mode: EOF2+ & VON high (N={cond_A.sum()})\n"
             f"Z500 anomaly + WAF", loc="left", fontweight="bold", fontsize=11)
fig.colorbar(cf, ax=ax, orientation="vertical", pad=0.02, shrink=0.7, label="Z500 (m)")

# (b) Wave Train mode
ax = fig.add_subplot(gs[0, 2:4], projection=PROJ)
setup_map(ax)
cf = ax.contourf(lonw, latw, comp_B_z5, levels=zlev, cmap=CMAP_DIV,
                 extend="both", transform=PROJ)
sig = np.abs(ttest_comp(all_z5w_anom, cond_B)) > 2.0
ax.scatter(lon2d[sig][::5], lat2d[sig][::5], s=0.3, c="k", alpha=0.3,
           transform=PROJ, zorder=3)
ax.quiver(lonw[::skip], latw[::skip],
          waf_Bx[::skip, ::skip], waf_By[::skip, ::skip],
          transform=PROJ, scale=2.5, width=0.003, color="#222", alpha=0.6, zorder=4)
# WTI boxes
ax.add_patch(Rectangle((0, 50), 30, 20, linewidth=2, edgecolor="#1565C0",
                        facecolor="none", transform=PROJ, zorder=5, ls="--"))
ax.add_patch(Rectangle((130, 45), 30, 20, linewidth=2, edgecolor="#B22222",
                        facecolor="none", transform=PROJ, zorder=5, ls="--"))
ax.text(15, 73, "Trough", fontsize=9, color="#1565C0", fontweight="bold",
        ha="center", transform=PROJ, zorder=6)
ax.text(145, 68, "Ridge", fontsize=9, color="#B22222", fontweight="bold",
        ha="center", transform=PROJ, zorder=6)
ax.set_title(f"(b) Wave Train mode: EOF2+ & VON low (N={cond_B.sum()})\n"
             f"Z500 anomaly + WAF", loc="left", fontweight="bold", fontsize=11)
fig.colorbar(cf, ax=ax, orientation="vertical", pad=0.02, shrink=0.7, label="Z500 (m)")

# ---- Row 2: Lead-lag composites ----
for li, lag in enumerate(lead_lags):
    # A onset lead-lag (top half)
    ax = fig.add_subplot(gs[1, li], projection=PROJ)
    setup_map(ax)
    cf = ax.contourf(lonw, latw, ll_comp_A[lag], levels=zlev, cmap=CMAP_DIV,
                     extend="both", transform=PROJ)
    # Also show B in contour overlay
    ax.contour(lonw, latw, ll_comp_B[lag], levels=[-30, -20, 20, 30],
               colors="#E07A18", linewidths=1.2, linestyles=["-", "--", "--", "-"],
               transform=PROJ, alpha=0.7)
    title_tag = "onset" if lag == 0 else f"Day {lag:+d}"
    ax.set_title(f"({'cdefgh'[li]}) {title_tag}: A=shading, B=contour",
                 loc="left", fontweight="bold", fontsize=9.5)

# ---- Row 3: Index diagnostics ----
# (g) WTI vs BI scatter colored by A/B
ax = fig.add_subplot(gs[2, 0])
# All EOF2+ days
eof2_pos = valid & (eof2_z >= thresh_eof2)
ax.scatter(bi_z[cond_A], wti_z[cond_A], s=12, c="#B22222", alpha=0.4,
           label=f"A: Blocking (N={cond_A.sum()})", edgecolors="none", rasterized=True)
ax.scatter(bi_z[cond_B], wti_z[cond_B], s=12, c="#E07A18", alpha=0.5,
           label=f"B: Wave Train (N={cond_B.sum()})", edgecolors="none", rasterized=True)
ax.axhline(0, color="#999", ls="--", lw=0.8)
ax.axvline(0, color="#999", ls="--", lw=0.8)
ax.set_xlabel("Blocking Index (SD)")
ax.set_ylabel("Wave Train Index (SD)")
ax.set_title(f"(g) BI vs WTI (EOF2+ days)\nr(BI,WTI)={r_wti_bi[0]:.2f}",
             loc="left", fontweight="bold", fontsize=10)
ax.legend(fontsize=8, frameon=True, markerscale=2)
despine(ax)

# (h) Box plots: BI and WTI for A vs B
ax = fig.add_subplot(gs[2, 1])
data_box = [bi_z[cond_A], bi_z[cond_B], wti_z[cond_A], wti_z[cond_B]]
positions = [1, 2, 4, 5]
colors_box = ["#B22222", "#E07A18", "#B22222", "#E07A18"]
bp = ax.boxplot(data_box, positions=positions, widths=0.6,
                patch_artist=True, showfliers=False)
for patch, col in zip(bp["boxes"], colors_box):
    patch.set_facecolor(col); patch.set_alpha(0.4)
for median in bp["medians"]:
    median.set_color("black"); median.set_linewidth(2)
ax.set_xticks([1.5, 4.5])
ax.set_xticklabels(["Blocking Index", "Wave Train Index"])
# Custom legend
ax.legend(handles=[
    Line2D([0], [0], marker="s", color="w", markerfacecolor="#B22222",
           markersize=10, alpha=0.6, label="A: Blocking"),
    Line2D([0], [0], marker="s", color="w", markerfacecolor="#E07A18",
           markersize=10, alpha=0.6, label="B: Wave Train"),
], fontsize=8, frameon=True)
# Significance annotations
t_bi, p_bi = stats.ttest_ind(bi_z[cond_A], bi_z[cond_B])
t_wti, p_wti = stats.ttest_ind(wti_z[cond_A], wti_z[cond_B])
ax.text(1.5, ax.get_ylim()[1] * 0.9, f"t={t_bi:.1f}\np={p_bi:.1e}",
        ha="center", fontsize=8, fontweight="bold")
ax.text(4.5, ax.get_ylim()[1] * 0.9, f"t={t_wti:.1f}\np={p_wti:.1e}",
        ha="center", fontsize=8, fontweight="bold")
ax.set_title("(h) Index comparison: A vs B", loc="left",
             fontweight="bold", fontsize=10)
ax.axhline(0, color="#999", ls="--", lw=0.8)
despine(ax)

# (i) Temporal clustering
ax = fig.add_subplot(gs[2, 2])
bins_dist = np.arange(0, 32, 2)
ax.hist(b_to_a_dist[b_to_a_dist < 30], bins=bins_dist, color="#E07A18",
        alpha=0.6, edgecolor="#333", lw=0.8)
ax.axvline(5, color="#333", ls="--", lw=1.5, label="5-day threshold")
ax.text(0.95, 0.95,
        f"Adjacent (≤2d): {n_adjacent} ({100*n_adjacent/cond_B.sum():.0f}%)\n"
        f"Near (3-5d): {n_near} ({100*n_near/cond_B.sum():.0f}%)\n"
        f"Isolated (>5d): {n_isolated} ({100*n_isolated/cond_B.sum():.0f}%)",
        transform=ax.transAxes, va="top", ha="right", fontsize=9,
        bbox=dict(facecolor="white", edgecolor="#666", alpha=0.9, pad=3))
ax.set_xlabel("Distance to nearest A day (days)")
ax.set_ylabel("Count")
ax.set_title("(i) B temporal isolation from A", loc="left",
             fontweight="bold", fontsize=10)
ax.legend(fontsize=8, frameon=False)
despine(ax)

# (j) Variance decomposition: EOF2 = BI + WTI
ax = fig.add_subplot(gs[2, 3])
# Partial correlations
pr_eof2_bi_wti = stats.pearsonr(
    eof2_z[valid] - np.polyval(np.polyfit(wti_z[valid], eof2_z[valid], 1), wti_z[valid]),
    bi_z[valid] - np.polyval(np.polyfit(wti_z[valid], bi_z[valid], 1), wti_z[valid])
)
pr_eof2_wti_bi = stats.pearsonr(
    eof2_z[valid] - np.polyval(np.polyfit(bi_z[valid], eof2_z[valid], 1), bi_z[valid]),
    wti_z[valid] - np.polyval(np.polyfit(bi_z[valid], wti_z[valid], 1), bi_z[valid])
)

# Bar chart
X_full = np.column_stack([bi_z[valid], wti_z[valid], np.ones(valid.sum())])
beta_f, _, _, _ = lstsq(X_full, eof2_z[valid], rcond=None)
yhat_f = X_full @ beta_f
r2_f = 1 - np.sum((eof2_z[valid] - yhat_f)**2) / np.sum((eof2_z[valid] - eof2_z[valid].mean())**2)

# Individual R²
r2_bi_only = stats.pearsonr(eof2_z[valid], bi_z[valid])[0]**2
r2_wti_only = stats.pearsonr(eof2_z[valid], wti_z[valid])[0]**2
sr2_bi = r2_f - r2_wti_only
sr2_wti = r2_f - r2_bi_only
shared = r2_bi_only + r2_wti_only - r2_f

bars_data = [
    ("BI\n(Blocking)", sr2_bi * 100, "#B22222"),
    ("WTI\n(Wave Train)", sr2_wti * 100, "#E07A18"),
    ("Shared", shared * 100, "#9E9E9E"),
    ("Unexplained", (1 - r2_f) * 100, "#E0E0E0"),
]
bars = ax.barh([d[0] for d in bars_data][::-1],
               [d[1] for d in bars_data][::-1],
               color=[d[2] for d in bars_data][::-1],
               edgecolor="#333", lw=0.8)
for bar, (_, val, _) in zip(bars, bars_data[::-1]):
    ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%", va="center", fontsize=10, fontweight="bold")
ax.set_xlabel("Variance explained (%)")
ax.set_title(f"(j) EOF2 = BI + WTI (R²={r2_f:.3f})",
             loc="left", fontweight="bold", fontsize=10)
ax.set_xlim(0, 85)
despine(ax)

# ---- Row 4: Z200 composites + pathway diagram ----
# (k) Z200 Blocking mode
ax = fig.add_subplot(gs[3, 0], projection=PROJ)
setup_map(ax)
zlev2 = np.linspace(-80, 80, 17)
cf = ax.contourf(lonw, latw, comp_A_z2, levels=zlev2, cmap=CMAP_DIV,
                 extend="both", transform=PROJ)
sig = np.abs(ttest_comp(all_z2w_anom, cond_A)) > 2.0
ax.scatter(lon2d[sig][::5], lat2d[sig][::5], s=0.3, c="k", alpha=0.3,
           transform=PROJ, zorder=3)
ax.set_title("(k) Z200 anom: Blocking mode", loc="left",
             fontweight="bold", fontsize=10)
fig.colorbar(cf, ax=ax, orientation="horizontal", pad=0.06, shrink=0.7, label="Z200 (m)")

# (l) Z200 Wave Train mode
ax = fig.add_subplot(gs[3, 1], projection=PROJ)
setup_map(ax)
cf = ax.contourf(lonw, latw, comp_B_z2, levels=zlev2, cmap=CMAP_DIV,
                 extend="both", transform=PROJ)
sig = np.abs(ttest_comp(all_z2w_anom, cond_B)) > 2.0
ax.scatter(lon2d[sig][::5], lat2d[sig][::5], s=0.3, c="k", alpha=0.3,
           transform=PROJ, zorder=3)
ax.set_title("(l) Z200 anom: Wave Train mode", loc="left",
             fontweight="bold", fontsize=10)
fig.colorbar(cf, ax=ax, orientation="horizontal", pad=0.06, shrink=0.7, label="Z200 (m)")

# (m) Pathway diagram
ax = fig.add_subplot(gs[3, 2:])
ax.set_xlim(0, 12)
ax.set_ylim(0, 8)
ax.axis("off")

# Blocking pathway
ax.annotate("", xy=(6.5, 6.2), xytext=(2.5, 6.2),
            arrowprops=dict(arrowstyle="-|>", color="#B22222", lw=3.5))
ax.text(1.2, 6.2, "SAH-WNPSH\nnorthward\nextension", fontsize=12, fontweight="bold",
        va="center", ha="center",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#FFCDD2", edgecolor="#B22222", lw=2.5))
ax.text(4.5, 6.65, f"partial r = {pr_eof2_bi_wti[0]:.3f}",
        fontsize=10, color="#B22222", fontweight="bold", ha="center")
ax.text(4.5, 5.85, f"SR² = {sr2_bi*100:.1f}%  |  BI: A={bi_z[cond_A].mean():+.2f} vs B={bi_z[cond_B].mean():+.2f}",
        fontsize=8.5, color="#B22222", ha="center")

# Wave train pathway
ax.annotate("", xy=(6.5, 3.2), xytext=(2.5, 3.2),
            arrowprops=dict(arrowstyle="-|>", color="#E07A18", lw=3.5))
ax.text(1.2, 3.2, "Midlatitude\nwave train\n(Europe→EA)", fontsize=12, fontweight="bold",
        va="center", ha="center",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#FFE0B2", edgecolor="#E07A18", lw=2.5))
ax.text(4.5, 3.65, f"partial r = {pr_eof2_wti_bi[0]:.3f}",
        fontsize=10, color="#E07A18", fontweight="bold", ha="center")
ax.text(4.5, 2.85, f"SR² = {sr2_wti*100:.1f}%  |  WTI: A={wti_z[cond_A].mean():+.2f} vs B={wti_z[cond_B].mean():+.2f}",
        fontsize=8.5, color="#E07A18", ha="center")

# Independence
ax.text(1.2, 4.7, f"r(BI,WTI)={r_wti_bi[0]:.2f}", fontsize=9,
        color="#666", ha="center", style="italic",
        bbox=dict(facecolor="#F5F5F5", edgecolor="#CCC", pad=2))

# EOF2 box
ax.text(8, 4.7, "EA EOF2\n(Korea ridge)", fontsize=15, fontweight="bold",
        va="center", ha="center",
        bbox=dict(boxstyle="round,pad=0.7", facecolor="#E3F2FD", edgecolor="#1565C0", lw=3))
ax.annotate("", xy=(8, 5.8), xytext=(7.2, 6.2),
            arrowprops=dict(arrowstyle="-", color="#B22222", lw=2, ls="-"))
ax.annotate("", xy=(8, 3.6), xytext=(7.2, 3.2),
            arrowprops=dict(arrowstyle="-", color="#E07A18", lw=2, ls="-"))

# → HFD
ax.annotate("", xy=(11, 4.7), xytext=(9.8, 4.7),
            arrowprops=dict(arrowstyle="-|>", color="#333", lw=3))
ax.text(11.3, 4.7, "Korea\nFlash\nDrought", fontsize=13, fontweight="bold", va="center",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#C8E6C9", edgecolor="#2E7D32", lw=2.5))

# Temporal info
ax.text(4.5, 1.5,
        f"Temporal: {100*n_isolated/cond_B.sum():.0f}% of Wave Train days are isolated (>5d from Blocking)\n"
        f"→ Wave Train mode operates independently, not just a transition phase",
        fontsize=10, ha="center", style="italic",
        bbox=dict(facecolor="#FFF9C4", edgecolor="#F9A825", pad=4))

ax.set_title("(m) Two independent pathways to EA EOF2 → Korea Flash Drought",
             loc="left", fontweight="bold", fontsize=12)

fig.suptitle("EOF2 two-mode decomposition: Blocking (SAH-WNPSH extension) vs Wave Train (Europe→EA)",
             fontsize=16, fontweight="bold", y=0.98)

for ext in ["png", "pdf"]:
    fig.savefig(f"{OUT}/analysis_EOF2_two_modes_definitive.{ext}",
                dpi=350, bbox_inches="tight", pad_inches=0.04, facecolor="white")
print(f"\nSaved to {OUT}/analysis_EOF2_two_modes_definitive.{{png,pdf}}")
