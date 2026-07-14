#!/usr/bin/env python3
"""Pentad-scale two-mode analysis: Blocking vs Wave Train.
Same framework as daily analysis but on pentad timescale
(consistent with EOF2/VON definitions).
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
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from matplotlib.lines import Line2D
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

# JA pentad dates (1=Jul1-5 ... 12=Aug27-31)
PENTAD_DATES = [
    ("07-01", "07-05"), ("07-06", "07-10"), ("07-11", "07-15"),
    ("07-16", "07-20"), ("07-21", "07-25"), ("07-26", "07-30"),
    ("07-31", "08-04"), ("08-05", "08-09"), ("08-10", "08-14"),
    ("08-15", "08-19"), ("08-20", "08-24"), ("08-25", "08-29"),
]
NPENTAD = len(PENTAD_DATES)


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
    return sub.mean(0) / (sub.std(0, ddof=1) / np.sqrt(sub.shape[0]))


# ============================================================
# 1. EOF2 pattern from pentad data
# ============================================================
print("1. EOF2 pattern (pentad)...", flush=True)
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
# 2. Build pentad-averaged fields from daily data
# ============================================================
print("2. Building pentad fields from daily data...", flush=True)

# Store per pentad: wide-domain Z500, Z200 (for VON), EOF-domain Z500
all_z5w = []     # wide domain Z500 pentad mean
all_z2_ea = []   # EA domain Z200 pentad mean (for VON)
all_z5_ea_bnd = []  # EA domain Z500 pentad mean (for VON)
all_z5_eof = []  # EOF domain Z500 pentad mean
all_year_tag = []
all_pentad_tag = []

for y in years:
    print(f"   {y}...", end="\r", flush=True)
    d = xr.open_dataset(f"{DAILY}/ERA5davg_{y}.nc")

    for pi, (d0, d1) in enumerate(PENTAD_DATES):
        tslice = slice(f"{y}-{d0}", f"{y}-{d1}")

        # Wide domain Z500
        z5w = roll(d.z.sel(level=500, time=tslice) / G,
                   (-60, 180), (10, 80)).load().mean("time").values.astype(np.float64)

        # EOF domain Z500
        z5e = roll(d.z.sel(level=500, time=tslice) / G,
                   (90, 150), (15, 60)).load().mean("time").values

        # EA domain Z500 + Z200 for VON
        z5bnd = roll(d.z.sel(level=500, time=tslice) / G,
                     (90, 160), (15, 60)).load().mean("time").values
        z2bnd = roll(d.z.sel(level=200, time=tslice) / G,
                     (90, 160), (15, 60)).load().mean("time").values

        all_z5w.append(z5w)
        all_z5_eof.append(z5e)
        all_z5_ea_bnd.append(z5bnd)
        all_z2_ea.append(z2bnd)
        all_year_tag.append(y)
        all_pentad_tag.append(pi)

    d.close()

print("   Done.                    ")

# Get lat/lon from last loaded file
d = xr.open_dataset(f"{DAILY}/ERA5davg_{Y1}.nc")
latw = roll(d.z.sel(level=500, time=f"{Y1}-07-01") / G,
            (-60, 180), (10, 80)).squeeze().latitude.values
lonw = roll(d.z.sel(level=500, time=f"{Y1}-07-01") / G,
            (-60, 180), (10, 80)).squeeze().longitude.values
latv_b = roll(d.z.sel(level=500, time=f"{Y1}-07-01") / G,
              (90, 160), (15, 60)).squeeze().latitude.values
lonv_b = roll(d.z.sel(level=500, time=f"{Y1}-07-01") / G,
              (90, 160), (15, 60)).squeeze().longitude.values
d.close()

npent = len(all_z5w)
all_z5w = np.array(all_z5w)
all_z5_eof = np.array(all_z5_eof)
all_z5_ea_bnd = np.array(all_z5_ea_bnd)
all_z2_ea = np.array(all_z2_ea)
all_year_tag = np.array(all_year_tag)
all_pentad_tag = np.array(all_pentad_tag)

# ============================================================
# 3. Climatology and anomalies
# ============================================================
print("3. Computing climatology and anomalies...", flush=True)

# Per-pentad climatology
clim_z5w = np.zeros((NPENTAD, *all_z5w.shape[1:]))
clim_z5_eof = np.zeros((NPENTAD, *all_z5_eof.shape[1:]))
for pi in range(NPENTAD):
    mask = all_pentad_tag == pi
    clim_z5w[pi] = all_z5w[mask].mean(0)
    clim_z5_eof[pi] = all_z5_eof[mask].mean(0)

# Trend-corrected anomalies for EOF projection
trend_eof = np.zeros((NPENTAD, *all_z5_eof.shape[1:]))
for pi in range(NPENTAD):
    mask = all_pentad_tag == pi
    arr = all_z5_eof[mask]
    yrs_arr = all_year_tag[mask].astype(float)
    ym = yrs_arr.mean()
    y0 = yrs_arr - ym
    slope = np.tensordot(y0, arr - arr.mean(0), axes=(0, 0)) / np.sum(y0**2)
    trend_eof[pi] = slope

# Z500 wide-domain anomaly
all_z5w_anom = np.zeros_like(all_z5w)
for i in range(npent):
    all_z5w_anom[i] = all_z5w[i] - clim_z5w[all_pentad_tag[i]]

# EOF2 projection (trend-corrected)
all_eof2 = np.zeros(npent)
for i in range(npent):
    pi = all_pentad_tag[i]
    y = all_year_tag[i]
    expected = clim_z5_eof[pi] + trend_eof[pi] * (y - years.mean())
    anom = all_z5_eof[i] - expected
    all_eof2[i] = np.nansum(anom * pat_ea) / np.nansum(pat_ea**2)

# VON
all_von = np.array([
    von_edge(all_z2_ea[i], all_z5_ea_bnd[i], latv_b, lonv_b)
    for i in range(npent)
])

eof2_z = (all_eof2 - all_eof2.mean()) / all_eof2.std(ddof=1)

print(f"Total pentads: {npent} ({npent//NPENTAD} years x {NPENTAD} pentads)")

# ============================================================
# 4. Categories
# ============================================================
valid = np.isfinite(all_von) & np.isfinite(eof2_z)
von_median = np.nanmedian(all_von[valid])
thresh_eof2 = 0.5

cond_A = valid & (eof2_z >= thresh_eof2) & (all_von >= von_median)
cond_B = valid & (eof2_z >= thresh_eof2) & (all_von < von_median)

print(f"\nA (Blocking): N={cond_A.sum()} pentads")
print(f"B (Wave Train): N={cond_B.sum()} pentads")
print(f"VON median: {von_median:.1f}N")

# Temporal isolation: distance in pentads within same year
b_indices = np.where(cond_B)[0]
a_indices = np.where(cond_A)[0]
b_to_a_dist = np.array([
    np.min(np.abs(a_indices[all_year_tag[a_indices] == all_year_tag[bi]] - bi))
    if np.any(all_year_tag[a_indices] == all_year_tag[bi]) else 999
    for bi in b_indices
])

# On pentad scale, adjacent = same pentad or next (≤1), isolated = >2 pentads (~10+ days)
isolated_mask = b_to_a_dist > 2  # >10 days from any A pentad
adjacent_mask = b_to_a_dist <= 1  # within 5 days

cond_B_iso = np.zeros(npent, dtype=bool)
cond_B_iso[b_indices[isolated_mask]] = True
cond_B_adj = np.zeros(npent, dtype=bool)
cond_B_adj[b_indices[adjacent_mask]] = True

print(f"B isolated (>2 pentads from A): N={cond_B_iso.sum()}")
print(f"B adjacent (≤1 pentad from A): N={cond_B_adj.sum()}")

# ============================================================
# 5. Composites + WAF
# ============================================================
print("\n4. Composites and WAF...", flush=True)
comp_A = all_z5w_anom[cond_A].mean(0)
comp_B_all = all_z5w_anom[cond_B].mean(0)
comp_B_iso = all_z5w_anom[cond_B_iso].mean(0) if cond_B_iso.sum() > 3 else comp_B_all
comp_B_adj = all_z5w_anom[cond_B_adj].mean(0) if cond_B_adj.sum() > 3 else comp_B_all

# WAF
lat_rad = np.deg2rad(latw)
dlon = np.deg2rad(np.diff(lonw).mean())
dlat = np.deg2rad(np.diff(latw).mean())
f_cor = 2 * 7.292e-5 * np.sin(lat_rad)[:, None]
f_cor = np.where(np.abs(f_cor) < 1e-6, 1e-6, f_cor)
coslat = np.cos(lat_rad)[:, None]

z5_clim_abs = np.mean(all_z5w, axis=0)
dz_dy = np.gradient(z5_clim_abs * G, dlat * a_earth, axis=0)
dz_dx = np.gradient(z5_clim_abs * G, axis=1) / (a_earth * coslat * dlon)
u_clim = -dz_dy / f_cor
v_clim = dz_dx / f_cor
U_mag = np.maximum(np.sqrt(u_clim**2 + v_clim**2), 1)

def compute_waf(z5_anom):
    p = 0.5
    psi = z5_anom * G / f_cor
    psi_x = np.gradient(psi, axis=1) / (a_earth * coslat * dlon)
    psi_y = np.gradient(psi, axis=0) / (a_earth * dlat)
    psi_xx = np.gradient(psi_x, axis=1) / (a_earth * coslat * dlon)
    psi_yy = np.gradient(psi_y, axis=0) / (a_earth * dlat)
    psi_xy = np.gradient(psi_x, axis=0) / (a_earth * dlat)
    Fx = (p / (2 * U_mag)) * (u_clim * (psi_x**2 - psi * psi_xx) +
                                v_clim * (psi_x * psi_y - psi * psi_xy))
    Fy = (p / (2 * U_mag)) * (u_clim * (psi_x * psi_y - psi * psi_xy) +
                                v_clim * (psi_y**2 - psi * psi_yy))
    return gaussian_filter(Fx, 3), gaussian_filter(Fy, 3)

waf_Ax, waf_Ay = compute_waf(comp_A)
waf_Bx, waf_By = compute_waf(comp_B_iso)
waf_Ballx, waf_Bally = compute_waf(comp_B_all)

# Pattern correlations
lat_m = (latw >= 20) & (latw <= 70)
lon_m = (lonw >= -40) & (lonw <= 170)
m = np.ix_(lat_m, lon_m)
r_Biso_A = stats.pearsonr(comp_B_iso[m].ravel(), comp_A[m].ravel())
r_Ball_A = stats.pearsonr(comp_B_all[m].ravel(), comp_A[m].ravel())
r_Badj_A = stats.pearsonr(comp_B_adj[m].ravel(), comp_A[m].ravel()) if cond_B_adj.sum() > 3 else (np.nan, np.nan)

print(f"\nPattern correlations:")
print(f"  r(B_all, A)      = {r_Ball_A[0]:.3f}")
print(f"  r(B_isolated, A) = {r_Biso_A[0]:.3f}")
print(f"  r(B_adjacent, A) = {r_Badj_A[0]:.3f}")

# Stats
print(f"\nEOF2: A={eof2_z[cond_A].mean():+.2f}, B_all={eof2_z[cond_B].mean():+.2f}, "
      f"B_iso={eof2_z[cond_B_iso].mean():+.2f}")
print(f"VON:  A={all_von[cond_A].mean():.1f}N, B_all={all_von[cond_B].mean():.1f}N, "
      f"B_iso={all_von[cond_B_iso].mean():.1f}N")

# Year distribution of isolated B
iso_years = all_year_tag[cond_B_iso]
yr_counts = pd.Series(iso_years).value_counts().sort_index()
n_years_with_iso = (yr_counts > 0).sum()
print(f"\nIsolated B pentads in {n_years_with_iso}/{len(years)} years ({100*n_years_with_iso/len(years):.0f}%)")

# ============================================================
# 6. PLOT
# ============================================================
print("\n5. Plotting...", flush=True)
fig = plt.figure(figsize=(19, 18))
# Use 4 columns: 3 for panels + 1 narrow for row3 text
gs = fig.add_gridspec(3, 6, left=0.05, right=0.96, top=0.93, bottom=0.04,
                       hspace=0.30, wspace=0.25,
                       width_ratios=[1, 1, 1, 1, 1, 1])

lon2d, lat2d = np.meshgrid(lonw, latw)
skip = 4
zlev = np.linspace(-50, 50, 21)


def setup_map(ax, extent=(-55, 175, 12, 75)):
    ax.set_extent(extent, crs=PROJ)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#F2F1ED")
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="white")
    ax.coastlines("50m", lw=0.5, color="#333")
    ax.set_xticks([-40, 0, 40, 80, 120, 160], crs=PROJ)
    ax.set_yticks([20, 40, 60], crs=PROJ)
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())


# ---- Row 1: A vs B_all vs B_isolated Z500 ----
panels_r1 = [
    (f"(a) Blocking mode (pentad)\nEOF2+, VON>{von_median:.0f}N, N={cond_A.sum()}",
     comp_A, waf_Ax, waf_Ay, cond_A),
    (f"(b) Wave Train — all B (pentad)\nEOF2+, VON<{von_median:.0f}N, N={cond_B.sum()}",
     comp_B_all, waf_Ballx, waf_Bally, cond_B),
    (f"(c) Wave Train — isolated (pentad)\n>2 pentads from A, N={cond_B_iso.sum()}",
     comp_B_iso, waf_Bx, waf_By, cond_B_iso),
]

axs_r1 = []
for ci, (title, comp, wfx, wfy, cond) in enumerate(panels_r1):
    ax = fig.add_subplot(gs[0, ci*2:ci*2+2], projection=PROJ)
    setup_map(ax)
    cf = ax.contourf(lonw, latw, comp, levels=zlev, cmap=CMAP_DIV,
                     extend="both", transform=PROJ)
    if cond.sum() >= 5:
        sig = np.abs(ttest_comp(all_z5w_anom, cond)) > 2.0
        ax.scatter(lon2d[sig][::5], lat2d[sig][::5], s=0.3, c="k", alpha=0.3,
                   transform=PROJ, zorder=3)
    ax.quiver(lonw[::skip], latw[::skip], wfx[::skip, ::skip], wfy[::skip, ::skip],
              transform=PROJ, scale=15, width=0.003, color="#222", alpha=0.6, zorder=4)
    ax.set_title(title, loc="left", fontweight="bold", fontsize=10)
    axs_r1.append(ax)

# Shared colorbar for row 1
fig.colorbar(cf, ax=axs_r1, orientation="horizontal", pad=0.04, shrink=0.4,
             aspect=30, label="Z500 anomaly (m)")

# ---- Row 2: Difference maps + meridional profile ----
axs_r2_maps = []

# (d) B_all - A difference
ax = fig.add_subplot(gs[1, 0:2], projection=PROJ)
setup_map(ax)
diff_BA = comp_B_all - comp_A
cf2 = ax.contourf(lonw, latw, diff_BA, levels=zlev, cmap=CMAP_DIV,
                 extend="both", transform=PROJ)
nA, nB = cond_A.sum(), cond_B.sum()
var_A = all_z5w_anom[cond_A].var(0, ddof=1)
var_B = all_z5w_anom[cond_B].var(0, ddof=1)
t_diff = diff_BA / np.sqrt(var_A / nA + var_B / nB)
sig_d = np.abs(t_diff) > 2.0
ax.scatter(lon2d[sig_d][::5], lat2d[sig_d][::5], s=0.3, c="k", alpha=0.3,
           transform=PROJ, zorder=3)
ax.set_title(f"(d) Diff: B_all minus A\nr(B_all,A)={r_Ball_A[0]:.3f}",
             loc="left", fontweight="bold", fontsize=10)
axs_r2_maps.append(ax)

# (e) B_iso - A difference
ax = fig.add_subplot(gs[1, 2:4], projection=PROJ)
setup_map(ax)
diff_BisoA = comp_B_iso - comp_A
cf2 = ax.contourf(lonw, latw, diff_BisoA, levels=zlev, cmap=CMAP_DIV,
                 extend="both", transform=PROJ)
ax.set_title(f"(e) Diff: B_isolated minus A\nr(B_iso,A)={r_Biso_A[0]:.3f}",
             loc="left", fontweight="bold", fontsize=10)
axs_r2_maps.append(ax)

# Shared colorbar for row 2 maps
fig.colorbar(cf2, ax=axs_r2_maps, orientation="horizontal", pad=0.06, shrink=0.5,
             aspect=30, label="Z500 difference (m)")

# (f) Meridional profile
ax = fig.add_subplot(gs[1, 4:6])
lon_prof = (lonw >= 115) & (lonw <= 145)
prof_A = comp_A[:, lon_prof].mean(1)
prof_Ball = comp_B_all[:, lon_prof].mean(1)
prof_Biso = comp_B_iso[:, lon_prof].mean(1)
ax.fill_betweenx(latw, 0, prof_A, where=prof_A > 0, color="#B22222", alpha=0.12)
ax.fill_betweenx(latw, 0, prof_Biso, where=prof_Biso > 0, color="#E07A18", alpha=0.12)
ax.plot(prof_A, latw, color="#B22222", lw=2.5, label=f"A: Blocking (N={cond_A.sum()})")
ax.plot(prof_Ball, latw, color="#E07A18", lw=2.5, ls="-",
        label=f"B all (N={cond_B.sum()})")
ax.plot(prof_Biso, latw, color="#E07A18", lw=2.5, ls="--",
        label=f"B isolated (N={cond_B_iso.sum()})")
ax.axvline(0, color="#999", ls="--", lw=0.8)
ax.axhline(von_median, color="#666", ls=":", lw=1, label=f"VON median ({von_median:.0f}N)")
ax.set_xlabel("Z500 anomaly (m), 115-145E mean")
ax.set_ylabel("Latitude")
ax.set_title("(f) Meridional Z500 profile (pentad)", loc="left",
             fontweight="bold", fontsize=10)
ax.legend(fontsize=8.5, frameon=False)
despine(ax)

# ---- Row 3: Summary diagnostics ----
# (g) Pattern correlation comparison
ax = fig.add_subplot(gs[2, 0:2])
labels = ["Daily\nB_iso vs A", "Pentad\nB_iso vs A", "Daily\nB_all vs A", "Pentad\nB_all vs A"]
r_daily_iso = 0.473
r_daily_all = 0.713
r_vals_bar = [r_daily_iso, r_Biso_A[0], r_daily_all, r_Ball_A[0]]
colors_bar = ["#FFB74D", "#E07A18", "#EF9A9A", "#B22222"]
bars = ax.bar(range(len(labels)), r_vals_bar, color=colors_bar, edgecolor="#333", lw=0.8)
for bar, val in zip(bars, r_vals_bar):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
            f"{val:.3f}", ha="center", fontsize=10, fontweight="bold")
ax.set_xticks(range(len(labels)))
ax.set_xticklabels(labels, fontsize=9)
ax.set_ylabel("Pattern correlation with A")
ax.set_ylim(0, 1.0)
ax.axhline(0.5, color="#999", ls=":", lw=0.8)
ax.set_title("(g) Daily vs Pentad comparison", loc="left",
             fontweight="bold", fontsize=10)
despine(ax)

# (h) EOF2 vs VON scatter (pentad)
ax = fig.add_subplot(gs[2, 2:4])
ax.scatter(all_von[cond_A], eof2_z[cond_A], s=30, c="#B22222", alpha=0.5,
           label="A: Blocking", edgecolors="none")
ax.scatter(all_von[cond_B_iso], eof2_z[cond_B_iso], s=40, c="#E07A18", alpha=0.7,
           label="B: Isolated WT", edgecolors="#333", lw=0.5, marker="D")
ax.scatter(all_von[cond_B_adj], eof2_z[cond_B_adj], s=25, c="#FFB74D", alpha=0.5,
           label="B: Adjacent", edgecolors="none")
ax.axhline(thresh_eof2, color="#999", ls=":", lw=0.8)
ax.axvline(von_median, color="#999", ls=":", lw=0.8)
r_pent = stats.pearsonr(eof2_z[valid], all_von[valid])
ax.text(0.05, 0.95, f"r(EOF2,VON) = {r_pent[0]:.3f}\n(pentad, JA)",
        transform=ax.transAxes, va="top", fontsize=10, fontweight="bold")
ax.set_xlabel("VON north (deg N)")
ax.set_ylabel("EOF2 (SD)")
ax.set_title("(h) EOF2 vs VON (pentad)", loc="left",
             fontweight="bold", fontsize=10)
ax.legend(fontsize=8, frameon=True, markerscale=1.5)
despine(ax)

# (i) Conclusion
ax = fig.add_subplot(gs[2, 4:6])
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis("off")

conclusion_text = (
    f"PENTAD-SCALE RESULTS\n"
    f"{'='*32}\n\n"
    f"Blocking (A):          N = {cond_A.sum()} pentads\n"
    f"Wave Train total (B):  N = {cond_B.sum()} pentads\n"
    f"Wave Train isolated:   N = {cond_B_iso.sum()} pentads\n"
    f"                       ({100*cond_B_iso.sum()/cond_B.sum():.0f}% of B)\n\n"
    f"Pattern r(B_iso, A) = {r_Biso_A[0]:.3f}\n"
    f"Pattern r(B_all, A) = {r_Ball_A[0]:.3f}\n\n"
    f"EOF2:  A={eof2_z[cond_A].mean():+.2f} | B_iso={eof2_z[cond_B_iso].mean():+.2f}\n"
    f"VON:   A={all_von[cond_A].mean():.1f}N | B_iso={all_von[cond_B_iso].mean():.1f}N\n\n"
    f"Isolated WT in {n_years_with_iso}/{len(years)} years ({100*n_years_with_iso/len(years):.0f}%)"
)

if r_Biso_A[0] < 0.4:
    verdict = "TWO DISTINCT MODES"
    vcolor = "#2E7D32"
elif r_Biso_A[0] < 0.6:
    verdict = "PARTIALLY DISTINCT"
    vcolor = "#E07A18"
else:
    verdict = "SAME MODE"
    vcolor = "#B22222"

ax.text(5, 8.5, conclusion_text, fontsize=9.5, ha="center", va="top",
        family="monospace",
        bbox=dict(facecolor="#FAFAFA", edgecolor="#999", pad=8))
ax.text(5, 1.2, verdict, fontsize=14, ha="center", fontweight="bold",
        color=vcolor,
        bbox=dict(facecolor="white", edgecolor=vcolor, pad=8, lw=2.5))

ax.set_title("(i) Summary", loc="left", fontweight="bold", fontsize=11)

fig.suptitle("Pentad-scale two-mode analysis: Blocking vs Wave Train",
             fontsize=16, fontweight="bold", y=0.97)

for ext in ["png", "pdf"]:
    fig.savefig(f"{OUT}/analysis_two_modes_pentad.{ext}",
                dpi=350, bbox_inches="tight", pad_inches=0.04, facecolor="white")
print(f"\nSaved to {OUT}/analysis_two_modes_pentad.{{png,pdf}}")
