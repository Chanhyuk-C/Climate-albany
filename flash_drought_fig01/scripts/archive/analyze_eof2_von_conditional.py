#!/usr/bin/env python3
"""Conditional composite: EOF2(+) days split by VON high vs low.
Q: Does EOF2 have two flavors — northward extension vs detached high?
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
from fig_style_refined import apply_style, CMAP_DIV, PROJ, despine

apply_style()
G = 9.80665
Y0, Y1 = 1982, 2023
BASE = "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
DAILY = "/data1/ERA5/pressure_level/daily_1.0/000.priors"
ZF = BASE + "/004.Teleconnection/data/ERA5-z500_pentad_19802025.nc"
OUT = BASE + "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY"
years = np.arange(Y0, Y1 + 1)
SAH_TH, WNP_TH = 12520, 5880


def roll(da, lat=(60, 15), lon=(90, 160)):
    return (da.assign_coords(longitude=((da.longitude + 180) % 360) - 180)
            .sortby("longitude").sel(longitude=slice(*lon), latitude=slice(*lat))
            .sortby("latitude"))


def von_edge(z2, z5, latv, lonv):
    lm = (lonv >= 115) & (lonv <= 145)
    rows = ((z2[:, lm] >= SAH_TH) & (z5[:, lm] >= WNP_TH)).any(axis=1)
    idx = np.where(rows)[0]
    return np.nan if len(idx) == 0 else float(latv[idx[-1]])


# === 1. EOF2 pattern ===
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
pat = (pc @ flat / (pc @ pc)).reshape(ny, nx)
la_eof, lo_eof = ann.lat.values, ann.lon.values
if np.nanmean(pat[np.ix_((la_eof >= 30) & (la_eof <= 42),
                          (lo_eof >= 120) & (lo_eof <= 145))]) < 0:
    pat = -pat

# === 2. Load daily JA Z500/Z200 for all years, compute EOF2 proj + VON ===
print("2. Loading daily data for all years...", flush=True)

# Store all daily anomaly fields (on wider domain for boundaries),
# EOF projection domain fields, and boundary info
all_z5_anom = []  # Z500 anomaly fields (wider domain) for compositing
all_z2_abs = []   # Z200 absolute fields
all_z5_abs = []   # Z500 absolute fields
all_eof2 = []     # EOF2 projection values
all_von = []      # VON values
all_years_tag = []

# First pass: collect daily Z500 on EOF domain for climatology
print("   Pass 1: building climatology...", flush=True)
doy_z500 = {}  # mmdd -> list of Z500 fields (EOF domain)
for y in years:
    d = xr.open_dataset(f"{DAILY}/ERA5davg_{y}.nc")
    z5 = roll(d.z.sel(level=500, time=slice(f"{y}-07-01", f"{y}-08-31")) / G,
              lat=(60, 15), lon=(90, 150)).load()
    d.close()
    dates_y = pd.to_datetime(z5.time.values)
    for k, dt in enumerate(dates_y):
        key = dt.strftime("%m-%d")
        if key not in doy_z500:
            doy_z500[key] = []
        doy_z500[key].append(z5.isel(time=k).values)

# Compute DOY climatology + trend
doy_clim = {}
doy_trend_info = {}
for key, vals in doy_z500.items():
    arr = np.array(vals)
    doy_clim[key] = arr.mean(0)
    # Simple trend removal
    yrs_arr = np.array(years[:len(arr)], dtype=float)
    ym = yrs_arr.mean()
    y0 = yrs_arr - ym
    slope = np.tensordot(y0, arr - arr.mean(0), axes=(0, 0)) / np.sum(y0**2)
    doy_trend_info[key] = (arr.mean(0), slope, ym)

# Also build wider-domain Z500 climatology for anomaly maps
doy_z500w = {}
doy_z200w = {}
for y in years:
    print(f"   Pass 2: {y}...", end="\r", flush=True)
    d = xr.open_dataset(f"{DAILY}/ERA5davg_{y}.nc")
    z5w = roll(d.z.sel(level=500, time=slice(f"{y}-07-01", f"{y}-08-31")) / G,
               lat=(60, 15), lon=(90, 160)).load()
    z2w = roll(d.z.sel(level=200, time=slice(f"{y}-07-01", f"{y}-08-31")) / G,
               lat=(60, 15), lon=(90, 160)).load()
    z5e = roll(d.z.sel(level=500, time=slice(f"{y}-07-01", f"{y}-08-31")) / G,
               lat=(60, 15), lon=(90, 150)).load()
    d.close()

    latv = z5w.latitude.values
    lonv = z5w.longitude.values
    dates_y = pd.to_datetime(z5w.time.values)

    for k, dt in enumerate(dates_y):
        key = dt.strftime("%m-%d")
        z5w_v = z5w.isel(time=k).values
        z2w_v = z2w.isel(time=k).values
        z5e_v = z5e.isel(time=k).values

        # Store wider domain for compositing
        if key not in doy_z500w:
            doy_z500w[key] = []
        doy_z500w[key].append(z5w_v)
        if key not in doy_z200w:
            doy_z200w[key] = []
        doy_z200w[key].append(z2w_v)

        # EOF2 projection (trend-corrected)
        if key in doy_trend_info:
            clim, slope, ym = doy_trend_info[key]
            expected = clim + slope * (y - ym)
        else:
            expected = doy_clim.get(key, np.zeros_like(z5e_v))
        anom_eof = z5e_v - expected
        proj = np.nansum(anom_eof * pat) / np.nansum(pat**2)

        # Z500 anomaly on wider domain
        clim_w = np.mean(doy_z500w[key][:-1], axis=0) if len(doy_z500w[key]) > 1 else z5w_v * 0
        # Use simple DOY mean for anomaly (recompute after loop)

        # VON
        von = von_edge(z2w_v, z5w_v, latv, lonv)

        all_eof2.append(proj)
        all_von.append(von)
        all_z5_abs.append(z5w_v)
        all_z2_abs.append(z2w_v)
        all_years_tag.append(y)

print("   All years loaded.                    ")

all_eof2 = np.array(all_eof2)
all_von = np.array(all_von)
all_z5_abs = np.array(all_z5_abs)
all_z2_abs = np.array(all_z2_abs)

# Recompute Z500 wider-domain climatology
doy_z500w_clim = {k: np.mean(v, axis=0) for k, v in doy_z500w.items()}
doy_z200w_clim = {k: np.mean(v, axis=0) for k, v in doy_z200w.items()}

# Reconstruct Z500 anomaly for each day
print("3. Computing Z500 anomalies...", flush=True)
all_z5_anom = np.zeros_like(all_z5_abs)
idx = 0
for y in years:
    d = xr.open_dataset(f"{DAILY}/ERA5davg_{y}.nc")
    dates_y = pd.to_datetime(d.time.sel(time=slice(f"{y}-07-01", f"{y}-08-31")).values)
    d.close()
    for dt in dates_y:
        key = dt.strftime("%m-%d")
        all_z5_anom[idx] = all_z5_abs[idx] - doy_z500w_clim[key]
        idx += 1

# Standardize EOF2
eof2_mu, eof2_sd = all_eof2.mean(), all_eof2.std(ddof=1)
eof2_z = (all_eof2 - eof2_mu) / eof2_sd

# === 3. Conditional composites ===
print("4. Building conditional composites...", flush=True)
valid = np.isfinite(all_von) & np.isfinite(eof2_z)
von_median = np.nanmedian(all_von[valid])
eof2_p75 = np.nanpercentile(eof2_z[valid], 75)  # top quartile for strong EOF2+

print(f"   VON median: {von_median:.1f}N")
print(f"   EOF2 75th pct: {eof2_p75:.2f} SD")

# Four categories:
# A) EOF2+ & VON high  → northward extension mode?
# B) EOF2+ & VON low   → detached high mode?
# C) EOF2- & VON high  → strong VON without EOF2
# D) EOF2- & VON low   → neutral

thresh_eof2 = 0.5  # at least 0.5 SD positive
cond_A = valid & (eof2_z >= thresh_eof2) & (all_von >= von_median)
cond_B = valid & (eof2_z >= thresh_eof2) & (all_von < von_median)
cond_C = valid & (eof2_z < -thresh_eof2) & (all_von >= von_median)
cond_D = valid & (eof2_z < -thresh_eof2) & (all_von < von_median)

cats = [("EOF2+ & VON high\n(extension?)", cond_A, "#B22222"),
        ("EOF2+ & VON low\n(detached?)", cond_B, "#E07A18"),
        ("EOF2- & VON high", cond_C, "#2E7D32"),
        ("EOF2- & VON low", cond_D, "#1565C0")]

print(f"   Counts: A={cond_A.sum()}, B={cond_B.sum()}, C={cond_C.sum()}, D={cond_D.sum()}")

# Composite Z500 anomaly + absolute Z500/Z200 for each category
comp_anom = [np.nanmean(all_z5_anom[c], axis=0) for _, c, _ in cats]
comp_z5 = [np.nanmean(all_z5_abs[c], axis=0) for _, c, _ in cats]
comp_z2 = [np.nanmean(all_z2_abs[c], axis=0) for _, c, _ in cats]
comp_eof2_mean = [np.nanmean(eof2_z[c]) for _, c, _ in cats]
comp_von_mean = [np.nanmean(all_von[c]) for _, c, _ in cats]

# Significance: t-test against zero for Z500 anomaly
comp_tval = []
for _, c, _ in cats:
    sub = all_z5_anom[c]
    t = sub.mean(0) / (sub.std(0, ddof=1) / np.sqrt(sub.shape[0]))
    comp_tval.append(t)

# === 4. PLOT ===
print("5. Plotting...", flush=True)
fig = plt.figure(figsize=(18, 12))
gs = fig.add_gridspec(2, 4, left=0.05, right=0.95, top=0.90, bottom=0.28,
                       hspace=0.30, wspace=0.18)

zlev = np.linspace(-50, 50, 21)

for ci, (label, cond, col) in enumerate(cats):
    ax = fig.add_subplot(gs[0, ci], projection=PROJ)
    ax.set_extent([90, 155, 15, 55], crs=PROJ)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#F2F1ED")
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="white")
    ax.coastlines("50m", lw=0.55)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), lw=0.25, edgecolor="#777")

    cf = ax.contourf(lonv, latv, comp_anom[ci], levels=zlev, cmap=CMAP_DIV,
                     extend="both", transform=PROJ)

    # Significance stippling (|t| > 2)
    sig = np.abs(comp_tval[ci]) > 2.0
    if sig.any():
        lon2d, lat2d = np.meshgrid(lonv, latv)
        ax.scatter(lon2d[sig][::3], lat2d[sig][::3], s=0.3, c="k",
                   alpha=0.4, transform=PROJ, zorder=3)

    # SAH + WNPSH boundaries
    ax.contour(lonv, latv, gaussian_filter(comp_z5[ci], sigma=1.5),
               levels=[WNP_TH], colors="#6A3D9A", linewidths=2.2, transform=PROJ)
    ax.contour(lonv, latv, gaussian_filter(comp_z2[ci], sigma=2),
               levels=[SAH_TH], colors="#E07A18", linewidths=2.2, transform=PROJ)

    # Overlap hatching
    ov = (comp_z2[ci] >= SAH_TH) & (comp_z5[ci] >= WNP_TH)
    if ov.any():
        ax.contourf(lonv, latv, ov.astype(float), levels=[0.5, 1.5],
                    colors="none", hatches=["////"], transform=PROJ)

    # Climatological boundaries (dashed)
    z5_all_clim = np.mean(all_z5_abs[valid], axis=0)
    z2_all_clim = np.mean(all_z2_abs[valid], axis=0)
    ax.contour(lonv, latv, gaussian_filter(z5_all_clim, sigma=1.5),
               levels=[WNP_TH], colors="#6A3D9A", linewidths=1.2, linestyles="--",
               transform=PROJ)
    ax.contour(lonv, latv, gaussian_filter(z2_all_clim, sigma=2),
               levels=[SAH_TH], colors="#E07A18", linewidths=1.2, linestyles="--",
               transform=PROJ)

    n = cond.sum()
    ax.set_title(f"{label}\nN={n} | EOF2={comp_eof2_mean[ci]:+.1f}SD | VON={comp_von_mean[ci]:.1f}N",
                 loc="left", fontweight="bold", fontsize=10)
    ax.set_xticks([100, 120, 140], crs=PROJ)
    ax.set_yticks([20, 30, 40, 50], crs=PROJ)
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())

    if ci == 3:
        fig.colorbar(cf, ax=ax, orientation="vertical", pad=0.02, shrink=0.75,
                     aspect=20, label="Z500 anomaly (m)")

# --- Bottom row: EOF2 pattern + Difference maps ---
# (e) EOF2 pattern reference
ax = fig.add_subplot(gs[1, 0], projection=PROJ)
ax.set_extent([90, 155, 15, 55], crs=PROJ)
ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#F2F1ED")
ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="white")
ax.coastlines("50m", lw=0.55)
lev_pat = np.linspace(-20, 20, 21)
cf = ax.contourf(lo_eof, la_eof, pat, levels=lev_pat, cmap=CMAP_DIV,
                 extend="both", transform=PROJ)
ax.set_title("(e) EOF2 pattern (reference)", loc="left", fontweight="bold", fontsize=10)
ax.set_xticks([100, 120, 140], crs=PROJ)
ax.set_yticks([20, 30, 40, 50], crs=PROJ)
ax.xaxis.set_major_formatter(LongitudeFormatter())
ax.yaxis.set_major_formatter(LatitudeFormatter())
fig.colorbar(cf, ax=ax, orientation="vertical", pad=0.02, shrink=0.75, aspect=20)

# (f) Difference: A - B (extension minus detached)
ax = fig.add_subplot(gs[1, 1], projection=PROJ)
ax.set_extent([90, 155, 15, 55], crs=PROJ)
ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#F2F1ED")
ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="white")
ax.coastlines("50m", lw=0.55)
ax.add_feature(cfeature.BORDERS.with_scale("50m"), lw=0.25, edgecolor="#777")
diff_AB = comp_anom[0] - comp_anom[1]
dlev = np.linspace(-40, 40, 17)
cf = ax.contourf(lonv, latv, diff_AB, levels=dlev, cmap=CMAP_DIV,
                 extend="both", transform=PROJ)
ax.set_title("(f) Diff: (A) - (B)\nextension minus detached", loc="left",
             fontweight="bold", fontsize=10)
ax.set_xticks([100, 120, 140], crs=PROJ)
ax.set_yticks([20, 30, 40, 50], crs=PROJ)
ax.xaxis.set_major_formatter(LongitudeFormatter())
ax.yaxis.set_major_formatter(LatitudeFormatter())
fig.colorbar(cf, ax=ax, orientation="vertical", pad=0.02, shrink=0.75, aspect=20)

# (g) Scatter: all days, EOF2 vs VON, colored by category
ax = fig.add_subplot(gs[1, 2])
for ci, (label, cond, col) in enumerate(cats):
    ax.scatter(all_von[cond], eof2_z[cond], c=col, s=5, alpha=0.25,
              label=label.replace("\n", " "), rasterized=True)
ax.axhline(thresh_eof2, color="#999", ls=":", lw=0.8)
ax.axhline(-thresh_eof2, color="#999", ls=":", lw=0.8)
ax.axvline(von_median, color="#999", ls=":", lw=0.8)
ax.set_xlabel("VON north (deg N)")
ax.set_ylabel("EOF2 projection (SD)")
ax.set_title("(g) Daily EOF2 vs VON\n(JA 1982-2023)", loc="left",
             fontweight="bold", fontsize=10)
ax.legend(fontsize=7, frameon=True, markerscale=3, loc="upper left")
despine(ax)

# (h) Zonal-mean Z500 anomaly profile for A vs B
ax = fig.add_subplot(gs[1, 3])
# Average over 115-145E
lm = (lonv >= 115) & (lonv <= 145)
prof_A = comp_anom[0][:, lm].mean(axis=1)
prof_B = comp_anom[1][:, lm].mean(axis=1)
prof_C = comp_anom[2][:, lm].mean(axis=1)
ax.plot(prof_A, latv, color="#B22222", lw=2.5, label="A: EOF2+ & VON high")
ax.plot(prof_B, latv, color="#E07A18", lw=2.5, label="B: EOF2+ & VON low")
ax.plot(prof_C, latv, color="#2E7D32", lw=2, ls="--", label="C: EOF2- & VON high")
ax.axvline(0, color="#999", ls="--", lw=0.8)
ax.axhline(von_median, color="#999", ls=":", lw=0.8, label=f"VON median ({von_median:.0f}N)")
ax.set_xlabel("Z500 anomaly (m), 115-145E mean")
ax.set_ylabel("Latitude (deg N)")
ax.set_title("(h) Meridional profile\n(115-145E average)", loc="left",
             fontweight="bold", fontsize=10)
ax.legend(fontsize=7.5, frameon=False)
despine(ax)

fig.suptitle("Conditional composite: EOF2(+) with VON high vs low — extension or detachment?",
             fontsize=15, fontweight="bold")

# Add panel labels
panel_labels = ["(a)", "(b)", "(c)", "(d)"]
for ci in range(4):
    ax = fig.axes[ci]

for ext in ["png", "pdf"]:
    fig.savefig(f"{OUT}/analysis_EOF2_VON_conditional_composite.{ext}",
                dpi=350, bbox_inches="tight", pad_inches=0.04, facecolor="white")

print(f"\nSaved to {OUT}/analysis_EOF2_VON_conditional_composite.{{png,pdf}}")
print(f"VON median: {von_median:.1f}N")
print(f"Category counts: A={cond_A.sum()}, B={cond_B.sum()}, C={cond_C.sum()}, D={cond_D.sum()}")
print(f"Category A mean: EOF2={comp_eof2_mean[0]:+.2f}SD, VON={comp_von_mean[0]:.1f}N")
print(f"Category B mean: EOF2={comp_eof2_mean[1]:+.2f}SD, VON={comp_von_mean[1]:.1f}N")
r_all, p_all = stats.pearsonr(eof2_z[valid], all_von[valid])
print(f"Overall daily r(EOF2,VON) = {r_all:.3f} (p={p_all:.1e})")
