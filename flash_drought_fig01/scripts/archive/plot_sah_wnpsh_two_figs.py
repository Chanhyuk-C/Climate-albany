#!/usr/bin/env python3
"""Two standalone figures from Fig3 (a)(b):
  Figure 1: SAH + WNPSH boundary contours combined on one map
  Figure 2: SAH + WNPSH core positions as scatter (year-colored)
"""
import os
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'

import sys, warnings, glob
warnings.filterwarnings('ignore')
sys.path.insert(0, "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
                "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap")

import numpy as np, xarray as xr
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.cm as cm
from matplotlib.lines import Line2D
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from fig_style_refined import apply_style, PROJ

apply_style()
plt.rcParams.update({"font.size": 14, "axes.labelsize": 14, "axes.titlesize": 15,
                     "xtick.labelsize": 13, "ytick.labelsize": 13})

G = 9.80665; Y0, Y1 = 1982, 2024
DAILY = "/data1/ERA5/pressure_level/daily_1.0/000.priors"
DAILY_GPH = "/data1/ERA5/pressure_level/daily_1.0/geopotential"
OUT = "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought/004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY"
years = np.arange(Y0, Y1 + 1); nt = len(years)
EXT = [70, 165, 10, 55]

cmap_yr = mcolors.LinearSegmentedColormap.from_list(
    "yr", ["#2166ac", "#92c5de", "#f7f7f7", "#f4a582", "#b2182b"], N=256)
norm_yr = mcolors.TwoSlopeNorm(vmin=Y0, vcenter=2002, vmax=Y1)


def roll_lon(da):
    return da.assign_coords(longitude=((da.longitude + 180) % 360) - 180).sortby("longitude").sel(longitude=slice(-40, 180))


def setup(ax):
    ax.set_extent(EXT, crs=PROJ)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#F5F4F0")
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#f0f4f8")
    ax.coastlines("50m", lw=0.7, color="k", zorder=5)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), lw=0.35, edgecolor="k", zorder=5)
    ax.set_xticks(np.arange(75, 165, 15), crs=PROJ)
    ax.set_yticks([15, 25, 35, 45], crs=PROJ)
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(labelsize=11, length=3, width=0.6)


# ============================================================
# 1. Load data
# ============================================================
print("Loading data...", flush=True)
z200_all, z500_all = [], []
for year in years:
    if year <= 2024:
        ds = xr.open_dataset(f"{DAILY}/ERA5davg_{year}.nc")
        z200 = roll_lon((ds.z.sel(level=200, time=slice(f"{year}-07-01", f"{year}-08-31")) / G).load()).mean("time")
        z500 = roll_lon((ds.z.sel(level=500, time=slice(f"{year}-07-01", f"{year}-08-31")) / G).load()).mean("time")
        ds.close()
    else:
        files = sorted(glob.glob(f"{DAILY_GPH}/ERA5d_{year}07*.nc") +
                       glob.glob(f"{DAILY_GPH}/ERA5d_{year}08*.nc"))
        zz = [roll_lon((xr.open_dataset(f).z / G).sel(latitude=slice(60, 5)).squeeze().load()) for f in files]
        merged = xr.concat(zz, dim="time")
        z200 = merged.sel(level=200).mean("time")
        z500 = merged.sel(level=500).mean("time")
    z200_all.append(z200.values.astype(np.float64))
    z500_all.append(z500.values.astype(np.float64))
    print(f"  {year}", end=" ", flush=True)
print()

ld = z200.latitude.values; lo = z200.longitude.values
z200_all = np.array(z200_all); z500_all = np.array(z500_all)

# 5-year running mean
z200_rm = np.full_like(z200_all, np.nan)
z500_rm = np.full_like(z500_all, np.nan)
for i in range(nt):
    i0, i1 = max(0, i - 2), min(nt, i + 3)
    z200_rm[i] = np.nanmean(z200_all[i0:i1], axis=0)
    z500_rm[i] = np.nanmean(z500_all[i0:i1], axis=0)

# ============================================================
# 2. Figure 1: Combined boundary contours
# ============================================================
print("Plotting Figure 1: combined boundaries...", flush=True)
fig1, ax1 = plt.subplots(1, 1, figsize=(14, 8), subplot_kw={"projection": PROJ})
setup(ax1)

for i, year in enumerate(years):
    c = cmap_yr(norm_yr(year))
    if not np.isnan(z200_rm[i]).all():
        try: ax1.contour(lo, ld, z200_rm[i], levels=[12480], colors=[c],
                         linewidths=1.2, transform=PROJ, zorder=3 + i * 0.01)
        except: pass
    if not np.isnan(z500_rm[i]).all():
        try: ax1.contour(lo, ld, z500_rm[i], levels=[5880], colors=[c],
                         linewidths=1.2, linestyles="--", transform=PROJ, zorder=3 + i * 0.01)
        except: pass

ax1.contour(lo, ld, z200_all.mean(0), levels=[12480], colors=["#E07A18"],
            linewidths=3.5, transform=PROJ, zorder=8)
ax1.contour(lo, ld, z500_all.mean(0), levels=[5880], colors=["#6A3D9A"],
            linewidths=3.5, linestyles="--", transform=PROJ, zorder=8)
ax1.plot([70, 165], [33, 33], color="#333", lw=1, ls=":", transform=PROJ, zorder=7)

ax1.legend(handles=[
    Line2D([0], [0], color="#E07A18", lw=3.5, label="SAH clim (Z200=12480)"),
    Line2D([0], [0], color="#6A3D9A", lw=3.5, ls="--", label="WNPSH clim (Z500=5880)"),
    Line2D([0], [0], color=cmap_yr(0.0), lw=1.5, label=f"{Y0} (solid=SAH, dash=WNPSH)"),
    Line2D([0], [0], color=cmap_yr(1.0), lw=2, label=f"{Y1}"),
], loc="upper left", fontsize=12, frameon=True, framealpha=0.9)

ax1.set_title("SAH (Z200=12480, solid) + WNPSH (Z500=5880, dashed)",
              loc="left", fontweight="bold", fontsize=15)

sm1 = cm.ScalarMappable(cmap=cmap_yr, norm=norm_yr); sm1.set_array([])
cb1 = fig1.colorbar(sm1, ax=ax1, orientation="horizontal", pad=0.06, shrink=0.5, aspect=30)
cb1.set_label("Year", fontsize=13); cb1.set_ticks(np.arange(1985, 2030, 5))

for ext in ["png", "pdf"]:
    fig1.savefig(f"{OUT}/SAH_WNPSH_combined_boundary.{ext}",
                 dpi=450, bbox_inches="tight", pad_inches=0.04, facecolor="white")
print("Saved: SAH_WNPSH_combined_boundary")
plt.close(fig1)

# ============================================================
# 3. Figure 2: Core scatter (year-colored)
# ============================================================
print("Plotting Figure 2: core scatter...", flush=True)
fig2, ax2 = plt.subplots(1, 1, figsize=(14, 8), subplot_kw={"projection": PROJ})
setup(ax2)

sah_dom_lat = (ld >= 20) & (ld <= 45)
sah_dom_lon = (lo >= 60) & (lo <= 140)
wnp_dom_lat = (ld >= 15) & (ld <= 45)
wnp_dom_lon = (lo >= 100) & (lo <= 165)

sah_clat, sah_clon, wnp_clat, wnp_clon = [], [], [], []
for i in range(nt):
    z2 = z200_all[i][np.ix_(sah_dom_lat, sah_dom_lon)]
    if np.isnan(z2).all():
        sah_clat.append(np.nan); sah_clon.append(np.nan)
    else:
        mx = np.unravel_index(np.nanargmax(z2), z2.shape)
        sah_clat.append(float(ld[sah_dom_lat][mx[0]]))
        sah_clon.append(float(lo[sah_dom_lon][mx[1]]))

    z5 = z500_all[i][np.ix_(wnp_dom_lat, wnp_dom_lon)]
    if np.isnan(z5).all():
        wnp_clat.append(np.nan); wnp_clon.append(np.nan)
    else:
        mx2 = np.unravel_index(np.nanargmax(z5), z5.shape)
        wnp_clat.append(float(ld[wnp_dom_lat][mx2[0]]))
        wnp_clon.append(float(lo[wnp_dom_lon][mx2[1]]))

sah_clat = np.array(sah_clat); sah_clon = np.array(sah_clon)
wnp_clat = np.array(wnp_clat); wnp_clon = np.array(wnp_clon)

# Climatology contours (background)
ax2.contour(lo, ld, z200_all.mean(0), levels=[12480], colors=["#E07A18"],
            linewidths=2.5, alpha=0.4, transform=PROJ, zorder=3)
ax2.contour(lo, ld, z500_all.mean(0), levels=[5880], colors=["#6A3D9A"],
            linewidths=2.5, linestyles="--", alpha=0.4, transform=PROJ, zorder=3)

# SAH cores (triangle)
m_s = np.isfinite(sah_clat)
ax2.scatter(sah_clon[m_s], sah_clat[m_s], c=years[m_s], cmap=cmap_yr, norm=norm_yr,
            s=130, marker="^", edgecolors="#333", lw=1, transform=PROJ, zorder=6)

# WNPSH cores (circle)
m_w = np.isfinite(wnp_clat)
ax2.scatter(wnp_clon[m_w], wnp_clat[m_w], c=years[m_w], cmap=cmap_yr, norm=norm_yr,
            s=130, marker="o", edgecolors="#333", lw=1, transform=PROJ, zorder=6)

# Trend arrows
mid = nt // 2
se = (np.nanmean(sah_clon[:mid]), np.nanmean(sah_clat[:mid]))
sl = (np.nanmean(sah_clon[mid:]), np.nanmean(sah_clat[mid:]))
we = (np.nanmean(wnp_clon[:mid]), np.nanmean(wnp_clat[:mid]))
wl = (np.nanmean(wnp_clon[mid:]), np.nanmean(wnp_clat[mid:]))

ax2.annotate("", xy=sl, xytext=se,
             arrowprops=dict(arrowstyle="-|>", color="#E07A18", lw=4),
             transform=PROJ, zorder=8)
ax2.annotate("", xy=wl, xytext=we,
             arrowprops=dict(arrowstyle="-|>", color="#6A3D9A", lw=4),
             transform=PROJ, zorder=8)

ax2.plot([70, 165], [33, 33], color="#333", lw=1, ls=":", transform=PROJ, zorder=4)

ax2.legend(handles=[
    Line2D([0], [0], marker="^", color="w", markerfacecolor="#E07A18",
           markersize=12, markeredgecolor="#333", label="SAH core (Z200 max)"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor="#6A3D9A",
           markersize=12, markeredgecolor="#333", label="WNPSH core (Z500 max)"),
    Line2D([0], [0], color="#E07A18", lw=4,
           label=f"SAH shift: {sl[0]-se[0]:+.1f}°E, {sl[1]-se[1]:+.1f}°N"),
    Line2D([0], [0], color="#6A3D9A", lw=4,
           label=f"WNPSH shift: {wl[0]-we[0]:+.1f}°E, {wl[1]-we[1]:+.1f}°N"),
], loc="upper left", fontsize=12, frameon=True, framealpha=0.9)

ax2.set_title("SAH + WNPSH core migration (blue=early → red=recent)",
              loc="left", fontweight="bold", fontsize=15)

sm2 = cm.ScalarMappable(cmap=cmap_yr, norm=norm_yr); sm2.set_array([])
cb2 = fig2.colorbar(sm2, ax=ax2, orientation="horizontal", pad=0.06, shrink=0.5, aspect=30)
cb2.set_label("Year", fontsize=13); cb2.set_ticks(np.arange(1985, 2030, 5))

for ext in ["png", "pdf"]:
    fig2.savefig(f"{OUT}/SAH_WNPSH_core_scatter.{ext}",
                 dpi=450, bbox_inches="tight", pad_inches=0.04, facecolor="white")
print("Saved: SAH_WNPSH_core_scatter")

print(f"\nSAH core: early ({se[0]:.1f}E, {se[1]:.1f}N) → late ({sl[0]:.1f}E, {sl[1]:.1f}N) shift: {sl[0]-se[0]:+.1f}E, {sl[1]-se[1]:+.1f}N")
print(f"WNPSH core: early ({we[0]:.1f}E, {we[1]:.1f}N) → late ({wl[0]:.1f}E, {wl[1]:.1f}N) shift: {wl[0]-we[0]:+.1f}E, {wl[1]-we[1]:+.1f}N")
