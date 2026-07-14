#!/usr/bin/env python3
"""VOE vs VON: NW Pacific SST spatial distribution difference.
High-VOE vs High-VON composite SST maps.
"""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import sys, glob, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
                "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap")

import numpy as np, pandas as pd, xarray as xr
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from fig_style_refined import apply_style, PROJ, despine

apply_style()
plt.rcParams.update({"font.size": 12})
G = 9.80665
Y0, Y1 = 1982, 2024
BASE = "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
DAILY = "/data1/ERA5/pressure_level/daily_1.0/000.priors"
SST_DIR = "/data1/ERA5/single_level/monthly_1.0/sea_surface_temperature"
OUT = BASE + "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY"
years = np.arange(Y0, Y1 + 1)
SAH_TH, WNP_TH = 12520, 5880


def roll(da):
    return (da.assign_coords(longitude=((da.longitude + 180) % 360) - 180)
            .sortby("longitude"))


# ============================================================
# 1. Compute annual VOE and VON
# ============================================================
print("1. Computing annual VOE/VON...", flush=True)
voe_ann = []
von_ann = []

for y in years:
    print(f"   {y}...", end="\r", flush=True)
    d = xr.open_dataset(f"{DAILY}/ERA5davg_{y}.nc")
    data = roll(d.z.sel(level=[200, 500], latitude=slice(60, 10),
                        time=slice(f"{y}-07-01", f"{y}-08-31")).load()) / G
    d.close()
    lats = data.latitude.values
    lons = data.longitude.values

    # Pentad loop
    yr_voe, yr_von = [], []
    ps = pd.Timestamp(f"{y}-07-01")
    while ps <= pd.Timestamp(f"{y}-08-26"):
        pe = ps + pd.Timedelta(days=4)
        td = pd.to_datetime(data.time.values)
        m = (td >= ps) & (td <= pe)
        if m.sum() == 0:
            ps += pd.Timedelta(days=5)
            continue
        p = data.isel(time=m).mean("time")
        z2 = p.sel(level=200).values
        z5 = p.sel(level=500).values
        overlap = (z2 >= SAH_TH) & (z5 >= WNP_TH)

        # VOE: overlap coverage in 15-33N, 105-145E
        lat_voe = (lats >= 15) & (lats <= 33)
        lon_voe = (lons >= 105) & (lons <= 145)
        ov_sub = overlap[np.ix_(lat_voe, lon_voe)]
        w = np.cos(np.deg2rad(lats[lat_voe]))[:, None]
        voe_val = float(np.sum(ov_sub * w) / np.sum(w * np.ones_like(ov_sub))) * 100
        yr_voe.append(voe_val)

        # VON: northernmost latitude of overlap in 115-145E
        lon_von = (lons >= 115) & (lons <= 145)
        ov_von = overlap[:, lon_von]
        if ov_von.any():
            rows = ov_von.any(axis=1)
            idx = np.where(rows)[0]
            # northernmost = highest latitude index
            if lats[0] > lats[-1]:  # descending
                yr_von.append(float(lats[idx[0]]))
            else:  # ascending
                yr_von.append(float(lats[idx[-1]]))
        else:
            yr_von.append(np.nan)

        ps += pd.Timedelta(days=5)

    voe_ann.append(np.nanmean(yr_voe))
    von_ann.append(np.nanmean(yr_von))

print("   Done.                    ")
voe_ann = np.array(voe_ann)
von_ann = np.array(von_ann)

# Detrend
def detrend(yr, v):
    m = np.isfinite(v)
    sl, ic, *_ = stats.linregress(yr[m], v[m])
    return v - (sl * yr + ic)

voe_dt = detrend(years, voe_ann)
von_dt = detrend(years, von_ann)
voe_z = (voe_dt - np.nanmean(voe_dt)) / np.nanstd(voe_dt, ddof=1)
von_z = (von_dt - np.nanmean(von_dt)) / np.nanstd(von_dt, ddof=1)

r_vv, p_vv = stats.pearsonr(voe_z[np.isfinite(voe_z) & np.isfinite(von_z)],
                              von_z[np.isfinite(voe_z) & np.isfinite(von_z)])
print(f"r(VOE, VON) = {r_vv:.3f} (p={p_vv:.3f})")

# ============================================================
# 2. Load JA SST
# ============================================================
print("2. Loading JA SST...", flush=True)
sst_all = []
for y in years:
    files = [f"{SST_DIR}/ERA5m_{y}{m:02d}.nc" for m in [7, 8]]
    ds_list = []
    for f in files:
        if os.path.exists(f):
            ds_list.append(roll(xr.open_dataset(f).sst.squeeze().load()))
    if ds_list:
        sst_ja = xr.concat(ds_list, dim="time").mean("time")
        sst_all.append(sst_ja.values)
    else:
        sst_all.append(np.full_like(sst_all[-1], np.nan))

sst_all = np.array(sst_all)
sst_lats = sst_ja.latitude.values
sst_lons = sst_ja.longitude.values

# SST anomaly (detrended)
sst_clim = np.nanmean(sst_all, axis=0)
sst_anom = sst_all - sst_clim
# Remove trend at each grid point
for j in range(sst_anom.shape[1]):
    for i in range(sst_anom.shape[2]):
        v = sst_anom[:, j, i]
        m = np.isfinite(v)
        if m.sum() >= 10:
            sl, ic, *_ = stats.linregress(years[m], v[m])
            sst_anom[m, j, i] = v[m] - (sl * years[m] + ic)

# ============================================================
# 3. Categories
# ============================================================
print("3. Building composites...", flush=True)
# Tercile split
voe_hi = voe_z >= np.nanpercentile(voe_z, 67)
voe_lo = voe_z <= np.nanpercentile(voe_z, 33)
von_hi = von_z >= np.nanpercentile(von_z, 67)
von_lo = von_z <= np.nanpercentile(von_z, 33)

# Pure categories (independent since r~0)
cat_voe_only = voe_hi & ~von_hi  # High VOE, not high VON
cat_von_only = von_hi & ~voe_hi  # High VON, not high VOE
cat_both = voe_hi & von_hi       # Both high

print(f"High VOE only: N={cat_voe_only.sum()} years: {years[cat_voe_only]}")
print(f"High VON only: N={cat_von_only.sum()} years: {years[cat_von_only]}")
print(f"Both high: N={cat_both.sum()} years: {years[cat_both]}")

# SST composites
comp_voe = sst_anom[cat_voe_only].mean(0)
comp_von = sst_anom[cat_von_only].mean(0)
comp_diff = comp_von - comp_voe

# Regression maps
sst_reg_voe = np.full(sst_anom.shape[1:], np.nan)
sst_reg_von = np.full(sst_anom.shape[1:], np.nan)
sst_pval_voe = np.full(sst_anom.shape[1:], np.nan)
sst_pval_von = np.full(sst_anom.shape[1:], np.nan)
for j in range(sst_anom.shape[1]):
    for i in range(sst_anom.shape[2]):
        v = sst_anom[:, j, i]
        m = np.isfinite(v) & np.isfinite(voe_z)
        if m.sum() >= 10:
            sl, ic, r, p, se = stats.linregress(voe_z[m], v[m])
            sst_reg_voe[j, i] = sl
            sst_pval_voe[j, i] = p
        m = np.isfinite(v) & np.isfinite(von_z)
        if m.sum() >= 10:
            sl, ic, r, p, se = stats.linregress(von_z[m], v[m])
            sst_reg_von[j, i] = sl
            sst_pval_von[j, i] = p

# ============================================================
# 4. NW Pacific box diagnostics
# ============================================================
print("4. NW Pacific diagnostics...", flush=True)
# Define sub-regions within NW Pacific
boxes = {
    "Tropical WP\n(5-15N, 120-160E)": ((5, 15), (120, 160)),
    "Subtropical WP\n(15-25N, 120-160E)": ((15, 25), (120, 160)),
    "Midlat NW Pac\n(25-40N, 120-160E)": ((25, 40), (120, 160)),
    "Kuroshio ext.\n(30-40N, 140-170E)": ((30, 40), (140, 170)),
    "Phil. Sea\n(10-20N, 130-150E)": ((10, 20), (130, 150)),
}

print(f"\n{'Box':30s} | {'r(VOE)':>8s}   {'p':>6s} | {'r(VON)':>8s}   {'p':>6s} | Note")
print("-" * 85)
box_r_voe = {}
box_r_von = {}
for name, ((lat0, lat1), (lon0, lon1)) in boxes.items():
    lat_m = (sst_lats >= lat0) & (sst_lats <= lat1)
    lon_m = (sst_lons >= lon0) & (sst_lons <= lon1)
    ts = np.array([np.nanmean(sst_anom[k][np.ix_(lat_m, lon_m)]) for k in range(len(years))])
    m_valid = np.isfinite(ts) & np.isfinite(voe_z); r_voe, p_voe = stats.pearsonr(ts[m_valid], voe_z[m_valid])
    m_valid2 = np.isfinite(ts) & np.isfinite(von_z); r_von, p_von = stats.pearsonr(ts[m_valid2], von_z[m_valid2])
    note = ""
    if p_voe < 0.05 and p_von >= 0.05:
        note = "VOE only"
    elif p_von < 0.05 and p_voe >= 0.05:
        note = "VON only"
    elif p_voe < 0.05 and p_von < 0.05:
        note = "BOTH"
    name_flat = name.replace("\n", " ")
    print(f"{name_flat:30s} | {r_voe:+.3f}   {p_voe:.4f} | {r_von:+.3f}   {p_von:.4f} | {note}")
    box_r_voe[name] = (r_voe, p_voe)
    box_r_von[name] = (r_von, p_von)

# ============================================================
# 5. PLOT
# ============================================================
print("\n5. Plotting...", flush=True)
fig = plt.figure(figsize=(18, 16))
gs = fig.add_gridspec(3, 2, left=0.06, right=0.94, top=0.93, bottom=0.05,
                       hspace=0.30, wspace=0.15)

CMAP_SST = mcolors.LinearSegmentedColormap.from_list("sst_div",
    ["#08306b", "#2171b5", "#6baed6", "#c6dbef", "#ffffff",
     "#ffffff", "#fee0d2", "#fc9272", "#de2d26", "#67000d"])
slev = np.linspace(-0.5, 0.5, 21)
slev_diff = np.linspace(-0.4, 0.4, 17)


def setup_sst_map(ax, extent=(-30, 180, -15, 55)):
    ax.set_extent(extent, crs=PROJ)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#E8E6E0", zorder=4)
    ax.coastlines("50m", lw=0.5, zorder=5)
    ax.set_xticks(np.arange(-20, 181, 20), crs=PROJ)
    ax.set_yticks(np.arange(-10, 51, 10), crs=PROJ)
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())


# NW Pacific sub-region boxes
def draw_boxes(ax):
    from matplotlib.patches import Rectangle
    box_specs = [
        ((120, 5), 40, 10, "#1565C0", "Trop. WP"),
        ((120, 15), 40, 10, "#E07A18", "Subtrop. WP"),
        ((120, 25), 40, 15, "#B22222", "Midlat NW Pac"),
        ((140, 30), 30, 10, "#2E7D32", "Kuroshio"),
    ]
    for (x, y), w, h, col, label in box_specs:
        ax.add_patch(Rectangle((x, y), w, h, linewidth=1.8, edgecolor=col,
                                facecolor="none", transform=PROJ, zorder=6))

# (a) SST regression on VOE
ax = fig.add_subplot(gs[0, 0], projection=PROJ)
setup_sst_map(ax)
cf = ax.contourf(sst_lons, sst_lats, sst_reg_voe, levels=slev, cmap=CMAP_SST,
                 extend="both", transform=PROJ)
sig = sst_pval_voe < 0.1
lon2d, lat2d = np.meshgrid(sst_lons, sst_lats)
ax.scatter(lon2d[sig][::3], lat2d[sig][::3], s=0.3, c="k", alpha=0.3,
           transform=PROJ, zorder=3)
draw_boxes(ax)
ax.set_title(f"(a) SST regressed on VOE (detrended)\nVOE = subtropical overlap coverage",
             loc="left", fontweight="bold", fontsize=11)
fig.colorbar(cf, ax=ax, orientation="horizontal", pad=0.06, shrink=0.7,
             aspect=25, label="K per 1 SD")

# (b) SST regression on VON
ax = fig.add_subplot(gs[0, 1], projection=PROJ)
setup_sst_map(ax)
cf = ax.contourf(sst_lons, sst_lats, sst_reg_von, levels=slev, cmap=CMAP_SST,
                 extend="both", transform=PROJ)
sig = sst_pval_von < 0.1
ax.scatter(lon2d[sig][::3], lat2d[sig][::3], s=0.3, c="k", alpha=0.3,
           transform=PROJ, zorder=3)
draw_boxes(ax)
ax.set_title(f"(b) SST regressed on VON (detrended)\nVON = overlap northernmost latitude",
             loc="left", fontweight="bold", fontsize=11)
fig.colorbar(cf, ax=ax, orientation="horizontal", pad=0.06, shrink=0.7,
             aspect=25, label="K per 1 SD")

# (c) Composite: High VOE only
ax = fig.add_subplot(gs[1, 0], projection=PROJ)
setup_sst_map(ax)
cf = ax.contourf(sst_lons, sst_lats, comp_voe, levels=slev, cmap=CMAP_SST,
                 extend="both", transform=PROJ)
draw_boxes(ax)
ax.set_title(f"(c) SST composite: High VOE only (N={cat_voe_only.sum()})\n"
             f"Years: {', '.join(map(str, years[cat_voe_only]))}",
             loc="left", fontweight="bold", fontsize=10)
fig.colorbar(cf, ax=ax, orientation="horizontal", pad=0.06, shrink=0.7,
             aspect=25, label="SST anomaly (K)")

# (d) Composite: High VON only
ax = fig.add_subplot(gs[1, 1], projection=PROJ)
setup_sst_map(ax)
cf = ax.contourf(sst_lons, sst_lats, comp_von, levels=slev, cmap=CMAP_SST,
                 extend="both", transform=PROJ)
draw_boxes(ax)
ax.set_title(f"(d) SST composite: High VON only (N={cat_von_only.sum()})\n"
             f"Years: {', '.join(map(str, years[cat_von_only]))}",
             loc="left", fontweight="bold", fontsize=10)
fig.colorbar(cf, ax=ax, orientation="horizontal", pad=0.06, shrink=0.7,
             aspect=25, label="SST anomaly (K)")

# (e) Difference: VON minus VOE composites
ax = fig.add_subplot(gs[2, 0], projection=PROJ)
setup_sst_map(ax)
cf = ax.contourf(sst_lons, sst_lats, comp_diff, levels=slev_diff, cmap=CMAP_SST,
                 extend="both", transform=PROJ)
draw_boxes(ax)
ax.set_title("(e) SST difference: High VON minus High VOE\n"
             "(where NW Pacific SST warming differs)",
             loc="left", fontweight="bold", fontsize=10)
fig.colorbar(cf, ax=ax, orientation="horizontal", pad=0.06, shrink=0.7,
             aspect=25, label="SST difference (K)")

# (f) Box correlations bar chart
ax = fig.add_subplot(gs[2, 1])
box_names_short = ["Trop. WP\n5-15N", "Subtrop. WP\n15-25N", "Midlat NWP\n25-40N",
                    "Kuroshio\n30-40N", "Phil. Sea\n10-20N"]
x = np.arange(len(boxes))
width = 0.35
keys = list(boxes.keys())
r_voe_vals = [box_r_voe[k][0] for k in keys]
r_von_vals = [box_r_von[k][0] for k in keys]
p_voe_vals = [box_r_voe[k][1] for k in keys]
p_von_vals = [box_r_von[k][1] for k in keys]

bars1 = ax.bar(x - width / 2, r_voe_vals, width, color="#E07A18", alpha=0.7,
               label="vs VOE", edgecolor="#333", lw=0.8)
bars2 = ax.bar(x + width / 2, r_von_vals, width, color="#1565C0", alpha=0.7,
               label="vs VON", edgecolor="#333", lw=0.8)

# Significance markers
for i, (pv, pn) in enumerate(zip(p_voe_vals, p_von_vals)):
    if pv < 0.05:
        ax.text(i - width / 2, r_voe_vals[i] + 0.02, "*", ha="center",
                fontsize=14, fontweight="bold", color="#E07A18")
    if pn < 0.05:
        ax.text(i + width / 2, r_von_vals[i] + 0.02, "*", ha="center",
                fontsize=14, fontweight="bold", color="#1565C0")

ax.set_xticks(x)
ax.set_xticklabels(box_names_short, fontsize=9)
ax.set_ylabel("Correlation (detrended)")
ax.axhline(0, color="#999", ls="--", lw=0.8)
ax.set_title("(f) SST box correlations: VOE vs VON\n(* p<0.05)", loc="left",
             fontweight="bold", fontsize=10)
ax.legend(fontsize=10, frameon=True)
despine(ax)

fig.suptitle("NW Pacific SST spatial distribution: VOE (east-west overlap) vs VON (northward extension)",
             fontsize=15, fontweight="bold", y=0.97)

for ext in ["png", "pdf"]:
    fig.savefig(f"{OUT}/analysis_VOE_VON_SST_spatial.{ext}",
                dpi=350, bbox_inches="tight", pad_inches=0.04, facecolor="white")
print(f"\nSaved to {OUT}/analysis_VOE_VON_SST_spatial.{{png,pdf}}")
