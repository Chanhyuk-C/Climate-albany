#!/usr/bin/env python3
"""Publication figure: NW Pacific SST spatial distribution controls
VOE (east-west overlap) vs VON (northward extension).
Tropical WP → WNPSH westward (VOE) vs Midlat WP → WNPSH northward (VON).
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
import matplotlib.patheffects as mpe
import matplotlib.colors as mcolors

from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.lines import Line2D
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from fig_style_refined import apply_style, CMAP_DIV, PROJ, despine

apply_style()
plt.rcParams.update({"font.size": 13, "axes.titlesize": 14,
                     "xtick.labelsize": 12, "ytick.labelsize": 12})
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


def detrend_ts(yr, v):
    m = np.isfinite(v)
    if m.sum() < 3: return v
    sl, ic, *_ = stats.linregress(yr[m], v[m])
    return v - (sl * yr + ic)


# ============================================================
# 1. Compute annual VOE, VON
# ============================================================
print("1. Computing VOE/VON + circulation composites...", flush=True)
voe_ann, von_ann = [], []
# Also store JA-mean Z500 and Z200 for circulation composites
z5_ann, z2_ann = [], []

for y in years:
    print(f"   {y}...", end="\r", flush=True)
    d = xr.open_dataset(f"{DAILY}/ERA5davg_{y}.nc")
    data = roll(d.z.sel(level=[200, 500], latitude=slice(60, 5),
                        time=slice(f"{y}-07-01", f"{y}-08-31")).load()) / G
    d.close()
    lats = data.latitude.values
    lons = data.longitude.values

    # JA mean Z500 and Z200 for composites
    z5_ann.append(data.sel(level=500).mean("time").values.astype(np.float64))
    z2_ann.append(data.sel(level=200).mean("time").values.astype(np.float64))

    yr_voe, yr_von = [], []
    ps = pd.Timestamp(f"{y}-07-01")
    while ps <= pd.Timestamp(f"{y}-08-26"):
        pe = ps + pd.Timedelta(days=4)
        td = pd.to_datetime(data.time.values)
        m = (td >= ps) & (td <= pe)
        if m.sum() == 0:
            ps += pd.Timedelta(days=5); continue
        p = data.isel(time=m).mean("time")
        z2 = p.sel(level=200).values
        z5 = p.sel(level=500).values
        overlap = (z2 >= SAH_TH) & (z5 >= WNP_TH)

        # VOE
        lat_voe = (lats >= 15) & (lats <= 33)
        lon_voe = (lons >= 105) & (lons <= 145)
        ov_sub = overlap[np.ix_(lat_voe, lon_voe)]
        w = np.cos(np.deg2rad(lats[lat_voe]))[:, None]
        yr_voe.append(float(np.sum(ov_sub * w) / np.sum(w * np.ones_like(ov_sub))) * 100)

        # VON
        lon_von = (lons >= 115) & (lons <= 145)
        ov_von = overlap[:, lon_von]
        if ov_von.any():
            rows = ov_von.any(axis=1)
            idx = np.where(rows)[0]
            yr_von.append(float(lats[idx[0]] if lats[0] > lats[-1] else lats[idx[-1]]))
        else:
            yr_von.append(np.nan)
        ps += pd.Timedelta(days=5)

    voe_ann.append(np.nanmean(yr_voe))
    von_ann.append(np.nanmean(yr_von))

print("   Done.                    ")
voe_ann = np.array(voe_ann)
von_ann = np.array(von_ann)
z5_ann = np.array(z5_ann)
z2_ann = np.array(z2_ann)

voe_dt = detrend_ts(years, voe_ann)
von_dt = detrend_ts(years, von_ann)
voe_z = (voe_dt - np.nanmean(voe_dt)) / np.nanstd(voe_dt, ddof=1)
von_z = (von_dt - np.nanmean(von_dt)) / np.nanstd(von_dt, ddof=1)

# ============================================================
# 2. Load JA SST
# ============================================================
print("2. Loading SST...", flush=True)
sst_all = []
for y in years:
    ds_list = []
    for mo in [7, 8]:
        f = f"{SST_DIR}/ERA5m_{y}{mo:02d}.nc"
        if os.path.exists(f):
            ds_list.append(roll(xr.open_dataset(f).sst.squeeze().load()))
    sst_all.append(xr.concat(ds_list, dim="time").mean("time").values)
sst_all = np.array(sst_all)
sst_lats = ds_list[0].latitude.values
sst_lons = ds_list[0].longitude.values

# Detrend SST
sst_clim = np.nanmean(sst_all, axis=0)
sst_anom = sst_all - sst_clim
for j in range(sst_anom.shape[1]):
    for i in range(sst_anom.shape[2]):
        v = sst_anom[:, j, i]
        m = np.isfinite(v)
        if m.sum() >= 10:
            sl, *_ = stats.linregress(years[m], v[m])
            sst_anom[m, j, i] = v[m] - sl * years[m] - (stats.linregress(years[m], v[m]).intercept)

# SST regression maps
sst_reg_voe = np.full(sst_anom.shape[1:], np.nan)
sst_reg_von = np.full(sst_anom.shape[1:], np.nan)
sst_pval_voe = np.ones(sst_anom.shape[1:])
sst_pval_von = np.ones(sst_anom.shape[1:])
for j in range(sst_anom.shape[1]):
    for i in range(sst_anom.shape[2]):
        v = sst_anom[:, j, i]
        m = np.isfinite(v) & np.isfinite(voe_z)
        if m.sum() >= 10:
            r = stats.linregress(voe_z[m], v[m])
            sst_reg_voe[j, i] = r.slope
            sst_pval_voe[j, i] = r.pvalue
        m2 = np.isfinite(v) & np.isfinite(von_z)
        if m2.sum() >= 10:
            r = stats.linregress(von_z[m2], v[m2])
            sst_reg_von[j, i] = r.slope
            sst_pval_von[j, i] = r.pvalue

# ============================================================
# 3. Categories + circulation composites
# ============================================================
print("3. Building composites...", flush=True)
voe_hi = voe_z >= np.nanpercentile(voe_z, 67)
von_hi = von_z >= np.nanpercentile(von_z, 67)
cat_voe_only = voe_hi & ~von_hi
cat_von_only = von_hi & ~voe_hi

# Z500, Z200 anomalies
z5_clim = z5_ann.mean(0)
z2_clim = z2_ann.mean(0)
z5_anom = z5_ann - z5_clim
z2_anom = z2_ann - z2_clim

comp_z5_voe = z5_anom[cat_voe_only].mean(0)
comp_z5_von = z5_anom[cat_von_only].mean(0)
comp_z5_abs_voe = z5_ann[cat_voe_only].mean(0)
comp_z5_abs_von = z5_ann[cat_von_only].mean(0)
comp_z2_abs_voe = z2_ann[cat_voe_only].mean(0)
comp_z2_abs_von = z2_ann[cat_von_only].mean(0)

# Sub-region correlations
boxes = {
    "Trop. WP\n(5-15°N)": ((5, 15), (120, 160)),
    "Subtrop. WP\n(15-25°N)": ((15, 25), (120, 160)),
    "Midlat NWP\n(25-40°N)": ((25, 40), (120, 160)),
    "Kuroshio\n(30-40°N)": ((30, 40), (140, 170)),
    "Phil. Sea\n(10-20°N)": ((10, 20), (130, 150)),
}
box_r = {}
for name, ((lat0, lat1), (lon0, lon1)) in boxes.items():
    lat_m = (sst_lats >= lat0) & (sst_lats <= lat1)
    lon_m = (sst_lons >= lon0) & (sst_lons <= lon1)
    ts = np.array([np.nanmean(sst_anom[k][np.ix_(lat_m, lon_m)]) for k in range(len(years))])
    mv = np.isfinite(ts) & np.isfinite(voe_z)
    mn = np.isfinite(ts) & np.isfinite(von_z)
    box_r[name] = {
        "voe": stats.pearsonr(ts[mv], voe_z[mv]),
        "von": stats.pearsonr(ts[mn], von_z[mn]),
    }

# ============================================================
# 4. PLOT
# ============================================================
print("4. Plotting...", flush=True)
fig = plt.figure(figsize=(17, 17.5))
gs = fig.add_gridspec(3, 2, left=0.06, right=0.95, top=0.94, bottom=0.04,
                       hspace=0.28, wspace=0.20,
                       height_ratios=[1, 1, 0.85])

CMAP_SST = mcolors.LinearSegmentedColormap.from_list("sst",
    ["#08306b", "#2171b5", "#6baed6", "#c6dbef", "#ffffff",
     "#ffffff", "#fee0d2", "#fc9272", "#de2d26", "#67000d"])
slev = np.linspace(-0.4, 0.4, 17)


def setup_sst_map(ax, extent=(40, 180, -10, 50)):
    ax.set_extent(extent, crs=PROJ)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#E8E6E0", zorder=4)
    ax.coastlines("50m", lw=0.6, zorder=5)
    ax.set_xticks(np.arange(60, 181, 20), crs=PROJ)
    ax.set_yticks(np.arange(0, 51, 10), crs=PROJ)
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())


def draw_sst_boxes(ax):
    box_specs = [
        ((120, 5), 40, 10, "#1565C0", "Trop. WP"),
        ((120, 15), 40, 10, "#E07A18", "Subtrop. WP"),
        ((120, 25), 40, 15, "#B22222", "Midlat NWP"),
    ]
    for (x, y), w, h, col, label in box_specs:
        ax.add_patch(Rectangle((x, y), w, h, linewidth=2, edgecolor=col,
                                facecolor="none", transform=PROJ, zorder=6, ls="--"))
        ax.text(x + w / 2, y + h + 1.5, label, fontsize=9, fontweight="bold",
                color=col, ha="center", transform=PROJ, zorder=7,
                path_effects=[mpe.withStroke(linewidth=2.5, foreground="white")])


def setup_circ_map(ax, extent=(85, 160, 10, 55)):
    ax.set_extent(extent, crs=PROJ)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#F2F1ED")
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="white")
    ax.coastlines("50m", lw=0.55)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), lw=0.25, edgecolor="#777")
    ax.set_xticks([90, 110, 130, 150], crs=PROJ)
    ax.set_yticks([15, 25, 35, 45], crs=PROJ)
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())


sst_lon2d, sst_lat2d = np.meshgrid(sst_lons, sst_lats)

# ---- (a) SST regressed on VOE ----
ax = fig.add_subplot(gs[0, 0], projection=PROJ)
setup_sst_map(ax)
cf = ax.contourf(sst_lons, sst_lats, sst_reg_voe, levels=slev, cmap=CMAP_SST,
                 extend="both", transform=PROJ)
sig = sst_pval_voe < 0.1
ax.scatter(sst_lon2d[sig][::2], sst_lat2d[sig][::2], s=0.4, c="k", alpha=0.3,
           transform=PROJ, zorder=3)
draw_sst_boxes(ax)
# Arrow showing "westward expansion"
ax.annotate("", xy=(105, 25), xytext=(130, 25),
            arrowprops=dict(arrowstyle="-|>", color="#E07A18", lw=3.5),
            transform=PROJ, zorder=8)
ax.text(118, 22, "WNPSH\nwestward", fontsize=10, fontweight="bold", color="#E07A18",
        ha="center", transform=PROJ, zorder=8,
        path_effects=[mpe.withStroke(linewidth=2.5, foreground="white")])
ax.set_title("(a) SST → VOE (east-west overlap)\nSubtropical WP warming drives WNPSH westward",
             loc="left", fontweight="bold")
fig.colorbar(cf, ax=ax, orientation="horizontal", pad=0.06, shrink=0.75,
             aspect=28, label="SST regression (K per 1 SD)")

# ---- (b) SST regressed on VON ----
ax = fig.add_subplot(gs[0, 1], projection=PROJ)
setup_sst_map(ax)
cf = ax.contourf(sst_lons, sst_lats, sst_reg_von, levels=slev, cmap=CMAP_SST,
                 extend="both", transform=PROJ)
sig = sst_pval_von < 0.1
ax.scatter(sst_lon2d[sig][::2], sst_lat2d[sig][::2], s=0.4, c="k", alpha=0.3,
           transform=PROJ, zorder=3)
draw_sst_boxes(ax)
# Arrow showing "northward expansion"
ax.annotate("", xy=(130, 42), xytext=(130, 28),
            arrowprops=dict(arrowstyle="-|>", color="#B22222", lw=3.5),
            transform=PROJ, zorder=8)
ax.text(135, 35, "WNPSH\nnorthward", fontsize=10, fontweight="bold", color="#B22222",
        ha="left", transform=PROJ, zorder=8,
        path_effects=[mpe.withStroke(linewidth=2.5, foreground="white")])
ax.set_title("(b) SST → VON (northward extension)\nMidlat/Kuroshio warming drives WNPSH northward",
             loc="left", fontweight="bold")
fig.colorbar(cf, ax=ax, orientation="horizontal", pad=0.06, shrink=0.75,
             aspect=28, label="SST regression (K per 1 SD)")

# ---- (c) VOE-only circulation composite ----
ax = fig.add_subplot(gs[1, 0], projection=PROJ)
setup_circ_map(ax)
zlev = np.linspace(-30, 30, 13)
cf = ax.contourf(lons, lats, comp_z5_voe, levels=zlev, cmap=CMAP_DIV,
                 extend="both", transform=PROJ)
# SAH and WNPSH boundaries: clim (dashed) and composite (solid)
ax.contour(lons, lats, gaussian_filter(z5_clim, 1.5), levels=[WNP_TH],
           colors="#6A3D9A", linewidths=1.3, linestyles="--", transform=PROJ)
ax.contour(lons, lats, gaussian_filter(comp_z5_abs_voe, 1.5), levels=[WNP_TH],
           colors="#6A3D9A", linewidths=2.5, transform=PROJ)
ax.contour(lons, lats, gaussian_filter(z2_clim, 1.5), levels=[SAH_TH],
           colors="#E07A18", linewidths=1.3, linestyles="--", transform=PROJ)
ax.contour(lons, lats, gaussian_filter(comp_z2_abs_voe, 1.5), levels=[SAH_TH],
           colors="#E07A18", linewidths=2.5, transform=PROJ)
# Overlap hatching
ov = (comp_z2_abs_voe >= SAH_TH) & (comp_z5_abs_voe >= WNP_TH)
if ov.any():
    ax.contourf(lons, lats, ov.astype(float), levels=[0.5, 1.5],
                colors="none", hatches=["////"], transform=PROJ)
# VOE domain box
ax.add_patch(Rectangle((105, 15), 40, 18, linewidth=2.5, edgecolor="#E07A18",
                        facecolor="none", transform=PROJ, zorder=6))
ax.text(125, 12, "VOE domain", fontsize=10, fontweight="bold", color="#E07A18",
        ha="center", transform=PROJ,
        path_effects=[mpe.withStroke(linewidth=2.5, foreground="white")])
ax.legend(handles=[
    Line2D([0], [0], color="#6A3D9A", lw=2.3, label="WNPSH (Z500=5880)"),
    Line2D([0], [0], color="#E07A18", lw=2.3, label="SAH (Z200=12520)"),
    Line2D([0], [0], color="#555", lw=1.2, ls="--", label="Climatology"),
], loc="upper left", fontsize=8, frameon=True, framealpha=0.9)
ax.set_title(f"(c) High VOE only (N={cat_voe_only.sum()}): east-west convergence\n"
             f"Z500 anomaly + SAH/WNPSH boundaries",
             loc="left", fontweight="bold")
fig.colorbar(cf, ax=ax, orientation="horizontal", pad=0.06, shrink=0.75,
             aspect=28, label="Z500 anomaly (m)")

# ---- (d) VON-only circulation composite ----
ax = fig.add_subplot(gs[1, 1], projection=PROJ)
setup_circ_map(ax)
cf = ax.contourf(lons, lats, comp_z5_von, levels=zlev, cmap=CMAP_DIV,
                 extend="both", transform=PROJ)
ax.contour(lons, lats, gaussian_filter(z5_clim, 1.5), levels=[WNP_TH],
           colors="#6A3D9A", linewidths=1.3, linestyles="--", transform=PROJ)
ax.contour(lons, lats, gaussian_filter(comp_z5_abs_von, 1.5), levels=[WNP_TH],
           colors="#6A3D9A", linewidths=2.5, transform=PROJ)
ax.contour(lons, lats, gaussian_filter(z2_clim, 1.5), levels=[SAH_TH],
           colors="#E07A18", linewidths=1.3, linestyles="--", transform=PROJ)
ax.contour(lons, lats, gaussian_filter(comp_z2_abs_von, 1.5), levels=[SAH_TH],
           colors="#E07A18", linewidths=2.5, transform=PROJ)
ov = (comp_z2_abs_von >= SAH_TH) & (comp_z5_abs_von >= WNP_TH)
if ov.any():
    ax.contourf(lons, lats, ov.astype(float), levels=[0.5, 1.5],
                colors="none", hatches=["////"], transform=PROJ)
# VON corridor
ax.add_patch(Rectangle((115, 15), 30, 35, linewidth=2.5, edgecolor="#B22222",
                        facecolor="none", transform=PROJ, zorder=6))
ax.text(130, 12, "VON corridor", fontsize=10, fontweight="bold", color="#B22222",
        ha="center", transform=PROJ,
        path_effects=[mpe.withStroke(linewidth=2.5, foreground="white")])
ax.legend(handles=[
    Line2D([0], [0], color="#6A3D9A", lw=2.3, label="WNPSH (Z500=5880)"),
    Line2D([0], [0], color="#E07A18", lw=2.3, label="SAH (Z200=12520)"),
    Line2D([0], [0], color="#555", lw=1.2, ls="--", label="Climatology"),
], loc="upper left", fontsize=8, frameon=True, framealpha=0.9)
ax.set_title(f"(d) High VON only (N={cat_von_only.sum()}): northward expansion\n"
             f"Z500 anomaly + SAH/WNPSH boundaries",
             loc="left", fontweight="bold")
fig.colorbar(cf, ax=ax, orientation="horizontal", pad=0.06, shrink=0.75,
             aspect=28, label="Z500 anomaly (m)")

# ---- (e) Sub-region SST bar chart ----
ax = fig.add_subplot(gs[2, 0])
x = np.arange(len(boxes))
width = 0.35
keys = list(boxes.keys())
r_voe_vals = [box_r[k]["voe"][0] for k in keys]
r_von_vals = [box_r[k]["von"][0] for k in keys]
p_voe_vals = [box_r[k]["voe"][1] for k in keys]
p_von_vals = [box_r[k]["von"][1] for k in keys]

bars1 = ax.bar(x - width / 2, r_voe_vals, width, color="#E07A18", alpha=0.7,
               label="vs VOE (east-west)", edgecolor="#333", lw=0.8)
bars2 = ax.bar(x + width / 2, r_von_vals, width, color="#B22222", alpha=0.7,
               label="vs VON (northward)", edgecolor="#333", lw=0.8)

for i in range(len(keys)):
    if p_voe_vals[i] < 0.05:
        ax.text(i - width / 2, r_voe_vals[i] + 0.02 * np.sign(r_voe_vals[i]),
                "**" if p_voe_vals[i] < 0.01 else "*",
                ha="center", fontsize=13, fontweight="bold", color="#E07A18")
    if p_von_vals[i] < 0.05:
        ax.text(i + width / 2, r_von_vals[i] + 0.02 * np.sign(r_von_vals[i]),
                "**" if p_von_vals[i] < 0.01 else "*",
                ha="center", fontsize=13, fontweight="bold", color="#B22222")

ax.set_xticks(x)
ax.set_xticklabels([k for k in keys], fontsize=10)
ax.set_ylabel("Correlation (detrended)", fontsize=12)
ax.axhline(0, color="#999", ls="--", lw=0.8)
ax.set_ylim(-0.2, 0.65)
ax.set_title("(e) NW Pacific sub-region SST correlations\n(* p<0.05, ** p<0.01)",
             loc="left", fontweight="bold")
ax.legend(fontsize=10, frameon=True, loc="upper left")
despine(ax)

# ---- (f) Pathway schematic ----
ax = fig.add_subplot(gs[2, 1])
ax.set_xlim(0, 10)
ax.set_ylim(0, 8)
ax.axis("off")

# VOE pathway (top)
ax.text(1.5, 7, "Subtropical WP\nSST warming\n(15-25°N)", fontsize=11, fontweight="bold",
        va="center", ha="center",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#FFE0B2", edgecolor="#E07A18", lw=2.5))
ax.annotate("", xy=(4.2, 7), xytext=(2.8, 7),
            arrowprops=dict(arrowstyle="-|>", color="#E07A18", lw=3))
ax.text(5.2, 7, "WNPSH\nwestward\nextension", fontsize=10, fontweight="bold",
        va="center", ha="center", color="#E07A18")
ax.annotate("", xy=(7.2, 7), xytext=(6.2, 7),
            arrowprops=dict(arrowstyle="-|>", color="#E07A18", lw=3))
ax.text(8.5, 7, "VOE ↑\n(east-west\noverlap)", fontsize=11, fontweight="bold",
        va="center", ha="center",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#FFF3E0", edgecolor="#E07A18", lw=2))

# Separator
ax.axhline(5, color="#DDD", lw=1.5, ls="-")

# VON pathway (bottom)
ax.text(1.5, 3.5, "Midlat NWP/\nKuroshio SST\nwarming\n(25-40°N)", fontsize=11,
        fontweight="bold", va="center", ha="center",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#FFCDD2", edgecolor="#B22222", lw=2.5))
ax.annotate("", xy=(4.2, 3.5), xytext=(2.8, 3.5),
            arrowprops=dict(arrowstyle="-|>", color="#B22222", lw=3))
ax.text(5.2, 3.5, "WNPSH\nnorthward\nextension", fontsize=10, fontweight="bold",
        va="center", ha="center", color="#B22222")
ax.annotate("", xy=(7.2, 3.5), xytext=(6.2, 3.5),
            arrowprops=dict(arrowstyle="-|>", color="#B22222", lw=3))
ax.text(8.5, 3.5, "VON ↑\n(northward\nextension)", fontsize=11, fontweight="bold",
        va="center", ha="center",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#FFEBEE", edgecolor="#B22222", lw=2))

# HFD outcomes
ax.annotate("", xy=(9.8, 6.2), xytext=(9.3, 6.8),
            arrowprops=dict(arrowstyle="-|>", color="#333", lw=2))
ax.text(9.9, 5.8, "SE China\nHFD", fontsize=10, fontweight="bold", color="#333",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#C8E6C9", edgecolor="#2E7D32", lw=1.5))

ax.annotate("", xy=(9.8, 4.3), xytext=(9.3, 3.8),
            arrowprops=dict(arrowstyle="-|>", color="#333", lw=2))
ax.text(9.9, 4.7, "Korea/Japan\nHFD", fontsize=10, fontweight="bold", color="#333",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#BBDEFB", edgecolor="#1565C0", lw=1.5))

# Independence note
ax.text(5, 5.3, f"VOE ↔ VON: r = {stats.pearsonr(voe_z[np.isfinite(voe_z)&np.isfinite(von_z)], von_z[np.isfinite(voe_z)&np.isfinite(von_z)])[0]:.2f} (independent)",
        fontsize=11, ha="center", style="italic", color="#666",
        bbox=dict(facecolor="white", edgecolor="#CCC", pad=4))

# Key insight
ax.text(5, 1, "Same ocean, different latitudes → different expansion directions → different drought regions",
        fontsize=11, ha="center", fontweight="bold", color="#333",
        bbox=dict(facecolor="#FFF9C4", edgecolor="#F9A825", pad=6, lw=1.5))

ax.set_title("(f) Two independent SST-driven pathways",
             loc="left", fontweight="bold")

fig.suptitle("NW Pacific SST latitude determines SAH-WNPSH expansion direction:\n"
             "subtropical warming → VOE (east-west)  vs  midlatitude warming → VON (northward)",
             fontsize=15, fontweight="bold", y=0.99)

for ext in ["png", "pdf"]:
    fig.savefig(f"{OUT}/Fig_VOE_VON_SST_mechanism.{ext}",
                dpi=400, bbox_inches="tight", pad_inches=0.04, facecolor="white")
print(f"\nSaved to {OUT}/Fig_VOE_VON_SST_mechanism.{{png,pdf}}")
