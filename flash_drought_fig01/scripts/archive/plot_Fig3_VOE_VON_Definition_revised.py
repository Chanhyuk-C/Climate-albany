#!/usr/bin/env python3
"""Fig3 REVISED: VOE/VON definition with new interpretation.
VOE = east-west convergence of SAH/WNPSH → SE China
VON = northward expansion of SAH/WNPSH (driven by midlat NWP SST) → Korea/Japan
Key change: VON is RESULT of northward expansion, not caused by SAH east extension.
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
from scipy import stats
from scipy.ndimage import gaussian_filter
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as mpe
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from fig_style_refined import apply_style, CMAP_DIV, PROJ, despine, C_SE

apply_style()
plt.rcParams.update({"font.size": 14, "axes.titlesize": 15,
                     "xtick.labelsize": 13, "ytick.labelsize": 13})
G = 9.80665; Y0 = 1982; Y1 = 2024
DAILY = "/data1/ERA5/pressure_level/daily_1.0/000.priors"
BASE = "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
OUT = BASE + "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY"
SAH_TH, WNP_TH = 12520, 5880
VON_W, VON_E = 115, 145
years = np.arange(Y0, Y1 + 1)
stroke = [mpe.withStroke(linewidth=3, foreground="white")]


def roll(da):
    return da.assign_coords(longitude=((da.longitude + 180) % 360) - 180).sortby("longitude")


def detrend_ts(yr, v):
    m = np.isfinite(v)
    if m.sum() < 3: return v
    sl, ic, *_ = stats.linregress(yr[m], v[m])
    return v - (sl * yr + ic)


def north_edge(field, latv, lonv, threshold, west, east):
    lm = (lonv >= west) & (lonv <= east)
    rows = (field[:, lm] >= threshold).any(axis=1)
    idx = np.where(rows)[0]
    if len(idx) == 0: return np.nan
    return float(latv[idx[0]] if latv[0] > latv[-1] else latv[idx[-1]])


def circ_map(ax, extent=(85, 160, 10, 55)):
    ax.set_extent(extent, crs=PROJ)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#F2F1ED")
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="white")
    ax.coastlines("50m", lw=0.55)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), lw=0.25, edgecolor="#777")
    ax.set_xticks([90, 110, 130, 150], crs=PROJ)
    ax.set_yticks([15, 25, 35, 45], crs=PROJ)
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())


# ============================================================
# 1. Compute VOE, VON, and boundary diagnostics
# ============================================================
print("1. Computing VOE/VON + boundaries...", flush=True)
voe_ann, von_ann = [], []
z5_ann, z2_ann = [], []

# Per-pentad boundary tracking for bar chart
all_pentad_data = []

for y in years:
    print(f"   {y}...", end="\r", flush=True)
    d = xr.open_dataset(f"{DAILY}/ERA5davg_{y}.nc")
    data = roll(d.z.sel(level=[200, 500], latitude=slice(60, 5),
                        time=slice(f"{y}-07-01", f"{y}-08-31")).load()) / G
    d.close()
    lats = data.latitude.values; lons = data.longitude.values
    z5_ann.append(data.sel(level=500).mean("time").values.astype(np.float64))
    z2_ann.append(data.sel(level=200).mean("time").values.astype(np.float64))

    yr_voe, yr_von = [], []
    ps = pd.Timestamp(f"{y}-07-01")
    while ps <= pd.Timestamp(f"{y}-08-26"):
        pe = ps + pd.Timedelta(days=4)
        td = pd.to_datetime(data.time.values); m = (td >= ps) & (td <= pe)
        if m.sum() == 0: ps += pd.Timedelta(days=5); continue
        p = data.isel(time=m).mean("time")
        z2 = p.sel(level=200).values; z5 = p.sel(level=500).values
        overlap = (z2 >= SAH_TH) & (z5 >= WNP_TH)

        # VOE
        lat_v = (lats >= 15) & (lats <= 33); lon_v = (lons >= 105) & (lons <= 145)
        ov_sub = overlap[np.ix_(lat_v, lon_v)]
        wt = np.cos(np.deg2rad(lats[lat_v]))[:, None]
        voe_val = float(np.sum(ov_sub * wt) / np.sum(wt * np.ones_like(ov_sub))) * 100
        yr_voe.append(voe_val)

        # VON
        lon_n = (lons >= VON_W) & (lons <= VON_E)
        ov_n = overlap[:, lon_n]
        if ov_n.any():
            rows = ov_n.any(axis=1); idx = np.where(rows)[0]
            von_val = float(lats[idx[0]] if lats[0] > lats[-1] else lats[idx[-1]])
        else:
            von_val = np.nan
        yr_von.append(von_val)

        # Boundaries in 115-145E corridor
        sah_n = north_edge(z2, lats, lons, SAH_TH, VON_W, VON_E)
        wnp_n = north_edge(z5, lats, lons, WNP_TH, VON_W, VON_E)

        all_pentad_data.append({
            "year": y, "voe": voe_val, "von": von_val,
            "sah_north": sah_n, "wnpsh_north": wnp_n
        })
        ps += pd.Timedelta(days=5)

    voe_ann.append(np.nanmean(yr_voe))
    von_ann.append(np.nanmean(yr_von))

print("   Done.                    ")

voe_ann = np.array(voe_ann); von_ann = np.array(von_ann)
z5_ann = np.array(z5_ann); z2_ann = np.array(z2_ann)

voe_z = detrend_ts(years, voe_ann)
voe_z = (voe_z - np.nanmean(voe_z)) / np.nanstd(voe_z, ddof=1)
von_z = detrend_ts(years, von_ann)
von_z = (von_z - np.nanmean(von_z)) / np.nanstd(von_z, ddof=1)

# Categories (annual)
voe_hi = voe_z >= np.nanpercentile(voe_z, 67)
von_hi = von_z >= np.nanpercentile(von_z, 67)
cat_voe = voe_hi & ~von_hi
cat_von = von_hi & ~voe_hi

# Peak-pentad composites (from Fig6)
z5_voe_cat, z2_voe_cat = [], []
z5_von_cat, z2_von_cat = [], []
for yi, y in enumerate(years):
    if not cat_voe[yi] and not cat_von[yi]: continue
    d = xr.open_dataset(f"{DAILY}/ERA5davg_{y}.nc")
    data_p = roll(d.z.sel(level=[200, 500], latitude=slice(60, 5),
                          time=slice(f"{y}-07-01", f"{y}-08-31")).load()) / G
    d.close()
    pent_z5, pent_z2, pent_voe_v, pent_von_v = [], [], [], []
    ps = pd.Timestamp(f"{y}-07-01")
    while ps <= pd.Timestamp(f"{y}-08-26"):
        pe = ps + pd.Timedelta(days=4)
        td = pd.to_datetime(data_p.time.values); m = (td >= ps) & (td <= pe)
        if m.sum() == 0: ps += pd.Timedelta(days=5); continue
        p = data_p.isel(time=m).mean("time")
        z2v = p.sel(level=200).values; z5v = p.sel(level=500).values
        pent_z5.append(z5v); pent_z2.append(z2v)
        overlap = (z2v >= SAH_TH) & (z5v >= WNP_TH)
        lat_v = (lats >= 15) & (lats <= 33); lon_v = (lons >= 105) & (lons <= 145)
        ov_sub = overlap[np.ix_(lat_v, lon_v)]; wt = np.cos(np.deg2rad(lats[lat_v]))[:, None]
        pent_voe_v.append(float(np.sum(ov_sub * wt) / np.sum(wt * np.ones_like(ov_sub))) * 100)
        lon_n = (lons >= VON_W) & (lons <= VON_E); ov_n = overlap[:, lon_n]
        if ov_n.any():
            rows = ov_n.any(axis=1); idx = np.where(rows)[0]
            pent_von_v.append(float(lats[idx[0]] if lats[0] > lats[-1] else lats[idx[-1]]))
        else: pent_von_v.append(np.nan)
        ps += pd.Timedelta(days=5)
    pent_voe_v = np.array(pent_voe_v); pent_von_v = np.array(pent_von_v)
    if cat_voe[yi] and len(pent_voe_v) > 0 and np.any(pent_voe_v > 0):
        pi = np.nanargmax(pent_voe_v)
        z5_voe_cat.append(pent_z5[pi]); z2_voe_cat.append(pent_z2[pi])
    if cat_von[yi] and len(pent_von_v) > 0 and np.any(np.isfinite(pent_von_v)):
        pi = np.nanargmax(pent_von_v)
        z5_von_cat.append(pent_z5[pi]); z2_von_cat.append(pent_z2[pi])

z5c = np.nanmean(z5_ann, 0); z2c = np.nanmean(z2_ann, 0)
comp_z5_voe = np.nanmean(z5_voe_cat, 0); comp_z2_voe = np.nanmean(z2_voe_cat, 0)
comp_z5_von = np.nanmean(z5_von_cat, 0); comp_z2_von = np.nanmean(z2_von_cat, 0)
comp_z5_voe_anom = comp_z5_voe - z5c
comp_z5_von_anom = comp_z5_von - z5c

# Pentad-level category for bar chart
pdf = pd.DataFrame(all_pentad_data)
von_q67 = pdf["von"].quantile(0.67)
voe_q67 = pdf["voe"].quantile(0.67)
pdf["cat"] = "Neither"
pdf.loc[(pdf["von"] >= von_q67) & ~(pdf["voe"] >= voe_q67), "cat"] = "VON-only"
pdf.loc[(pdf["voe"] >= voe_q67) & ~(pdf["von"] >= von_q67), "cat"] = "VOE-only"
pdf.loc[(pdf["von"] >= von_q67) & (pdf["voe"] >= voe_q67), "cat"] = "Both"

# Climatological boundaries
sah_n_clim = pdf["sah_north"].mean()
wnp_n_clim = pdf["wnpsh_north"].mean()

# ============================================================
# 2. PLOT
# ============================================================
print("2. Plotting...", flush=True)
fig = plt.figure(figsize=(16, 14))
gs = fig.add_gridspec(2, 2, left=0.06, right=0.95, top=0.93, bottom=0.06,
                       hspace=0.30, wspace=0.22)

fv = np.isfinite(voe_z) & np.isfinite(von_z)
r_vv = stats.pearsonr(voe_z[fv], von_z[fv])

# ---- (a) VOE vs VON scatter ----
ax = fig.add_subplot(gs[0, 0])
from matplotlib.cm import RdYlBu_r
c_vals = (years - years.min()) / (years.max() - years.min())
sc = ax.scatter(voe_z[fv], von_z[fv], c=years[fv], cmap="RdYlBu_r",
                s=45, edgecolors="#333", lw=0.5, zorder=3)
for i in range(len(years)):
    if fv[i]:
        ax.annotate(str(years[i])[-2:], (voe_z[i], von_z[i]),
                    fontsize=7, alpha=0.5, ha="center", va="bottom")
ax.axhline(0, color="#999", ls="--", lw=0.8)
ax.axvline(0, color="#999", ls="--", lw=0.8)
ax.text(0.05, 0.95, f"r = {r_vv[0]:.2f} (p = {r_vv[1]:.2f})\n→ independent",
        transform=ax.transAxes, va="top", fontsize=13, fontweight="bold",
        bbox=dict(facecolor="white", edgecolor="#666", alpha=0.9, pad=3))
ax.set_xlabel("VOE (east–west overlap, SD)")
ax.set_ylabel("VON (northward extent, SD)")
ax.set_title("(a) VOE vs VON: two independent dimensions", loc="left", fontweight="bold")
cb = fig.colorbar(sc, ax=ax, orientation="vertical", pad=0.02, shrink=0.7)
cb.set_label("Year")
despine(ax)

# ---- (b) High-VOE composite: east-west convergence ----
ax = fig.add_subplot(gs[0, 1], projection=PROJ)
circ_map(ax)
zlev = np.linspace(-30, 30, 13)
cf = ax.contourf(lons, lats, comp_z5_voe_anom, levels=zlev, cmap=CMAP_DIV,
                 extend="both", transform=PROJ)
# Boundaries
ax.contour(lons, lats, z5c, levels=[WNP_TH],
           colors="#6A3D9A", linewidths=1.3, linestyles="--", transform=PROJ)
ax.contour(lons, lats, comp_z5_voe, levels=[WNP_TH],
           colors="#6A3D9A", linewidths=2.8, transform=PROJ)
ax.contour(lons, lats, z2c, levels=[SAH_TH],
           colors="#E07A18", linewidths=1.3, linestyles="--", transform=PROJ)
ax.contour(lons, lats, comp_z2_voe, levels=[SAH_TH],
           colors="#E07A18", linewidths=2.8, transform=PROJ)
# Arrows: east-west convergence
ax.annotate("", xy=(102, 27), xytext=(118, 27),
            arrowprops=dict(arrowstyle="-|>", color="#E07A18", lw=3),
            transform=PROJ, zorder=8)
ax.annotate("", xy=(140, 27), xytext=(125, 27),
            arrowprops=dict(arrowstyle="-|>", color="#6A3D9A", lw=3),
            transform=PROJ, zorder=8)
ax.add_patch(Rectangle((105, 15), 40, 18, lw=2.5, edgecolor="#E07A18",
                        facecolor="none", transform=PROJ, zorder=6))
ax.text(125, 12, "VOE domain", fontsize=10, fontweight="bold", color="#E07A18",
        ha="center", transform=PROJ, path_effects=stroke)
ax.legend(handles=[
    Line2D([0], [0], color="#6A3D9A", lw=2.5, label="WNPSH 5880"),
    Line2D([0], [0], color="#E07A18", lw=2.5, label="SAH 12520"),
    Line2D([0], [0], color="#555", lw=1.2, ls="--", label="Climatology")],
    loc="upper left", fontsize=9, frameon=True, framealpha=0.9)
ax.set_title(f"(b) High VOE only (N={cat_voe.sum()}): east–west convergence",
             loc="left", fontweight="bold")
fig.colorbar(cf, ax=ax, orientation="horizontal", pad=0.06, shrink=0.75,
             aspect=28, label="Z500 anomaly (m)")

# ---- (c) High-VON composite: northward expansion ----
# ---- (c) High-VON only: individual year contours ----
ax = fig.add_subplot(gs[1, 0], projection=PROJ)
circ_map(ax)
# Climatology (thick dashed)
ax.contour(lons, lats, z5c, levels=[WNP_TH],
           colors="#6A3D9A", linewidths=3, linestyles="--", transform=PROJ, zorder=5)
ax.contour(lons, lats, z2c, levels=[SAH_TH],
           colors="#E07A18", linewidths=3, linestyles="--", transform=PROJ, zorder=5)
# Individual year contours
import matplotlib.cm as mcm
cmap_yr = mcm.get_cmap("tab10")
von_year_labels = years[cat_von]
for k in range(len(z5_von_cat)):
    ck = cmap_yr(k / max(len(z5_von_cat)-1, 1))
    ax.contour(lons, lats, z5_von_cat[k], levels=[WNP_TH],
               colors=[ck], linewidths=1.5, transform=PROJ, zorder=3)
    ax.contour(lons, lats, z2_von_cat[k], levels=[SAH_TH],
               colors=[ck], linewidths=1.5, linestyles=":", transform=PROJ, zorder=3)
from matplotlib.lines import Line2D as L2D
h = [L2D([0],[0],color=cmap_yr(k/max(len(z5_von_cat)-1,1)),lw=1.5,
         label=str(von_year_labels[k])) for k in range(len(z5_von_cat))]
h += [L2D([0],[0],color="#6A3D9A",lw=3,ls="--",label="WNPSH clim"),
      L2D([0],[0],color="#E07A18",lw=3,ls="--",label="SAH clim"),
      L2D([0],[0],color="#555",lw=1.5,label="WNPSH (solid)"),
      L2D([0],[0],color="#555",lw=1.5,ls=":",label="SAH (dotted)")]
ax.legend(handles=h, loc="upper left", fontsize=7, frameon=True, framealpha=0.9, ncol=2)

ax.set_title("(c) High VON only: northward expansion\n(individual years, peak pentad)", loc="left", fontweight="bold")
ax.add_patch(Rectangle((VON_W, 15), VON_E - VON_W, 35, lw=2.5, edgecolor="#B22222",
                        facecolor="none", transform=PROJ, zorder=6))

# ---- (d) Bar chart ----
ax = fig.add_subplot(gs[1, 1])
cats_plot = ["VON-only", "VOE-only", "Both", "Neither"]
x = np.arange(len(cats_plot))
w = 0.35
sah_means = [pdf[pdf["cat"] == c]["sah_north"].mean() for c in cats_plot]
wnp_means = [pdf[pdf["cat"] == c]["wnpsh_north"].mean() for c in cats_plot]
ax.bar(x - w / 2, sah_means, w, color="#E07A18", alpha=0.7,
       label="SAH north (Z200>=12520)", edgecolor="#333", lw=0.8)
ax.bar(x + w / 2, wnp_means, w, color="#6A3D9A", alpha=0.7,
       label="WNPSH north (Z500>=5880)", edgecolor="#333", lw=0.8)
sah_n_clim = pdf["sah_north"].mean()
wnp_n_clim = pdf["wnpsh_north"].mean()
ax.axhline(sah_n_clim, color="#E07A18", ls="--", lw=1.2, alpha=0.7)
ax.axhline(wnp_n_clim, color="#6A3D9A", ls="--", lw=1.2, alpha=0.7)
ax.text(3.6, sah_n_clim + 0.3, f"SAH clim {sah_n_clim:.1f}N", fontsize=9, color="#E07A18", alpha=0.7)
ax.text(3.6, wnp_n_clim + 0.3, f"WNPSH clim {wnp_n_clim:.1f}N", fontsize=9, color="#6A3D9A", alpha=0.7)
ax.set_xticks(x)
ax.set_xticklabels(cats_plot, fontsize=12)
ax.set_ylabel("Northern boundary in 115-145E (deg N)")
ax.set_title("(d) SAH/WNPSH northern edge by category\n(in VON corridor)", loc="left", fontweight="bold")
ax.legend(fontsize=11, frameon=True, loc="lower right")
for ci, c in enumerate(cats_plot):
    n = (pdf["cat"] == c).sum()
    ax.text(ci, max(sah_means[ci], wnp_means[ci]) + 0.5, f"n={n}", ha="center", fontsize=10, color="#555")
despine(ax)

fig.suptitle("VOE and VON: two independent modes of SAH-WNPSH expansion", fontsize=17, fontweight="bold", y=0.97)

for ext in ["png", "pdf"]:
    fig.savefig(f"{OUT}/Fig3_VOE_VON_Definition.{ext}", dpi=450, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    print(f"Saved: Fig3_VOE_VON_Definition.{ext}")
