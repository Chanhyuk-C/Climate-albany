#!/usr/bin/env python3
"""Fig3 with WPJ latitude: 4 clean panels.
(a) VOE vs VON independence
(b) WPJ latitude vs VON (r=+0.68***)
(c) High VOE: east-west convergence (peak pentad composite)
(d) Jet-north vs jet-south: SAH/WNPSH boundary shift (using WPJ latitude)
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
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as mpe
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from fig_style_refined import apply_style, CMAP_DIV, PROJ, despine

apply_style()
plt.rcParams.update({"font.size": 14, "axes.titlesize": 15,
                     "xtick.labelsize": 13, "ytick.labelsize": 13})
G = 9.80665; Y0 = 1982; Y1 = 2024
DAILY = "/data1/ERA5/pressure_level/daily_1.0/000.priors"
BASE = "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
OUT = BASE + "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY"
SAH_TH, WNP_TH = 12520, 5880; VON_W, VON_E = 115, 145
years = np.arange(Y0, Y1 + 1)
stroke = [mpe.withStroke(linewidth=3, foreground="white")]
WPJ_LON = (130, 170)


def roll(da):
    return da.assign_coords(longitude=((da.longitude+180)%360)-180).sortby("longitude")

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

def circ_map(ax, extent=(85, 170, 10, 55)):
    ax.set_extent(extent, crs=PROJ)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#F2F1ED")
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="white")
    ax.coastlines("50m", lw=0.55)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), lw=0.25, edgecolor="#777")
    ax.set_xticks([90, 110, 130, 150], crs=PROJ)
    ax.set_yticks([15, 25, 35, 45, 55], crs=PROJ)
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())

# ============================================================
# 1. Compute indices
# ============================================================
print("1. Computing indices...", flush=True)
voe_ann, von_ann = [], []
sah_n_ann, wnp_n_ann = [], []
wpj_lat_ann = []
z5_ann, z2_ann = [], []
u200_ann = []
z850_ann = []
z250_ann = []
z5_voe_peak, z2_voe_peak = [], []

for y in years:
    print(f"   {y}...", end="\r", flush=True)
    d = xr.open_dataset(f"{DAILY}/ERA5davg_{y}.nc")
    data = roll(d.z.sel(level=[200, 500], latitude=slice(60, 5),
                        time=slice(f"{y}-07-01", f"{y}-08-31")).load()) / G
    u200 = roll(d.u.sel(level=200, latitude=slice(60, 5),
                        time=slice(f"{y}-07-01", f"{y}-08-31")).load()).mean("time")
    z850 = roll(d.z.sel(level=850, latitude=slice(60, 5),
                        time=slice(f"{y}-07-01", f"{y}-08-31")).load()).mean("time") / G
    z250 = roll(d.z.sel(level=250, latitude=slice(60, 5),
                        time=slice(f"{y}-07-01", f"{y}-08-31")).load()).mean("time") / G
    d.close()
    lats = data.latitude.values; lons = data.longitude.values
    u_lats = u200.latitude.values; u_lons = u200.longitude.values

    # WPJ latitude
    lon_j = (u_lons >= WPJ_LON[0]) & (u_lons <= WPJ_LON[1])
    lat_j = (u_lats >= 25) & (u_lats <= 55)
    u_sub = u200.values[np.ix_(lat_j, lon_j)].mean(axis=1)
    wpj_lat_ann.append(float(u_lats[lat_j][np.argmax(u_sub)]))

    u200_ann.append(u200.values)
    z850_ann.append(z850.values.astype(np.float64))
    z250_ann.append(z250.values.astype(np.float64))
    z5_ja = data.sel(level=500).mean("time").values.astype(np.float64)
    z2_ja = data.sel(level=200).mean("time").values.astype(np.float64)
    z5_ann.append(z5_ja); z2_ann.append(z2_ja)
    sah_n_ann.append(north_edge(z2_ja, lats, lons, SAH_TH, VON_W, VON_E))
    wnp_n_ann.append(north_edge(z5_ja, lats, lons, WNP_TH, VON_W, VON_E))

    # Pentad VOE/VON
    yr_voe, yr_von = [], []
    pent_z5, pent_z2 = [], []
    ps = pd.Timestamp(f"{y}-07-01")
    while ps <= pd.Timestamp(f"{y}-08-26"):
        pe = ps + pd.Timedelta(days=4)
        td = pd.to_datetime(data.time.values); m = (td >= ps) & (td <= pe)
        if m.sum() == 0: ps += pd.Timedelta(days=5); continue
        p = data.isel(time=m).mean("time")
        z2v = p.sel(level=200).values; z5v = p.sel(level=500).values
        pent_z5.append(z5v); pent_z2.append(z2v)
        overlap = (z2v >= SAH_TH) & (z5v >= WNP_TH)
        lat_v = (lats >= 15) & (lats <= 33); lon_v = (lons >= 105) & (lons <= 145)
        ov_sub = overlap[np.ix_(lat_v, lon_v)]; wt = np.cos(np.deg2rad(lats[lat_v]))[:, None]
        yr_voe.append(float(np.sum(ov_sub * wt) / np.sum(wt * np.ones_like(ov_sub))) * 100)
        lon_n = (lons >= VON_W) & (lons <= VON_E); ov_n = overlap[:, lon_n]
        if ov_n.any():
            rows2 = ov_n.any(axis=1); idx2 = np.where(rows2)[0]
            yr_von.append(float(lats[idx2[0]] if lats[0] > lats[-1] else lats[idx2[-1]]))
        else: yr_von.append(np.nan)
        ps += pd.Timedelta(days=5)
    voe_ann.append(np.nanmean(yr_voe)); von_ann.append(np.nanmean(yr_von))

print("   Done.                    ")

voe_ann = np.array(voe_ann); von_ann = np.array(von_ann)
wpj_lat_ann = np.array(wpj_lat_ann)
sah_n_ann = np.array(sah_n_ann); wnp_n_ann = np.array(wnp_n_ann)
z5_ann = np.array(z5_ann); z2_ann = np.array(z2_ann)
u200_ann = np.array(u200_ann)

voe_z = detrend_ts(years, voe_ann); voe_z = (voe_z - np.nanmean(voe_z)) / np.nanstd(voe_z, ddof=1)
von_z = detrend_ts(years, von_ann); von_z = (von_z - np.nanmean(von_z)) / np.nanstd(von_z, ddof=1)
wpj_z = detrend_ts(years, wpj_lat_ann); wpj_z = (wpj_z - np.nanmean(wpj_z)) / np.nanstd(wpj_z, ddof=1)

fv = np.isfinite(voe_z) & np.isfinite(von_z) & np.isfinite(wpj_z)

# Categories
voe_hi = voe_z >= np.nanpercentile(voe_z[fv], 67)
cat_voe = voe_hi & ~(von_z >= np.nanpercentile(von_z[fv], 67))
wpj_north = wpj_z >= np.nanpercentile(wpj_z[fv], 67)
wpj_south = wpj_z <= np.nanpercentile(wpj_z[fv], 33)

# VOE peak pentad composites
for yi, y in enumerate(years):
    if not cat_voe[yi]: continue
    d = xr.open_dataset(f"{DAILY}/ERA5davg_{y}.nc")
    data_p = roll(d.z.sel(level=[200, 500], latitude=slice(60, 5),
                          time=slice(f"{y}-07-01", f"{y}-08-31")).load()) / G
    d.close()
    pz5, pz2, pvoe = [], [], []
    ps = pd.Timestamp(f"{y}-07-01")
    while ps <= pd.Timestamp(f"{y}-08-26"):
        pe = ps + pd.Timedelta(days=4)
        td = pd.to_datetime(data_p.time.values); m = (td >= ps) & (td <= pe)
        if m.sum() == 0: ps += pd.Timedelta(days=5); continue
        p = data_p.isel(time=m).mean("time")
        pz5.append(p.sel(level=500).values); pz2.append(p.sel(level=200).values)
        ov = (pz2[-1] >= SAH_TH) & (pz5[-1] >= WNP_TH)
        lat_v = (lats >= 15) & (lats <= 33); lon_v = (lons >= 105) & (lons <= 145)
        ov_sub = ov[np.ix_(lat_v, lon_v)]; wt = np.cos(np.deg2rad(lats[lat_v]))[:, None]
        pvoe.append(float(np.sum(ov_sub * wt) / np.sum(wt * np.ones_like(ov_sub))) * 100)
        ps += pd.Timedelta(days=5)
    pi = np.argmax(pvoe)
    z5_voe_peak.append(pz5[pi]); z2_voe_peak.append(pz2[pi])

z5c = np.nanmean(z5_ann, 0); z2c = np.nanmean(z2_ann, 0)
z5_wn = np.nanmean(z5_ann[wpj_north], 0); z2_wn = np.nanmean(z2_ann[wpj_north], 0)
z5_ws = np.nanmean(z5_ann[wpj_south], 0); z2_ws = np.nanmean(z2_ann[wpj_south], 0)
u200_wn = np.nanmean(u200_ann[wpj_north], 0); u200_ws = np.nanmean(u200_ann[wpj_south], 0)
z850_ann = np.array(z850_ann)
z850_wn = np.nanmean(z850_ann[wpj_north], 0); z850_ws = np.nanmean(z850_ann[wpj_south], 0)
z850c = np.nanmean(z850_ann, 0)
WNPSH_850 = 1510
z250_ann = np.array(z250_ann)
z250_wn = np.nanmean(z250_ann[wpj_north], 0)
z250_ws = np.nanmean(z250_ann[wpj_south], 0)
z250c = np.nanmean(z250_ann, 0)
SAH_250 = 10780

print(f"VOE-only: {cat_voe.sum()}, WPJ-north: {wpj_north.sum()}, WPJ-south: {wpj_south.sum()}")

# ============================================================
# 2. PLOT
# ============================================================
print("2. Plotting...", flush=True)
fig = plt.figure(figsize=(16, 14))
gs = fig.add_gridspec(2, 2, left=0.07, right=0.95, top=0.93, bottom=0.06,
                       hspace=0.30, wspace=0.25)

# ---- (a) VOE vs VON ----
ax = fig.add_subplot(gs[0, 0])
ax.scatter(voe_z[fv], von_z[fv], s=50, c="#555", alpha=0.6, edgecolors="#333", lw=0.5)
r_vv = stats.pearsonr(voe_z[fv], von_z[fv])
ax.axhline(0, color="#CCC", lw=0.8); ax.axvline(0, color="#CCC", lw=0.8)
ax.text(0.50, 0.95, f"r = {r_vv[0]:.2f}  (independent)", transform=ax.transAxes,
        ha="center", va="top", fontsize=14, fontweight="bold",
        bbox=dict(facecolor="white", edgecolor="#333", alpha=0.9, pad=4))
ax.set_xlabel("VOE (east–west overlap, SD)"); ax.set_ylabel("VON (northward extent, SD)")
ax.set_title("(a) VOE and VON are independent", loc="left", fontweight="bold")
despine(ax)

# ---- (b) WPJ latitude vs VON ----
ax = fig.add_subplot(gs[0, 1])
m = np.isfinite(wpj_lat_ann) & np.isfinite(von_ann)
ax.scatter(wpj_lat_ann[m], von_ann[m], s=50, c="#B22222", alpha=0.6,
           edgecolors="#333", lw=0.5)
sl, ic, r, p, _ = stats.linregress(wpj_lat_ann[m], von_ann[m])
xf = np.linspace(wpj_lat_ann[m].min()-1, wpj_lat_ann[m].max()+1, 50)
ax.plot(xf, sl*xf+ic, color="#B22222", lw=2.5)
sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
ax.text(0.05, 0.95, f"r = {r:+.2f}{sig}\n(p = {p:.1e})",
        transform=ax.transAxes, va="top", fontsize=14, fontweight="bold",
        color="#B22222",
        bbox=dict(facecolor="white", edgecolor="#B22222", alpha=0.9, pad=4))
ax.set_xlabel("WPJ latitude (°N, 130–170°E)", fontsize=13)
ax.set_ylabel("VON (northward overlap extent, °N)", fontsize=13)
ax.set_title("(b) WPJ northward → overlap expands north", loc="left", fontweight="bold")
despine(ax)

# ---- (c) VOE only: east-west convergence ----
ax = fig.add_subplot(gs[1, 0], projection=PROJ)
circ_map(ax)
zlev = np.linspace(-30, 30, 13)
comp_voe_anom = np.nanmean(z5_voe_peak, 0) - z5c
cf = ax.contourf(lons, lats, comp_voe_anom, levels=zlev, cmap=CMAP_DIV,
                 extend="both", transform=PROJ)
ax.contour(lons, lats, z5c, levels=[WNP_TH], colors="#6A3D9A", linewidths=1.3,
           linestyles="--", transform=PROJ)
ax.contour(lons, lats, np.nanmean(z5_voe_peak, 0), levels=[WNP_TH], colors="#6A3D9A",
           linewidths=2.8, transform=PROJ)
ax.contour(lons, lats, z2c, levels=[SAH_TH], colors="#E07A18", linewidths=1.3,
           linestyles="--", transform=PROJ)
ax.contour(lons, lats, np.nanmean(z2_voe_peak, 0), levels=[SAH_TH], colors="#E07A18",
           linewidths=2.8, transform=PROJ)

ax.add_patch(Rectangle((105, 15), 40, 18, lw=2.5, edgecolor="#E07A18",
                        facecolor="none", transform=PROJ, zorder=6))
ax.text(125, 12, "VOE domain", fontsize=10, fontweight="bold", color="#E07A18",
        ha="center", transform=PROJ, path_effects=stroke)
ax.legend(handles=[Line2D([0], [0], color="#6A3D9A", lw=2.5, label="WNPSH 5880"),
                    Line2D([0], [0], color="#E07A18", lw=2.5, label="SAH 12520"),
                    Line2D([0], [0], color="#555", lw=1.2, ls="--", label="Climatology")],
          loc="upper left", fontsize=9, frameon=True, framealpha=0.9)
ax.set_title(f"(c) High VOE only (N={cat_voe.sum()}): east–west convergence",
             loc="left", fontweight="bold")
fig.colorbar(cf, ax=ax, orientation="horizontal", pad=0.06, shrink=0.75, aspect=28,
             label="Z500 anomaly (m)")

# ---- (d) Z500 anomaly: WPJ-north (shading) vs WPJ-south (contour) ----
ax = fig.add_subplot(gs[1, 1], projection=PROJ)
circ_map(ax)

# Z500 composites
z5c_comp = np.nanmean(z5_ann, 0)
z5_wn_comp = np.nanmean(z5_ann[wpj_north], 0)
z5_ws_comp = np.nanmean(z5_ann[wpj_south], 0)
z5_anom_wn = z5_wn_comp - z5c_comp
z5_anom_ws = z5_ws_comp - z5c_comp

# Z500 anomaly shading (WPJ-north)
zlev_d = np.linspace(-20, 20, 11)
cf = ax.contourf(lons, lats, z5_anom_wn, levels=zlev_d, cmap=CMAP_DIV,
                 extend="both", transform=PROJ, zorder=1)

# WPJ-south anomaly as contour overlay
ax.contour(lons, lats, z5_anom_ws, levels=[-15, -10, -5, 5, 10, 15],
           colors="#1565C0", linewidths=1.5, linestyles=["-","--",":",":","--","-"],
           transform=PROJ, zorder=3)

# SAH (Z200=12520)
ax.contour(lons, lats, z2c, levels=[12520], colors="#999", linewidths=2, linestyles=":", transform=PROJ, zorder=5)
ax.contour(lons, lats, z2_wn, levels=[12520], colors="#E07A18", linewidths=3, transform=PROJ, zorder=6)
ax.contour(lons, lats, z2_ws, levels=[12520], colors="#1976D2", linewidths=3, linestyles="--", transform=PROJ, zorder=6)

# WNPSH boundary shift (Z850)
ax.contour(lons, lats, z850c, levels=[WNPSH_850], colors="#999", linewidths=2, linestyles=":", transform=PROJ, zorder=3)
ax.contour(lons, lats, z850_wn, levels=[WNPSH_850], colors="#B22222", linewidths=3, transform=PROJ, zorder=4)
ax.contour(lons, lats, z850_ws, levels=[WNPSH_850], colors="#1565C0", linewidths=3, linestyles="--", transform=PROJ, zorder=4)

# Jet
u200_clim = np.nanmean(u200_ann, 0)
ax.contour(u_lons, u_lats, u200_clim, levels=[20], colors="#999", linewidths=1.5, linestyles=":", transform=PROJ, zorder=2)
ax.contour(u_lons, u_lats, u200_wn, levels=[20], colors="#B22222", linewidths=2, transform=PROJ, zorder=3)
ax.contour(u_lons, u_lats, u200_ws, levels=[20], colors="#1565C0", linewidths=2, transform=PROJ, zorder=3)

ax.legend(handles=[
    Line2D([0], [0], color="#B22222", lw=3, label=f"WPJ-north (N={wpj_north.sum()})"),
    Line2D([0], [0], color="#1565C0", lw=3, ls="--", label=f"WPJ-south (N={wpj_south.sum()})"),
    Line2D([0], [0], color="#999", lw=1.5, ls=":", label="Climatology"),
    Line2D([0], [0], color="#E07A18", lw=3, label="SAH (Z200=12520)"),
], loc="upper left", fontsize=8, frameon=True, framealpha=0.92)

ax.set_title("(d) WPJ-north Z500 anomaly (shading)\nvs south (blue contour) + WNPSH(Z850) + Jet",
             loc="left", fontweight="bold")
fig.colorbar(cf, ax=ax, orientation="horizontal", pad=0.06, shrink=0.75, aspect=28,
             label="Z500 anomaly (m)")

fig.suptitle("VOE and VON: WPJ latitude controls SAH–WNPSH northward expansion",
             fontsize=17, fontweight="bold", y=0.97)

for ext in ["png", "pdf"]:
    fig.savefig(f"{OUT}/Fig3_VOE_VON_Definition.{ext}",
                dpi=450, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    print(f"Saved: Fig3_VOE_VON_Definition.{ext}")
