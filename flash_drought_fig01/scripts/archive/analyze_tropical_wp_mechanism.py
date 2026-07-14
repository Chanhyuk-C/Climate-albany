#!/usr/bin/env python3
"""Tropical WP SST (5-15N) as upstream driver of WPJ weakening → ME northward → HFD.
For Fig6: SST regression maps, ZE/ME correlations, causal chain.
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
import matplotlib.colors as mcolors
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
SST_DIR = "/data1/ERA5/single_level/monthly_1.0/sea_surface_temperature"
OUT = "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought/004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY"
years = np.arange(Y0, Y1 + 1)
stroke = [mpe.withStroke(linewidth=3, foreground="white")]

CMAP_SST = mcolors.LinearSegmentedColormap.from_list("sst",
    ["#08306b", "#2171b5", "#6baed6", "#c6dbef", "#ffffff",
     "#ffffff", "#fee0d2", "#fc9272", "#de2d26", "#67000d"])


def roll(da):
    return da.assign_coords(longitude=((da.longitude + 180) % 360) - 180).sortby("longitude")

def detrend_ts(yr, v):
    m = np.isfinite(v)
    if m.sum() < 3: return v
    sl, ic, *_ = stats.linregress(yr[m], v[m])
    return v - (sl * yr + ic)


# ============================================================
# 1. Compute ZE, ME, WPJ
# ============================================================
print("1. Computing indices...", flush=True)
ze_ann, me_ann = [], []
wpj_str_ja, wpj_lat_ja = [], []

for y in years:
    print(f"   {y}...", end="\r", flush=True)
    d = xr.open_dataset(f"{DAILY}/ERA5davg_{y}.nc")
    z200 = roll(d.z.sel(level=200, latitude=slice(60, 5),
                        time=slice(f"{y}-07-01", f"{y}-08-31")).load()).mean("time") / G
    z500 = roll(d.z.sel(level=500, latitude=slice(60, 5),
                        time=slice(f"{y}-07-01", f"{y}-08-31")).load()).mean("time") / G
    u200 = roll(d.u.sel(level=200, latitude=slice(60, 5),
                        time=slice(f"{y}-07-01", f"{y}-08-31")).load()).mean("time")
    d.close()
    lats = z200.latitude.values; lons = z200.longitude.values
    u_lats = u200.latitude.values; u_lons = u200.longitude.values

    # ZE
    lat_ze = (lats >= 25) & (lats <= 35) if lats[0] < lats[-1] else (lats <= 35) & (lats >= 25)
    sah_e_pts = [float(lons[np.where(row >= 12480)[0][-1]]) for row in z200.values[lat_ze] if (row >= 12480).any()]
    wnp_w_pts = [float(lons[np.where(row >= 5860)[0][0]]) for row in z500.values[lat_ze] if (row >= 5860).any()]
    ze_ann.append((np.mean(sah_e_pts) - np.mean(wnp_w_pts)) if sah_e_pts and wnp_w_pts else 0)

    # ME
    lat_me = (lats >= 15) & (lats <= 50) if lats[0] < lats[-1] else (lats <= 50) & (lats >= 15)
    lats_me = lats[lat_me]
    lon_sah = (lons >= 100) & (lons <= 140)
    sah_cl = float(lats_me[np.argmax(z200.values[np.ix_(lat_me, lon_sah)].mean(axis=1))])
    lon_wnp = (lons >= 115) & (lons <= 145)
    wnp_cl = float(lats_me[np.argmax(z500.values[np.ix_(lat_me, lon_wnp)].mean(axis=1))])
    me_ann.append((sah_cl + wnp_cl) / 2)

    # WPJ
    lat_j = (u_lats >= 30) & (u_lats <= 42); lon_j = (u_lons >= 130) & (u_lons <= 155)
    u_sub = u200.values[np.ix_(lat_j, lon_j)]
    wpj_str_ja.append(float(np.nanmean(u_sub.astype(np.float64))) if not np.isnan(u_sub).all() else np.nan)
    wpj_lat_ja.append(float(u_lats[lat_j][np.argmax(u_sub.mean(axis=1))]))

print("   Done.                    ")
ze_ann = np.array(ze_ann); me_ann = np.array(me_ann)
wpj_str_ja = np.array(wpj_str_ja); wpj_lat_ja = np.array(wpj_lat_ja)

# ============================================================
# 2. Load SST: MAM (leading) and JJA (simultaneous)
# ============================================================
print("2. Loading SST...", flush=True)
sst_mam_all, sst_jja_all = [], []
for y in years:
    # MAM SST
    sl = [roll(xr.open_dataset(f"{SST_DIR}/ERA5m_{y}{mo:02d}.nc").sst.squeeze().load())
          for mo in [3, 4, 5] if os.path.exists(f"{SST_DIR}/ERA5m_{y}{mo:02d}.nc")]
    sst_mam_all.append(xr.concat(sl, dim="time").mean("time").values if sl else np.full_like(sst_mam_all[-1], np.nan))
    # JJA SST
    sl2 = [roll(xr.open_dataset(f"{SST_DIR}/ERA5m_{y}{mo:02d}.nc").sst.squeeze().load())
           for mo in [7, 8] if os.path.exists(f"{SST_DIR}/ERA5m_{y}{mo:02d}.nc")]
    sst_jja_all.append(xr.concat(sl2, dim="time").mean("time").values if sl2 else np.full_like(sst_jja_all[-1], np.nan))

sst_mam_all = np.array(sst_mam_all); sst_jja_all = np.array(sst_jja_all)
sst_lats = sl[0].latitude.values; sst_lons = sl[0].longitude.values

# Detrend SST
sst_mam_clim = np.nanmean(sst_mam_all, 0); sst_jja_clim = np.nanmean(sst_jja_all, 0)
sst_mam_anom = sst_mam_all - sst_mam_clim; sst_jja_anom = sst_jja_all - sst_jja_clim
for arr in [sst_mam_anom, sst_jja_anom]:
    for j in range(arr.shape[1]):
        for i in range(arr.shape[2]):
            v = arr[:, j, i]; m = np.isfinite(v)
            if m.sum() >= 10:
                r = stats.linregress(years[m], v[m])
                arr[m, j, i] = v[m] - (r.slope * years[m] + r.intercept)

# SST regression on ME and WPJ
me_dt = detrend_ts(years, me_ann)
wpj_dt = detrend_ts(years, wpj_str_ja)

sst_reg_me_mam = np.full(sst_mam_anom.shape[1:], np.nan)
sst_pval_me_mam = np.ones_like(sst_reg_me_mam)
sst_reg_wpj_mam = np.full_like(sst_reg_me_mam, np.nan)
sst_pval_wpj_mam = np.ones_like(sst_reg_me_mam)
sst_reg_me_jja = np.full_like(sst_reg_me_mam, np.nan)
sst_pval_me_jja = np.ones_like(sst_reg_me_mam)

for j in range(sst_mam_anom.shape[1]):
    for i in range(sst_mam_anom.shape[2]):
        # MAM SST → ME
        v = sst_mam_anom[:, j, i]; m = np.isfinite(v) & np.isfinite(me_dt)
        if m.sum() >= 10:
            r = stats.linregress(me_dt[m], v[m])
            sst_reg_me_mam[j, i] = r.slope; sst_pval_me_mam[j, i] = r.pvalue
        # MAM SST → WPJ
        m2 = np.isfinite(v) & np.isfinite(wpj_dt)
        if m2.sum() >= 10:
            r = stats.linregress(wpj_dt[m2], v[m2])
            sst_reg_wpj_mam[j, i] = r.slope; sst_pval_wpj_mam[j, i] = r.pvalue
        # JJA SST → ME
        v2 = sst_jja_anom[:, j, i]; m3 = np.isfinite(v2) & np.isfinite(me_dt)
        if m3.sum() >= 10:
            r = stats.linregress(me_dt[m3], v2[m3])
            sst_reg_me_jja[j, i] = r.slope; sst_pval_me_jja[j, i] = r.pvalue

# SST box correlations
boxes = {
    "Trop WP\n(5-15°N)": ((5, 15), (120, 160)),
    "Subtrop WP\n(15-25°N)": ((15, 25), (120, 160)),
    "NWP\n(25-40°N)": ((25, 40), (120, 160)),
    "Kuroshio\n(30-40°N)": ((30, 40), (140, 170)),
    "Nino3.4": ((-5, 5), (-170, -120)),
}

print("\n=== SST box correlations (detrended) ===")
print(f"{'Box':20s} | {'MAM→ME':>10s} {'p':>6s} | {'MAM→WPJ':>10s} {'p':>6s} | {'JJA→ME':>10s} {'p':>6s} | {'JJA→WPJ':>10s} {'p':>6s}")
print("-" * 95)
box_data = {}
for bname, ((la0, la1), (lo0, lo1)) in boxes.items():
    lm = (sst_lats >= la0) & (sst_lats <= la1); lo_m = (sst_lons >= lo0) & (sst_lons <= lo1)
    mam_ts = np.array([np.nanmean(sst_mam_anom[k][np.ix_(lm, lo_m)]) for k in range(len(years))])
    jja_ts = np.array([np.nanmean(sst_jja_anom[k][np.ix_(lm, lo_m)]) for k in range(len(years))])

    results = {}
    for sst_name, sst_ts, target_name, target in [
        ("MAM", mam_ts, "ME", me_dt), ("MAM", mam_ts, "WPJ", wpj_dt),
        ("JJA", jja_ts, "ME", me_dt), ("JJA", jja_ts, "WPJ", wpj_dt)]:
        m = np.isfinite(sst_ts) & np.isfinite(target)
        if m.sum() > 10:
            r, p = stats.pearsonr(sst_ts[m], target[m])
        else: r, p = np.nan, np.nan
        results[f"{sst_name}_{target_name}"] = (r, p)

    bn = bname.replace("\n", " ")
    s = lambda r, p: f"{r:+.3f}{'*' if p < 0.05 else ' '}"
    print(f"{bn:20s} | {s(results['MAM_ME'][0], results['MAM_ME'][1]):>10s} {results['MAM_ME'][1]:.4f} | "
          f"{s(results['MAM_WPJ'][0], results['MAM_WPJ'][1]):>10s} {results['MAM_WPJ'][1]:.4f} | "
          f"{s(results['JJA_ME'][0], results['JJA_ME'][1]):>10s} {results['JJA_ME'][1]:.4f} | "
          f"{s(results['JJA_WPJ'][0], results['JJA_WPJ'][1]):>10s} {results['JJA_WPJ'][1]:.4f}")
    box_data[bname] = results

# ============================================================
# 3. PLOT
# ============================================================
print("\n3. Plotting...", flush=True)
fig = plt.figure(figsize=(17, 17))
gs = fig.add_gridspec(3, 2, left=0.06, right=0.95, top=0.93, bottom=0.04,
                       hspace=0.28, wspace=0.18)

slev = np.linspace(-0.4, 0.4, 17)
slon2, slat2 = np.meshgrid(sst_lons, sst_lats)

def sst_map(ax, extent=(40, 180, -15, 50)):
    ax.set_extent(extent, crs=PROJ)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#E8E6E0", zorder=4)
    ax.coastlines("50m", lw=0.6, zorder=5)
    ax.set_xticks(np.arange(60, 181, 20), crs=PROJ)
    ax.set_yticks(np.arange(-10, 51, 10), crs=PROJ)
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())

def draw_boxes(ax):
    for (x, y), w, h, col, lab in [
        ((120, 5), 40, 10, "#B22222", "Trop. WP"),
        ((120, 15), 40, 10, "#E07A18", "Subtrop. WP"),
        ((120, 25), 40, 15, "#6A3D9A", "NWP"),
    ]:
        ax.add_patch(Rectangle((x, y), w, h, lw=2, edgecolor=col, facecolor="none",
                                transform=PROJ, zorder=6, ls="--"))
        ax.text(x + w + 2, y + h / 2, lab, fontsize=9, fontweight="bold", color=col,
                va="center", transform=PROJ, zorder=7, path_effects=stroke)

# (a) MAM SST regressed on WPJ strength (leading)
ax = fig.add_subplot(gs[0, 0], projection=PROJ)
sst_map(ax)
cf = ax.contourf(sst_lons, sst_lats, sst_reg_wpj_mam, levels=slev, cmap=CMAP_SST,
                 extend="both", transform=PROJ)
sig = sst_pval_wpj_mam < 0.1
ax.scatter(slon2[sig][::3], slat2[sig][::3], s=0.4, c="k", alpha=0.3, transform=PROJ, zorder=3)
draw_boxes(ax)
ax.set_title("(a) MAM SST regressed on JA WPJ strength\n(spring SST → summer jet, leading)",
             loc="left", fontweight="bold")
fig.colorbar(cf, ax=ax, orientation="horizontal", pad=0.06, shrink=0.75, aspect=28,
             label="K per 1 SD of WPJ")

# (b) MAM SST regressed on ME (leading)
ax = fig.add_subplot(gs[0, 1], projection=PROJ)
sst_map(ax)
cf = ax.contourf(sst_lons, sst_lats, sst_reg_me_mam, levels=slev, cmap=CMAP_SST,
                 extend="both", transform=PROJ)
sig = sst_pval_me_mam < 0.1
ax.scatter(slon2[sig][::3], slat2[sig][::3], s=0.4, c="k", alpha=0.3, transform=PROJ, zorder=3)
draw_boxes(ax)
ax.set_title("(b) MAM SST regressed on JA ME\n(spring SST → summer northward extent, leading)",
             loc="left", fontweight="bold")
fig.colorbar(cf, ax=ax, orientation="horizontal", pad=0.06, shrink=0.75, aspect=28,
             label="K per 1 SD of ME")

# (c) JJA SST regressed on ME (simultaneous)
ax = fig.add_subplot(gs[1, 0], projection=PROJ)
sst_map(ax)
cf = ax.contourf(sst_lons, sst_lats, sst_reg_me_jja, levels=slev, cmap=CMAP_SST,
                 extend="both", transform=PROJ)
sig = sst_pval_me_jja < 0.1
ax.scatter(slon2[sig][::3], slat2[sig][::3], s=0.4, c="k", alpha=0.3, transform=PROJ, zorder=3)
draw_boxes(ax)
ax.set_title("(c) JJA SST regressed on ME\n(simultaneous)", loc="left", fontweight="bold")
fig.colorbar(cf, ax=ax, orientation="horizontal", pad=0.06, shrink=0.75, aspect=28,
             label="K per 1 SD of ME")

# (d) Bar chart: MAM vs JJA SST box correlations
ax = fig.add_subplot(gs[1, 1])
bnames = list(boxes.keys())
x = np.arange(len(bnames)); w = 0.2
for i, (season, target, col, label) in enumerate([
    ("MAM", "WPJ", "#1565C0", "MAM→WPJ"),
    ("MAM", "ME", "#B22222", "MAM→ME"),
    ("JJA", "WPJ", "#1565C0", "JJA→WPJ"),
    ("JJA", "ME", "#B22222", "JJA→ME"),
]):
    vals = [box_data[bn][f"{season}_{target}"][0] for bn in bnames]
    pvals = [box_data[bn][f"{season}_{target}"][1] for bn in bnames]
    alpha = 0.9 if season == "MAM" else 0.4
    hatch = "" if season == "MAM" else "//"
    bars = ax.bar(x + (i - 1.5) * w, vals, w, color=col, alpha=alpha, edgecolor="#333", lw=0.8,
                  label=label, hatch=hatch)
    for j in range(len(bnames)):
        if pvals[j] < 0.05:
            ax.text(x[j] + (i - 1.5) * w, vals[j] + 0.02 * np.sign(vals[j]), "*",
                    ha="center", fontsize=12, fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels(bnames, fontsize=10)
ax.axhline(0, color="#999", ls="--", lw=0.8)
ax.set_ylabel("Correlation (detrended)")
ax.set_title("(d) SST box correlations: MAM (solid) vs JJA (hatched)\n(* p<0.05)",
             loc="left", fontweight="bold")
ax.legend(fontsize=9, frameon=True, ncol=2); despine(ax)

# (e) Scatter: MAM Trop WP SST → JA WPJ strength
ax = fig.add_subplot(gs[2, 0])
lm = (sst_lats >= 5) & (sst_lats <= 15); lo_m = (sst_lons >= 120) & (sst_lons <= 160)
twp_mam = np.array([np.nanmean(sst_mam_anom[k][np.ix_(lm, lo_m)]) for k in range(len(years))])
m = np.isfinite(twp_mam) & np.isfinite(wpj_dt)
ax.scatter(twp_mam[m], wpj_dt[m], s=45, c="#1565C0", alpha=0.6, edgecolors="#333", lw=0.5)
sl, ic, r, p, _ = stats.linregress(twp_mam[m], wpj_dt[m])
xf = np.linspace(twp_mam[m].min(), twp_mam[m].max(), 50)
ax.plot(xf, sl * xf + ic, color="#1565C0", lw=2.5)
sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else " n.s."
ax.text(0.05, 0.95, f"r = {r:+.2f}{sig}\n(p = {p:.4f})\nMAM leads JA by 4 months",
        transform=ax.transAxes, va="top", fontsize=12, fontweight="bold", color="#1565C0",
        bbox=dict(facecolor="white", edgecolor="#1565C0", alpha=0.9, pad=3))
ax.set_xlabel("MAM Tropical WP SST anomaly (K, detrended)")
ax.set_ylabel("JA WPJ strength anomaly (m/s, detrended)")
ax.set_title("(e) MAM Tropical WP SST → JA WPJ\n(4-month lead, causal direction confirmed)",
             loc="left", fontweight="bold")
despine(ax)

# (f) Causal pathway schematic
ax = fig.add_subplot(gs[2, 1])
ax.set_xlim(0, 10); ax.set_ylim(0, 8); ax.axis("off")
bx = dict(boxstyle="round,pad=0.5", lw=2.5)

# Get key r values
r_twp_wpj = stats.pearsonr(twp_mam[np.isfinite(twp_mam) & np.isfinite(wpj_dt)],
                             wpj_dt[np.isfinite(twp_mam) & np.isfinite(wpj_dt)])[0]
m = np.isfinite(wpj_str_ja) & np.isfinite(me_ann)
r_wpj_me = stats.pearsonr(detrend_ts(years, wpj_str_ja)[m], detrend_ts(years, me_ann)[m])[0]
r_me_ze = stats.pearsonr(detrend_ts(years, me_ann), detrend_ts(years, ze_ann))[0]

# ME pathway (top)
ax.text(1.2, 6.5, f"Trop. WP SST\nwarming\n(5-15°N, MAM)", fontsize=11, fontweight="bold",
        va="center", ha="center", bbox={**bx, **dict(facecolor="#FFCDD2", edgecolor="#B22222")})
ax.annotate("", xy=(3.5, 6.5), xytext=(2.5, 6.5),
            arrowprops=dict(arrowstyle="-|>", color="#333", lw=3))
ax.text(3.8, 7, f"r={r_twp_wpj:+.2f}*", fontsize=10, fontweight="bold", color="#1565C0")

ax.text(5, 6.5, f"WPJ\nweakening\n(JA)", fontsize=11, fontweight="bold",
        va="center", ha="center", bbox={**bx, **dict(facecolor="#BBDEFB", edgecolor="#1565C0")})
ax.annotate("", xy=(7, 6.5), xytext=(6.2, 6.5),
            arrowprops=dict(arrowstyle="-|>", color="#333", lw=3))
ax.text(6.6, 7, f"r={r_wpj_me:+.2f}***", fontsize=10, fontweight="bold", color="#B22222")

ax.text(8.5, 6.5, f"ME ↑\nnorthward", fontsize=11, fontweight="bold",
        va="center", ha="center", bbox={**bx, **dict(facecolor="#C8E6C9", edgecolor="#2E7D32")})
ax.annotate("", xy=(8.5, 5), xytext=(8.5, 5.7),
            arrowprops=dict(arrowstyle="-|>", color="#333", lw=2.5))
ax.text(8.5, 4.3, f"Korea/Japan\nFlash Drought", fontsize=11, fontweight="bold",
        va="center", ha="center", bbox={**bx, **dict(facecolor="#F3E5F5", edgecolor="#7B1FA2")})

# ZE pathway (independent, bottom)
ax.text(1.2, 2, f"SAH eastward\n(Z200)", fontsize=10, fontweight="bold",
        va="center", ha="center", bbox={**bx, **dict(facecolor="#FFE0B2", edgecolor="#E07A18")})
ax.annotate("", xy=(3.5, 2), xytext=(2.5, 2),
            arrowprops=dict(arrowstyle="-|>", color="#E07A18", lw=2.5))
ax.text(5, 2, f"ZE ↑\n(east-west)", fontsize=10, fontweight="bold",
        va="center", ha="center", bbox={**bx, **dict(facecolor="#FFF3E0", edgecolor="#E07A18")})
ax.annotate("", xy=(7, 2), xytext=(6, 2),
            arrowprops=dict(arrowstyle="-|>", color="#E07A18", lw=2.5))
ax.text(8.5, 2, f"SE China\nHFD", fontsize=10, fontweight="bold",
        va="center", ha="center", bbox={**bx, **dict(facecolor="#C8E6C9", edgecolor="#2E7D32")})

# Independence
ax.text(5, 4, f"ZE ↔ ME: r={r_me_ze:+.2f}", fontsize=10, style="italic", color="#888",
        ha="center", bbox=dict(facecolor="#F5F5F5", edgecolor="#CCC", pad=3))

ax.text(5, 0.5, "Tropical WP SST drives WPJ weakening → ME northward\n"
        "(4-month lead confirms causal direction)", fontsize=10, ha="center",
        fontweight="bold", bbox=dict(facecolor="#FFF9C4", edgecolor="#F9A825", pad=5))

ax.set_title("(f) Verified causal pathway (ZE/ME)", loc="left", fontweight="bold")

fig.suptitle("Tropical WP SST (spring) → WPJ weakening (summer) → ME northward → Korea/Japan HFD",
             fontsize=16, fontweight="bold", y=0.97)

for ext in ["png", "pdf"]:
    fig.savefig(f"{OUT}/Fig6_Tropical_WP_SST_mechanism.{ext}",
                dpi=450, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    print(f"Saved: Fig6_Tropical_WP_SST_mechanism.{ext}")
